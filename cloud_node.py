"""
cloud_node.py — Cloud Node | VisionGround Tracking System
==========================================================
Responsibilities:
  - YOLO-World (yolov8s-worldv2.pt): open-vocabulary target detection
  - CLIP ViT-B/32: visual embedding extraction for Re-ID
  - ZeroMQ REP socket on port 5555: serves ACQUIRE and RECOVER requests

Request types (JSON over ZMQ):
  ACQUIRE  — find best detection, return box + CLIP embedding
  RECOVER  — score all candidates, return best by (0.6*yolo + 0.4*cosine)

Paper note:
  This node represents the 'cloud' half of the split-compute architecture.
  All heavy semantic inference lives here. The edge node stays lightweight
  with only yolov8n + ByteTrack, minimising edge compute requirements.
  Inference timing fields in every response enable latency breakdown analysis.
"""

import sys
import json
import base64
import time
import traceback

# Force line-buffered stdout so log files update in real time when piped
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import cv2

# ── Dependency checks — print clear errors before crashing ────────────────────
def _check_imports():
    missing = []
    try:
        import zmq          # noqa: F401
    except ImportError:
        missing.append("pyzmq          →  pip install pyzmq")
    try:
        import torch        # noqa: F401
    except ImportError:
        missing.append("torch          →  pip install torch torchvision "
                       "--index-url https://download.pytorch.org/whl/cu128")
    try:
        from ultralytics import YOLO   # noqa: F401
    except ImportError:
        missing.append("ultralytics    →  pip install ultralytics")
    try:
        import clip         # noqa: F401
    except ImportError:
        missing.append("clip           →  pip install git+https://github.com/openai/CLIP.git")
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        missing.append("pillow         →  pip install pillow")
    if missing:
        print("\n[cloud_node] ERROR — missing packages:")
        for m in missing:
            print(f"  {m}")
        sys.exit(1)

_check_imports()

import zmq
import torch
import clip
from PIL import Image
from ultralytics import YOLO

# ── Device ─────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[cloud_node] Device: {DEVICE}")
if DEVICE == "cpu":
    print("[cloud_node] WARNING: CUDA not detected — inference will be slow.")

# ── Model loading (auto-downloads on first run) ────────────────────────────────
print("[cloud_node] Loading YOLO-World (yolov8s-worldv2.pt) ...")
yolo_world = YOLO("yolov8s-worldv2.pt")
# Explicitly move model to device — fixes repeated set_classes() CUDA/CPU
# tensor mismatch (ultralytics 8.4.x bug with YOLO-World on GPU)
yolo_world.to(DEVICE)

print("[cloud_node] Loading CLIP (ViT-B/32) ...")
clip_model, clip_preprocess = clip.load("ViT-B/32", device=DEVICE)
clip_model.eval()

# Warmup pass: runs one dummy inference so CUDA kernels are compiled and
# set_classes() cache is on the correct device before real requests arrive
print("[cloud_node] Running CUDA warmup ...")
_warmup_img = np.zeros((640, 640, 3), dtype=np.uint8)
yolo_world.set_classes(["person"])
yolo_world(_warmup_img, verbose=False, device=DEVICE)
del _warmup_img
print("[cloud_node] Models ready.\n")

# ── ZeroMQ REP server ──────────────────────────────────────────────────────────
_zmq_context = zmq.Context()
_socket = _zmq_context.socket(zmq.REP)
_socket.setsockopt(zmq.LINGER, 0)
_socket.bind("tcp://*:5555")
print("[cloud_node] Listening on tcp://*:5555 — waiting for edge node ...\n")


# ══════════════════════════════════════════════════════════════════════════════
# Helper utilities
# ══════════════════════════════════════════════════════════════════════════════

def decode_frame(frame_b64: str) -> np.ndarray:
    """Base64-encoded JPEG string → BGR numpy array."""
    raw = base64.b64decode(frame_b64)
    buf = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def safe_crop(frame: np.ndarray, box: list) -> np.ndarray:
    """Clamp [x1,y1,x2,y2] to frame bounds and return the crop."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
    return frame[y1:y2, x1:x2]


def extract_clip_embedding(bgr_crop: np.ndarray):
    """
    Extract a unit-normalised 512-dim CLIP embedding from a BGR crop.
    Returns list[float] or None if the crop is degenerate.
    """
    if bgr_crop is None or bgr_crop.size == 0:
        return None
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = clip_preprocess(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = clip_model.encode_image(tensor)
        emb = emb / emb.norm(dim=-1, keepdim=True)   # L2-normalise
    return emb.cpu().numpy().flatten().tolist()        # 512 floats


def cosine_sim(a: list, b: list) -> float:
    """
    Cosine similarity between two pre-normalised vectors.
    Since both are unit-norm, the dot product equals the cosine similarity.
    """
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    return float(np.dot(va, vb))


def run_yolo_world(frame: np.ndarray, prompt: str) -> list:
    """
    Run YOLO-World inference with the given text prompt.
    Returns list of {"box": [x1,y1,x2,y2], "confidence": float}.
    """
    yolo_world.set_classes([prompt])
    results = yolo_world(frame, verbose=False, device=DEVICE)
    detections = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append({
                "box": [x1, y1, x2, y2],
                "confidence": float(box.conf[0])
            })
    return detections


# ══════════════════════════════════════════════════════════════════════════════
# Request handlers
# ══════════════════════════════════════════════════════════════════════════════

def _null_response(yolo_ms: float = 0.0) -> dict:
    return {
        "box": None, "confidence": 0.0, "embedding": None,
        "yolo_inference_ms": yolo_ms, "clip_inference_ms": 0.0,
        "reid_cosine_similarity": 0.0
    }


def handle_acquire(frame: np.ndarray, prompt: str, no_reid: bool) -> dict:
    """
    ACQUIRE handler.
    Finds the highest-confidence YOLO-World detection and (unless no_reid)
    extracts a CLIP embedding of that crop as the target identity anchor.

    Paper: the stored embedding becomes the Re-ID reference for all
    subsequent RECOVER requests.
    """
    t0 = time.perf_counter()
    detections = run_yolo_world(frame, prompt)
    yolo_ms = (time.perf_counter() - t0) * 1000.0

    if not detections:
        print(f"[cloud_node] ACQUIRE  prompt='{prompt}'  → no detection")
        return _null_response(yolo_ms)

    best = max(detections, key=lambda d: d["confidence"])
    embedding = None
    clip_ms = 0.0

    if not no_reid:
        t_clip = time.perf_counter()
        crop = safe_crop(frame, best["box"])
        embedding = extract_clip_embedding(crop)
        clip_ms = (time.perf_counter() - t_clip) * 1000.0

    print(f"[cloud_node] ACQUIRE  prompt='{prompt}'  "
          f"conf={best['confidence']:.3f}  "
          f"yolo={yolo_ms:.0f}ms  clip={clip_ms:.0f}ms")

    return {
        "box": best["box"],
        "confidence": best["confidence"],
        "embedding": embedding,
        "yolo_inference_ms": yolo_ms,
        "clip_inference_ms": clip_ms,
        "reid_cosine_similarity": 0.0
    }


def handle_recover(frame: np.ndarray, prompt: str,
                   stored_embedding, no_reid: bool) -> dict:
    """
    RECOVER handler.
    Scores all candidate detections and returns the best one.

    Ablation modes:
      no_reid=True  (Mode B):  score = yolo_confidence
      no_reid=False (Mode C):  score = 0.6 * yolo_conf + 0.4 * cosine_sim

    Paper: the difference in id_switch_count between modes B and C
    directly quantifies the Re-ID contribution.
    """
    t0 = time.perf_counter()
    detections = run_yolo_world(frame, prompt)
    yolo_ms = (time.perf_counter() - t0) * 1000.0

    if not detections:
        print(f"[cloud_node] RECOVER  prompt='{prompt}'  → no candidates")
        return _null_response(yolo_ms)

    # ── Mode B: YOLO confidence only ──────────────────────────────────────────
    if no_reid or stored_embedding is None:
        best = max(detections, key=lambda d: d["confidence"])
        print(f"[cloud_node] RECOVER(no-reid)  prompt='{prompt}'  "
              f"conf={best['confidence']:.3f}  yolo={yolo_ms:.0f}ms")
        return {
            "box": best["box"],
            "confidence": best["confidence"],
            "embedding": None,
            "yolo_inference_ms": yolo_ms,
            "clip_inference_ms": 0.0,
            "reid_cosine_similarity": 0.0
        }

    # ── Mode C: CLIP Re-ID scoring ────────────────────────────────────────────
    t_clip = time.perf_counter()
    best_candidate = None
    best_score = -1.0
    best_cosine = 0.0
    best_embedding = None

    for det in detections:
        crop = safe_crop(frame, det["box"])
        emb = extract_clip_embedding(crop)
        if emb is None:
            continue
        c_sim = cosine_sim(emb, stored_embedding)
        score = 0.6 * det["confidence"] + 0.4 * c_sim
        if score > best_score:
            best_score = score
            best_candidate = det
            best_cosine = c_sim
            best_embedding = emb

    clip_ms = (time.perf_counter() - t_clip) * 1000.0

    if best_candidate is None:
        return _null_response(yolo_ms)

    print(f"[cloud_node] RECOVER(re-id)  prompt='{prompt}'  "
          f"conf={best_candidate['confidence']:.3f}  "
          f"cosine={best_cosine:.3f}  score={best_score:.3f}  "
          f"yolo={yolo_ms:.0f}ms  clip={clip_ms:.0f}ms")

    return {
        "box": best_candidate["box"],
        "confidence": best_candidate["confidence"],
        "embedding": best_embedding,
        "yolo_inference_ms": yolo_ms,
        "clip_inference_ms": clip_ms,
        "reid_cosine_similarity": best_cosine
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main server loop
# ══════════════════════════════════════════════════════════════════════════════

print("[cloud_node] Ready. Press Ctrl+C to stop.\n")

while True:
    try:
        raw = _socket.recv_string()
        request = json.loads(raw)

        req_type = request.get("type", "")
        prompt   = request.get("prompt", "person")
        no_reid  = request.get("no_reid", False)
        frame    = decode_frame(request["frame"])

        t_total = time.perf_counter()

        if req_type == "ACQUIRE":
            response = handle_acquire(frame, prompt, no_reid)

        elif req_type == "RECOVER":
            stored_emb = request.get("embedding")
            response = handle_recover(frame, prompt, stored_emb, no_reid)

        else:
            print(f"[cloud_node] WARNING: unknown request type '{req_type}'")
            response = _null_response()

        # Attach total server-side processing time for paper latency breakdown
        response["total_cloud_ms"] = (time.perf_counter() - t_total) * 1000.0
        _socket.send_string(json.dumps(response))

    except KeyboardInterrupt:
        print("\n[cloud_node] Shutting down.")
        break

    except Exception as exc:
        print(f"[cloud_node] ERROR: {exc}")
        traceback.print_exc()
        # Always reply — a missing reply deadlocks the REQ socket on the edge
        err_resp = {**_null_response(), "total_cloud_ms": 0.0, "error": str(exc)}
        _socket.send_string(json.dumps(err_resp))

_socket.close()
_zmq_context.term()
