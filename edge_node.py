"""
edge_node.py — Edge Node | VisionGround Tracking System
========================================================
Responsibilities:
  - yolov8n (local): lightweight per-frame detector feeding ByteTrack
  - ByteTrack (via ultralytics): real-time multi-object tracker
  - Decider: monitors confidence/area, decides TRACK / RECOVER / LOST
  - CloudClient: sends ACQUIRE / RECOVER requests to cloud_node.py via ZMQ
  - BenchmarkLogger: per-frame CSV logging for paper results
  - Visual overlay + video output

Ablation modes (--mode flag, critical for paper Table 1):
  local       Mode A — yolov8n + ByteTrack only, zero cloud interaction
  cloud       Mode B — cloud recovery without CLIP Re-ID (YOLO conf only)
  full        Mode C — cloud recovery + CLIP Re-ID cosine scoring (default)

Usage:
  python edge_node.py
  python edge_node.py --source video.mp4 --prompt "person in blue shirt"
  python edge_node.py --mode local
  python edge_node.py --mode cloud          # ablation: cloud without Re-ID
  python edge_node.py --latency-ms 100      # simulate 100ms one-way WiFi lag
"""

import sys
import os
import json
import base64
import time
import csv
import argparse
import urllib.request
import traceback
from typing import Optional, List, Tuple

import numpy as np
import cv2

# ── Dependency checks ──────────────────────────────────────────────────────────
def _check_imports():
    missing = []
    for pkg, install in [
        ("zmq",         "pip install pyzmq"),
        ("torch",       "pip install torch torchvision "
                        "--index-url https://download.pytorch.org/whl/cu128"),
        ("ultralytics", "pip install ultralytics"),
        ("cv2",         "pip install opencv-python"),
        ("numpy",       "pip install numpy"),
    ]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(f"{pkg:15s}  →  {install}")
    if missing:
        print("\n[edge_node] ERROR — missing packages:")
        for m in missing:
            print(f"  {m}")
        sys.exit(1)

_check_imports()

import zmq
import torch
from ultralytics import YOLO

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ══════════════════════════════════════════════════════════════════════════════
# Argument parsing
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="VisionGround Edge Node")
    p.add_argument("--source",        default=None,
                   help="Video path, image-sequence folder, or 0 for webcam.")
    p.add_argument("--prompt",        default="person",
                   help='Text prompt for target, e.g. "person in blue shirt"')
    p.add_argument("--mode",          default="full",
                   choices=["local", "cloud", "full"],
                   help="Ablation mode: local | cloud (no Re-ID) | full (default)")
    p.add_argument("--no-reid",       action="store_true",
                   help="Deprecated shorthand for --mode cloud")
    p.add_argument("--output",        default="output.mp4",
                   help="Path for annotated output video")
    p.add_argument("--csv",           default="benchmark_results.csv",
                   help="Path for per-frame benchmark CSV")
    p.add_argument("--cloud-host",    default="localhost")
    p.add_argument("--cloud-port",    type=int, default=5555)
    p.add_argument("--latency-ms",    type=int, default=0,
                   help="Simulate one-way WiFi latency (ms) — both directions")
    p.add_argument("--no-display",    action="store_true",
                   help="Suppress cv2.imshow (for headless ablation runs)")
    p.add_argument("--target-frame",  type=int, default=None,
                   help=(
                       "Frame number to trigger ACQUIRE on (1-indexed). "
                       "ByteTrack warms up on frames 1..N-1 first, ensuring "
                       "stable track IDs before acquisition. Use the same "
                       "value across all ablation modes for reproducibility. "
                       "Example: --target-frame 50"))
    args = p.parse_args()

    # Backward-compat: --no-reid overrides mode
    if args.no_reid and args.mode == "full":
        args.mode = "cloud"
        print("[edge_node] --no-reid flag → mode set to 'cloud'")

    return args


# ══════════════════════════════════════════════════════════════════════════════
# CloudClient — ZeroMQ REQ wrapper
# ══════════════════════════════════════════════════════════════════════════════

class CloudClient:
    """
    Wraps the ZeroMQ REQ socket with:
      - Base64 JPEG frame encoding
      - Configurable simulated one-way latency (for paper WiFi experiments)
      - 2-second receive timeout (avoids freezing if cloud is down)
      - Auto socket recreation after timeout (ZMQ REQ requirement)
    """

    def __init__(self, host: str, port: int,
                 timeout_ms: int = 2000, latency_ms: int = 0):
        self.host = host
        self.port = port
        self.timeout_ms = timeout_ms
        self.latency_ms = latency_ms
        self._context = zmq.Context()
        self._socket = self._make_socket()

    def _make_socket(self) -> zmq.Socket:
        s = self._context.socket(zmq.REQ)
        s.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        s.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f"tcp://{self.host}:{self.port}")
        return s

    def _reset_socket(self):
        """Recreate socket after a timeout — ZMQ REQ enters a broken state on timeout."""
        self._socket.close()
        self._socket = self._make_socket()

    @staticmethod
    def encode_frame(frame: np.ndarray) -> str:
        """BGR numpy array → base64 JPEG string (quality 85 trades size for speed)."""
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(jpeg.tobytes()).decode("utf-8")

    def _send(self, payload: dict) -> Optional[dict]:
        """
        Send request and return parsed response.
        Injects simulated latency on both send and receive sides.
        Returns None on timeout (caller treats as LOST).
        """
        # Simulate one-way network delay (outbound)
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)

        t0 = time.perf_counter()
        try:
            self._socket.send_string(json.dumps(payload))

            # Simulate one-way network delay (inbound)
            if self.latency_ms > 0:
                time.sleep(self.latency_ms / 1000.0)

            raw = self._socket.recv_string()
            response = json.loads(raw)
            response["_roundtrip_ms"] = (time.perf_counter() - t0) * 1000.0
            return response

        except zmq.error.Again:
            print("[edge_node] WARNING: cloud node timeout — treating as LOST")
            self._reset_socket()
            return None

        except Exception as exc:
            print(f"[edge_node] CloudClient error: {exc}")
            self._reset_socket()
            return None

    def acquire(self, frame: np.ndarray, prompt: str, no_reid: bool) -> Optional[dict]:
        return self._send({
            "type":    "ACQUIRE",
            "frame":   self.encode_frame(frame),
            "prompt":  prompt,
            "no_reid": no_reid,
        })

    def recover(self, frame: np.ndarray, prompt: str,
                embedding: Optional[List[float]], no_reid: bool) -> Optional[dict]:
        return self._send({
            "type":      "RECOVER",
            "frame":     self.encode_frame(frame),
            "prompt":    prompt,
            "embedding": embedding,
            "no_reid":   no_reid,
        })

    def close(self):
        self._socket.close()
        self._context.term()


# ══════════════════════════════════════════════════════════════════════════════
# Decider
# ══════════════════════════════════════════════════════════════════════════════

class Decider:
    """
    Confidence-gated decision module.

    States:
      TRACK   — ByteTrack detection is reliable, track normally
      RECOVER — lost for too long or area drifted; trigger cloud re-acquisition
      LOST    — short-term loss (< max_lost_frames); use Kalman prediction locally

    Paper: the cloud_call_triggered column in the CSV is True only when this
    module returns RECOVER, enabling measurement of bandwidth efficiency
    (cloud_calls / total_frames ratio).
    """

    TRACK   = "TRACK"
    RECOVER = "RECOVER"
    LOST    = "LOST"

    # Tunable thresholds — vary these for paper sensitivity analysis
    CONFIDENCE_THRESHOLD  = 0.35
    MAX_LOST_FRAMES       = 10
    AREA_CHANGE_THRESHOLD = 0.70   # trigger if area_ratio < 0.70 or > 1/0.70

    def __init__(self, frame_width: int):
        self.frame_width    = frame_width
        self.consecutive_lost = 0
        self.baseline_area  = None
        self.last_known_box = None
        self._recovery_pending = False   # True once RECOVER sent, until cloud responds
        self.kalman = self._make_kalman()

    # ── Kalman filter (state: [cx, cy, vx, vy], measurement: [cx, cy]) ────────
    @staticmethod
    def _make_kalman() -> cv2.KalmanFilter:
        kf = cv2.KalmanFilter(4, 2)
        kf.measurementMatrix = np.array(
            [[1, 0, 0, 0],
             [0, 1, 0, 0]], np.float32)
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0],
             [0, 1, 0, 1],
             [0, 0, 1, 0],
             [0, 0, 0, 1]], np.float32)
        kf.processNoiseCov    = np.eye(4, dtype=np.float32) * 1e-2
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        kf.errorCovPost       = np.eye(4, dtype=np.float32)
        return kf

    def _kalman_update(self, cx: float, cy: float):
        measurement = np.array([[np.float32(cx)], [np.float32(cy)]])
        self.kalman.correct(measurement)
        self.kalman.predict()

    # ── Main decision method ───────────────────────────────────────────────────
    def update(self, box: Optional[List[int]], confidence: float) -> str:
        """
        box: [x1, y1, x2, y2] from ByteTrack, or None if target track lost.
        confidence: ByteTrack / YOLO detection confidence (0–1).
        Returns: "TRACK", "RECOVER", or "LOST"
        """
        if box is not None and confidence >= self.CONFIDENCE_THRESHOLD:
            x1, y1, x2, y2 = box
            area  = (x2 - x1) * (y2 - y1)
            cx    = (x1 + x2) / 2.0
            cy    = (y1 + y2) / 2.0

            # Check area consistency — large drift suggests target was swapped
            area_ok = True
            if self.baseline_area is not None and self.baseline_area > 0:
                ratio = area / self.baseline_area
                area_ok = (self.AREA_CHANGE_THRESHOLD
                           <= ratio
                           <= 1.0 / self.AREA_CHANGE_THRESHOLD)

            if area_ok:
                self._kalman_update(cx, cy)
                self.consecutive_lost  = 0
                self.last_known_box    = box
                self._recovery_pending = False
                return self.TRACK

        # Detection missing or unreliable
        self.consecutive_lost += 1
        if self.last_known_box is not None:
            self.kalman.predict()   # keep Kalman running during loss

        if self.consecutive_lost >= self.MAX_LOST_FRAMES or self._recovery_pending:
            self._recovery_pending = True
            return self.RECOVER

        # Short-term loss — use local Kalman, do not call cloud yet
        return self.LOST

    def reset(self, new_box: List[int]):
        """
        Called after a successful cloud re-acquisition.
        Resets all state and seeds the Kalman filter.
        """
        x1, y1, x2, y2 = new_box
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        self.consecutive_lost  = 0
        self.last_known_box    = new_box
        self.baseline_area     = (x2 - x1) * (y2 - y1)
        self._recovery_pending = False

        # Reinitialise Kalman with known position, zero velocity
        self.kalman = self._make_kalman()
        state = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
        self.kalman.statePre  = state.copy()
        self.kalman.statePost = state.copy()

    def predict_pan_direction(self) -> str:
        """
        Use Kalman prediction to estimate where the lost target is heading.
        Returns "LEFT", "RIGHT", or "UNKNOWN".
        """
        try:
            predicted = self.kalman.predict()
            pred_x = float(predicted[0, 0])   # shape (4,1) → scalar
            mid = self.frame_width / 2.0
            if pred_x < mid - 20:
                return "LEFT"
            elif pred_x > mid + 20:
                return "RIGHT"
            else:
                return "UNKNOWN"
        except Exception:
            return "UNKNOWN"

    def kalman_predicted_box(self) -> Optional[List[int]]:
        """
        Estimate current target position using Kalman prediction.
        Preserves last known box dimensions with predicted centre.
        Used for LOST-mode overlay.
        """
        if self.last_known_box is None:
            return None
        try:
            predicted = self.kalman.predict()
            px = float(predicted[0, 0])   # shape (4,1) → scalar
            py = float(predicted[1, 0])
            x1, y1, x2, y2 = self.last_known_box
            w = (x2 - x1) / 2.0
            h = (y2 - y1) / 2.0
            return [int(px - w), int(py - h), int(px + w), int(py + h)]
        except Exception:
            return self.last_known_box


# ══════════════════════════════════════════════════════════════════════════════
# BenchmarkLogger
# ══════════════════════════════════════════════════════════════════════════════

class BenchmarkLogger:
    """
    Logs per-frame statistics to CSV for paper result generation.

    CSV columns include timing breakdowns (yolo_local, yolo_cloud, clip_cloud,
    network_roundtrip, simulated_latency) so that latency attribution figures
    can be generated directly from the CSV without re-running experiments.

    Call log() each frame, then close() at the end to flush and print summary.
    """

    COLUMNS = [
        "frame_number", "timestamp_ms", "mode", "track_id",
        "tracker_confidence", "angular_vel", "linear_vel",
        "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_area",
        "cloud_call_triggered", "re_acquisition_latency_ms",
        "yolo_inference_ms_cloud", "clip_inference_ms_cloud",
        "network_roundtrip_ms", "reid_cosine_similarity",
        "id_switch_event", "yolo_local_inference_ms",
        "simulated_latency_ms", "fps",
    ]

    def __init__(self, output_path: str, simulated_latency_ms: int):
        self.output_path            = output_path
        self.simulated_latency_ms   = simulated_latency_ms
        self._rows: List[dict]      = []
        self._start_time            = time.time()

        # Accumulators for summary
        self._total_frames          = 0
        self._fps_vals:  List[float] = []
        self._modes:     List[str]   = []
        self._cloud_calls           = 0
        self._id_switches           = 0
        self._cosine_sims: List[float] = []
        self._re_acq_latencies: List[float] = []

    def log(self, *,
            frame_number: int,
            mode: str,
            track_id: Optional[int],
            tracker_confidence: float,
            angular_vel: float,
            linear_vel: float,
            box: Optional[List[int]],
            cloud_call_triggered: bool,
            re_acquisition_latency_ms: float,
            yolo_inference_ms_cloud: float,
            clip_inference_ms_cloud: float,
            network_roundtrip_ms: float,
            reid_cosine_similarity: float,
            id_switch_event: bool,
            yolo_local_inference_ms: float,
            fps: float):

        ts_ms = (time.time() - self._start_time) * 1000.0
        bbox_area = 0
        x1 = y1 = x2 = y2 = 0
        if box is not None:
            x1, y1, x2, y2 = box
            bbox_area = max(0, (x2 - x1) * (y2 - y1))

        row = {
            "frame_number":             frame_number,
            "timestamp_ms":             round(ts_ms, 1),
            "mode":                     mode,
            "track_id":                 track_id if track_id is not None else "",
            "tracker_confidence":       round(tracker_confidence, 4),
            "angular_vel":              round(angular_vel, 4),
            "linear_vel":               round(linear_vel, 2),
            "bbox_x1":                  x1, "bbox_y1": y1,
            "bbox_x2":                  x2, "bbox_y2": y2,
            "bbox_area":                bbox_area,
            "cloud_call_triggered":     cloud_call_triggered,
            "re_acquisition_latency_ms": round(re_acquisition_latency_ms, 2),
            "yolo_inference_ms_cloud":  round(yolo_inference_ms_cloud, 2),
            "clip_inference_ms_cloud":  round(clip_inference_ms_cloud, 2),
            "network_roundtrip_ms":     round(network_roundtrip_ms, 2),
            "reid_cosine_similarity":   round(reid_cosine_similarity, 4),
            "id_switch_event":          id_switch_event,
            "yolo_local_inference_ms":  round(yolo_local_inference_ms, 2),
            "simulated_latency_ms":     self.simulated_latency_ms,
            "fps":                      round(fps, 2),
        }
        self._rows.append(row)

        # Accumulators
        self._total_frames += 1
        self._fps_vals.append(fps)
        self._modes.append(mode)
        if cloud_call_triggered:
            self._cloud_calls += 1
        if id_switch_event:
            self._id_switches += 1
        if reid_cosine_similarity > 0:
            self._cosine_sims.append(reid_cosine_similarity)
        if re_acquisition_latency_ms > 0:
            self._re_acq_latencies.append(re_acquisition_latency_ms)

    def close(self):
        """Flush CSV and print summary stats."""
        # Write CSV
        with open(self.output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.COLUMNS)
            writer.writeheader()
            writer.writerows(self._rows)
        print(f"\n[benchmark] CSV saved → {self.output_path}")

        self._print_summary()

    def _print_summary(self):
        n = self._total_frames
        if n == 0:
            return

        avg_fps   = np.mean(self._fps_vals) if self._fps_vals else 0
        track_pct = self._modes.count("TRACK")   / n * 100
        recov_pct = self._modes.count("RECOVER") / n * 100
        lost_pct  = self._modes.count("LOST")    / n * 100

        avg_cosine = (np.mean(self._cosine_sims)
                      if self._cosine_sims else float("nan"))
        avg_re_lat = (np.mean(self._re_acq_latencies)
                      if self._re_acq_latencies else float("nan"))

        print("\n" + "═" * 55)
        print("  BENCHMARK SUMMARY")
        print("═" * 55)
        print(f"  Total frames          : {n}")
        print(f"  Average FPS           : {avg_fps:.1f}")
        print(f"  Cloud calls           : {self._cloud_calls}  "
              f"({self._cloud_calls / n * 100:.1f}% of frames)")
        print(f"  Re-acquisitions       : {self._cloud_calls}")
        print(f"  Avg re-acq latency    : {avg_re_lat:.1f} ms")
        print(f"  ID switches           : {self._id_switches}")
        print(f"  Mode — TRACKING       : {track_pct:.1f}%")
        print(f"  Mode — RECOVERING     : {recov_pct:.1f}%")
        print(f"  Mode — LOST           : {lost_pct:.1f}%")
        print(f"  Avg cosine similarity : {avg_cosine:.3f}  (Re-ID quality)")
        print(f"  Simulated latency     : {self.simulated_latency_ms} ms/side")
        print("═" * 55 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# IoU / track association helpers
# ══════════════════════════════════════════════════════════════════════════════

def compute_iou(box_a: List[int], box_b: List[int]) -> float:
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, (box_a[2]-box_a[0]) * (box_a[3]-box_a[1]))
    area_b = max(0, (box_b[2]-box_b[0]) * (box_b[3]-box_b[1]))
    union = area_a + area_b - inter
    return inter / (union + 1e-6)


def associate_track_id(track_results, cloud_box: List[int],
                       min_iou: float = 0.25) -> Optional[int]:
    """
    Match the cloud-returned box against live ByteTrack detections via IoU.
    Returns the track_id of the best match, or None if no match > min_iou.
    """
    if track_results is None or len(track_results) == 0:
        return None
    r = track_results[0]
    if r.boxes is None or r.boxes.id is None:
        return None

    boxes = r.boxes.xyxy.cpu().numpy()
    ids   = r.boxes.id.cpu().numpy().astype(int)

    best_iou = min_iou
    best_tid = None
    for i, tid in enumerate(ids):
        iou = compute_iou(boxes[i].tolist(), cloud_box)
        if iou > best_iou:
            best_iou = iou
            best_tid = int(tid)
    return best_tid


def get_target_from_tracks(track_results,
                           target_track_id: Optional[int]) -> Tuple:
    """
    Extract (box, confidence) for a specific track_id from ByteTrack results.
    Returns (None, 0.0) if the target track is not present this frame.
    """
    if track_results is None or target_track_id is None:
        return None, 0.0

    r = track_results[0]
    if r.boxes is None or r.boxes.id is None:
        return None, 0.0

    boxes = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    ids   = r.boxes.id.cpu().numpy().astype(int)

    for i, tid in enumerate(ids):
        if int(tid) == target_track_id:
            return boxes[i].tolist(), float(confs[i])

    return None, 0.0


def best_local_detection(track_results) -> Tuple:
    """
    Return (box, confidence, track_id) of the highest-confidence detection.
    Used for local-mode re-acquisition without cloud.
    """
    if track_results is None or len(track_results) == 0:
        return None, 0.0, None

    r = track_results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return None, 0.0, None

    boxes = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    ids   = (r.boxes.id.cpu().numpy().astype(int)
             if r.boxes.id is not None else np.zeros(len(boxes), dtype=int))

    best_i = int(np.argmax(confs))
    return boxes[best_i].tolist(), float(confs[best_i]), int(ids[best_i])


# ══════════════════════════════════════════════════════════════════════════════
# Motor command computation
# ══════════════════════════════════════════════════════════════════════════════

def compute_motor_commands(box: Optional[List[int]],
                           baseline_area: Optional[float],
                           frame_width: int,
                           pan_direction: str = "UNKNOWN") -> Tuple[float, float]:
    """
    Simulate pan/zoom motor commands from bounding box position and size.

    angular_vel ∈ [-1.0, 1.0]:  negative = turn left, positive = turn right
    linear_vel  ∈ {-1.0, 0.0, 1.0}: forward / stop / backward

    When target is LOST, angular_vel is set from Kalman pan prediction.
    Paper: these are simulated outputs — real deployment would send to actuators.
    """
    if box is None:
        # Use Kalman pan direction hint
        ang = -0.5 if pan_direction == "LEFT" else (0.5 if pan_direction == "RIGHT" else 0.0)
        return ang, 0.0

    x1, y1, x2, y2 = box
    cx   = (x1 + x2) / 2.0
    area = max(0, (x2 - x1) * (y2 - y1))

    # Angular velocity: how far centre is from frame midpoint
    angular_vel = (cx - frame_width / 2.0) / (frame_width / 2.0)
    angular_vel = max(-1.0, min(1.0, angular_vel))

    # Linear velocity: based on bounding box area vs baseline
    if baseline_area and baseline_area > 0:
        if area < baseline_area * 0.8:
            linear_vel = 1.0    # too small → move forward
        elif area > baseline_area * 1.2:
            linear_vel = -1.0   # too large → move back
        else:
            linear_vel = 0.0
    else:
        linear_vel = 0.0

    return angular_vel, linear_vel


# ══════════════════════════════════════════════════════════════════════════════
# Overlay drawing
# ══════════════════════════════════════════════════════════════════════════════

_MODE_COLORS = {
    "TRACK":   (0, 220, 0),      # green
    "RECOVER": (0, 210, 255),    # yellow
    "LOST":    (0, 0, 220),      # red
}
_MODE_LABELS = {
    "TRACK":   "TRACKING",
    "RECOVER": "RECOVERING",
    "LOST":    "LOST",
}


def draw_overlay(frame: np.ndarray, mode: str,
                 box: Optional[List[int]], angular_vel: float,
                 linear_vel: float, fps: float,
                 cosine_sim: float, cloud_triggered: bool,
                 reid_enabled: bool, track_id: Optional[int]):

    h, w = frame.shape[:2]
    color = _MODE_COLORS.get(mode, (128, 128, 128))
    font  = cv2.FONT_HERSHEY_SIMPLEX

    # ── Bounding box ──────────────────────────────────────────────────────────
    if box is not None:
        x1, y1, x2, y2 = [int(v) for v in box]
        thickness = 2 if mode == "TRACK" else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Label on top of box
        label = f"ID:{track_id}" if track_id is not None else ""
        if reid_enabled and cosine_sim > 0 and mode in ("RECOVER",):
            label += f" cos:{cosine_sim:.2f}"
        if label:
            (tw, th), _ = cv2.getTextSize(label, font, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4), font, 0.5, (0, 0, 0), 1)

    # ── Top-left: mode label ──────────────────────────────────────────────────
    mode_text = f"MODE: {_MODE_LABELS.get(mode, mode)}"
    cv2.putText(frame, mode_text, (10, 28), font, 0.75, color, 2)

    if mode == "RECOVER" or cloud_triggered:
        cv2.putText(frame, "RE-ACQUIRING...", (10, 58),
                    font, 0.6, (0, 210, 255), 2)

    # ── Top-right: FPS ────────────────────────────────────────────────────────
    fps_text = f"FPS: {fps:.1f}"
    (fw, _), _ = cv2.getTextSize(fps_text, font, 0.65, 2)
    cv2.putText(frame, fps_text, (w - fw - 10, 28), font, 0.65, (220, 220, 220), 2)

    # ── Bottom-left: angular velocity bar ─────────────────────────────────────
    bar_w, bar_h = 200, 16
    bx, by = 10, h - 50
    # Background
    cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (40, 40, 40), -1)
    # Centre line
    mid_x = bx + bar_w // 2
    cv2.line(frame, (mid_x, by), (mid_x, by + bar_h), (180, 180, 180), 1)
    # Fill
    fill = int(abs(angular_vel) * bar_w // 2)
    if angular_vel < 0:
        cv2.rectangle(frame, (mid_x - fill, by), (mid_x, by + bar_h),
                      (0, 165, 255), -1)
    else:
        cv2.rectangle(frame, (mid_x, by), (mid_x + fill, by + bar_h),
                      (0, 165, 255), -1)
    dir_str = ("← LEFT" if angular_vel < -0.05
               else ("RIGHT →" if angular_vel > 0.05 else "CENTRE"))
    cv2.putText(frame, f"ANG {dir_str} ({angular_vel:+.2f})",
                (bx, by - 5), font, 0.42, (200, 200, 200), 1)

    # ── Bottom-right: linear velocity arrow ───────────────────────────────────
    ax = w - 60
    ay = h - 30
    if linear_vel > 0:
        # Arrow pointing up
        cv2.arrowedLine(frame, (ax, ay + 20), (ax, ay - 20),
                        (0, 255, 100), 3, tipLength=0.4)
        cv2.putText(frame, "FWD", (ax - 20, ay + 38), font, 0.4, (0, 255, 100), 1)
    elif linear_vel < 0:
        # Arrow pointing down
        cv2.arrowedLine(frame, (ax, ay - 20), (ax, ay + 20),
                        (0, 100, 255), 3, tipLength=0.4)
        cv2.putText(frame, "BCK", (ax - 20, ay + 38), font, 0.4, (0, 100, 255), 1)
    else:
        cv2.circle(frame, (ax, ay), 10, (180, 180, 180), 2)
        cv2.putText(frame, "HOLD", (ax - 20, ay + 26), font, 0.4, (180, 180, 180), 1)


# ══════════════════════════════════════════════════════════════════════════════
# Video utilities
# ══════════════════════════════════════════════════════════════════════════════

SAMPLE_VIDEO_URL  = "https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4"
SAMPLE_VIDEO_PATH = "sample_video.mp4"


# ── Image sequence reader (MOT17 / MOT20 format) ──────────────────────────────

class ImageSequenceCapture:
    """
    Drop-in replacement for cv2.VideoCapture that reads from a folder of
    image files.  Supports the MOT17 layout:

        MOT17-04-FRCNN/
          img1/           ← pass this path as --source
            000001.jpg
            000002.jpg
            ...
          seqinfo.ini     ← parsed for FPS and resolution

    Also reads any folder of .jpg / .png files sorted lexicographically.
    """

    def __init__(self, folder_path: str):
        import glob, configparser
        self._folder = folder_path
        self._idx    = 0

        # Collect all image files sorted by name
        jpgs = sorted(glob.glob(os.path.join(folder_path, "*.jpg")))
        pngs = sorted(glob.glob(os.path.join(folder_path, "*.png")))
        self._frames = jpgs if jpgs else pngs
        if not self._frames:
            raise FileNotFoundError(f"No images found in {folder_path}")

        # Read resolution from first frame
        first = cv2.imread(self._frames[0])
        if first is None:
            raise IOError(f"Cannot read {self._frames[0]}")
        self._h, self._w = first.shape[:2]

        # Try to read FPS from MOT seqinfo.ini (one level up from img1/)
        self._fps = 30.0
        seqinfo = os.path.join(os.path.dirname(folder_path), "seqinfo.ini")
        if os.path.exists(seqinfo):
            cfg = configparser.ConfigParser()
            cfg.read(seqinfo)
            try:
                self._fps = float(cfg["Sequence"]["frameRate"])
                self._w   = int(cfg["Sequence"]["imWidth"])
                self._h   = int(cfg["Sequence"]["imHeight"])
                print(f"[edge_node] seqinfo.ini: {self._w}x{self._h} "
                      f"@ {self._fps} FPS  ({len(self._frames)} frames)")
            except Exception:
                pass

    # ── cv2.VideoCapture-compatible interface ──────────────────────────────────
    def isOpened(self) -> bool:
        return len(self._frames) > 0

    def get(self, prop_id: int) -> float:
        return {
            cv2.CAP_PROP_FPS:          self._fps,
            cv2.CAP_PROP_FRAME_WIDTH:  float(self._w),
            cv2.CAP_PROP_FRAME_HEIGHT: float(self._h),
            cv2.CAP_PROP_FRAME_COUNT:  float(len(self._frames)),
        }.get(prop_id, 0.0)

    def set(self, prop_id: int, value: float) -> bool:
        if prop_id == cv2.CAP_PROP_POS_FRAMES:
            self._idx = max(0, min(int(value), len(self._frames) - 1))
            return True
        return False

    def read(self):
        if self._idx >= len(self._frames):
            return False, None
        frame = cv2.imread(self._frames[self._idx])
        self._idx += 1
        return (frame is not None), frame

    def release(self):
        pass   # nothing to close

    def __len__(self):
        return len(self._frames)


def open_capture(video_source):
    """
    Open either an ImageSequenceCapture (folder) or cv2.VideoCapture (file/webcam).
    Returns the capture object — both expose the same interface.
    """
    if isinstance(video_source, str) and os.path.isdir(video_source):
        return ImageSequenceCapture(video_source)
    cap = cv2.VideoCapture(video_source)
    return cap


def ensure_video_source(source: Optional[str]):
    """
    Resolve --source into a path/int usable by open_capture().
    Accepts: video file, image-sequence folder, '0' for webcam,
             or None (auto-downloads sample video).
    """
    if source is not None:
        if source == "0":
            return 0    # webcam
        if os.path.exists(source):
            return source   # file or folder — both work
        print(f"[edge_node] ERROR: source not found: {source}")
        sys.exit(1)

    # Auto-download sample video
    if not os.path.exists(SAMPLE_VIDEO_PATH):
        print(f"[edge_node] Downloading sample video ...")
        try:
            req = urllib.request.Request(
                SAMPLE_VIDEO_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, \
                 open(SAMPLE_VIDEO_PATH, "wb") as f:
                f.write(resp.read())
            print(f"[edge_node] Saved as {SAMPLE_VIDEO_PATH}")
        except Exception as exc:
            print(f"[edge_node] Download failed: {exc}")
            print("[edge_node] Supply a video with --source path/to/video.mp4")
            sys.exit(1)
    else:
        print(f"[edge_node] Using existing sample: {SAMPLE_VIDEO_PATH}")

    return SAMPLE_VIDEO_PATH


def make_video_writer(output_path: str, fps: float,
                      width: int, height: int) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        print(f"[edge_node] WARNING: could not open VideoWriter for {output_path}")
    return writer


# ══════════════════════════════════════════════════════════════════════════════
# Initial acquisition helpers
# ══════════════════════════════════════════════════════════════════════════════

def acquire_target_cloud(cloud: CloudClient, cap: cv2.VideoCapture,
                         first_frame: np.ndarray,
                         prompt: str, mode: str,
                         decider: Decider,
                         max_retry_frames: int = 30
                         ) -> Tuple[Optional[List[int]], Optional[List[float]], int]:
    """
    Send ACQUIRE to cloud node, retrying up to max_retry_frames frames until
    a detection is found.  This handles videos where the first frame has no
    clear target (common in street-scene datasets).

    Returns (box, embedding, frames_consumed) so the caller knows how many
    frames were skipped during acquisition.
    """
    no_reid = (mode == "cloud")
    frames_consumed = 0

    for attempt, frame in enumerate([first_frame] + [None] * (max_retry_frames - 1)):
        if attempt > 0:
            ret, frame = cap.read()
            frames_consumed += 1
            if not ret:
                break

        print(f"[edge_node] ACQUIRE attempt {attempt + 1}/{max_retry_frames} — "
              f"prompt: '{prompt}' ...")
        resp = cloud.acquire(frame, prompt, no_reid)

        if resp is not None and resp.get("box") is not None:
            box = resp["box"]
            emb = resp.get("embedding")
            decider.reset(box)
            conf = resp.get("confidence", 0)
            print(f"[edge_node] ACQUIRE success on attempt {attempt + 1} — "
                  f"box={box}  conf={conf:.3f}  "
                  f"embedding={'yes' if emb else 'no (cloud-only mode)'}")
            return box, emb, frames_consumed
        else:
            reason = "timeout" if resp is None else "no detection"
            print(f"[edge_node] Attempt {attempt + 1}: {reason}")

    print("[edge_node] WARNING: ACQUIRE failed after all retries. "
          "Starting in LOST mode — will re-acquire during tracking.")
    return None, None, frames_consumed


def acquire_target_local(track_results, decider: Decider) -> Tuple[Optional[List[int]], Optional[int]]:
    """Local-mode initial acquisition: pick highest-confidence ByteTrack detection."""
    box, conf, tid = best_local_detection(track_results)
    if box is not None:
        decider.reset(box)
        print(f"[edge_node] Local ACQUIRE — box={box}  conf={conf:.3f}  track_id={tid}")
    else:
        print("[edge_node] WARNING: no local detections on first frame.")
    return box, tid


# ══════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    print(f"\n[edge_node] VisionGround Edge Node")
    print(f"[edge_node] Mode     : {args.mode.upper()}")
    print(f"[edge_node] Prompt   : '{args.prompt}'")
    print(f"[edge_node] Latency  : {args.latency_ms} ms/side (simulated)")
    print(f"[edge_node] Output   : {args.output}")
    print(f"[edge_node] CSV      : {args.csv}\n")

    # ── Video source ──────────────────────────────────────────────────────────
    video_source = ensure_video_source(args.source)
    cap = open_capture(video_source)
    if not cap.isOpened():
        print(f"[edge_node] ERROR: cannot open source: {video_source}")
        sys.exit(1)

    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
    target_frame = args.target_frame
    print(f"[edge_node] Video: {frame_width}x{frame_height} @ {src_fps:.1f} FPS")
    if target_frame:
        print(f"[edge_node] Target frame: {target_frame} "
              f"(ByteTrack warms up on frames 1–{target_frame-1})")

    # ── Local YOLO model (yolov8n for ByteTrack) ──────────────────────────────
    # This is separate from the cloud's YOLO-World.
    # The edge detector handles real-time per-frame detection;
    # the cloud handles semantic verification and identity anchoring.
    print("[edge_node] Loading yolov8n (local edge detector) ...")
    local_model = YOLO("yolov8n.pt")

    # ── Components ────────────────────────────────────────────────────────────
    decider = Decider(frame_width)
    logger  = BenchmarkLogger(args.csv, args.latency_ms)
    writer  = make_video_writer(args.output, src_fps, frame_width, frame_height)

    cloud: Optional[CloudClient] = None
    if args.mode in ("cloud", "full"):
        cloud = CloudClient(args.cloud_host, args.cloud_port,
                            timeout_ms=2000, latency_ms=args.latency_ms)

    # ── State variables ───────────────────────────────────────────────────────
    frame_number      = 0
    target_box        = None       # [x1, y1, x2, y2]
    target_track_id   = None       # ByteTrack track ID for our target
    prev_track_id     = None       # for detecting ID switches
    stored_embedding  = None       # CLIP embedding reference (cloud modes only)
    fps               = 0.0
    warmup_tracks     = None       # ByteTrack output at the acquisition frame

    # ── Target-frame warmup: run ByteTrack on frames 1..target_frame-1 ────────
    # This gives ByteTrack time to build stable track IDs before we ACQUIRE.
    # Critical for reproducibility: same --target-frame value across all 3
    # ablation modes guarantees we attempt to track the identical person.
    warmup_end = (target_frame - 1) if target_frame and target_frame > 1 else 0
    for _ in range(warmup_end):
        ret, wf = cap.read()
        if not ret:
            break
        frame_number += 1
        local_model.track(wf, tracker="bytetrack.yaml", persist=True, verbose=False)
    if warmup_end:
        print(f"[edge_node] ByteTrack warmed up through frame {frame_number}.")

    # ── Read acquisition frame ────────────────────────────────────────────────
    ret, acq_frame = cap.read()
    if not ret:
        print("[edge_node] ERROR: cannot read acquisition frame.")
        sys.exit(1)
    frame_number += 1

    # Run ByteTrack on this frame to get live track IDs for IoU association
    warmup_tracks = local_model.track(
        acq_frame, tracker="bytetrack.yaml", persist=True, verbose=False)

    # ── Initial acquisition ───────────────────────────────────────────────────
    if args.mode in ("cloud", "full"):
        target_box, stored_embedding, extra = acquire_target_cloud(
            cloud, cap, acq_frame, args.prompt, args.mode, decider)
        frame_number += extra      # frames consumed during retry
        if target_box is not None:
            target_track_id = associate_track_id(warmup_tracks, target_box)
            prev_track_id   = target_track_id
    else:
        target_box, target_track_id = acquire_target_local(warmup_tracks, decider)
        prev_track_id = target_track_id

    # ── Per-frame loop ────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1
        t_frame_start = time.perf_counter()

        # Reset per-frame metrics
        cloud_triggered       = False
        re_acq_latency_ms     = 0.0
        yolo_cloud_ms         = 0.0
        clip_cloud_ms         = 0.0
        network_roundtrip_ms  = 0.0
        cosine_sim_val        = 0.0
        id_switch_event       = False

        # ── Local ByteTrack ───────────────────────────────────────────────────
        t_yolo_local = time.perf_counter()
        track_results = local_model.track(
            frame, tracker="bytetrack.yaml", persist=True, verbose=False)
        yolo_local_ms = (time.perf_counter() - t_yolo_local) * 1000.0

        # Extract target from ByteTrack by known track_id
        target_box, target_conf = get_target_from_tracks(track_results, target_track_id)

        # ── Decider ───────────────────────────────────────────────────────────
        decision = decider.update(target_box, target_conf)
        display_mode = decision   # may be overridden below

        # ── Cloud recovery (cloud / full modes) ───────────────────────────────
        if decision == "RECOVER" and args.mode in ("cloud", "full"):
            cloud_triggered   = True
            no_reid_flag      = (args.mode == "cloud")
            t_recover         = time.perf_counter()

            cloud_resp = cloud.recover(
                frame, args.prompt, stored_embedding, no_reid_flag)
            re_acq_latency_ms = (time.perf_counter() - t_recover) * 1000.0

            if cloud_resp is not None and cloud_resp.get("box") is not None:
                new_box = cloud_resp["box"]
                decider.reset(new_box)
                target_box  = new_box
                target_conf = cloud_resp.get("confidence", 0.0)

                # Update stored embedding if cloud returned one
                if cloud_resp.get("embedding"):
                    stored_embedding = cloud_resp["embedding"]

                # Re-associate ByteTrack track ID
                new_tid = associate_track_id(track_results, new_box)
                if new_tid is not None:
                    if new_tid != prev_track_id and prev_track_id is not None:
                        id_switch_event = True   # Re-ID detected a track swap
                    target_track_id = new_tid
                    prev_track_id   = new_tid

                cosine_sim_val   = cloud_resp.get("reid_cosine_similarity", 0.0)
                yolo_cloud_ms    = cloud_resp.get("yolo_inference_ms", 0.0)
                clip_cloud_ms    = cloud_resp.get("clip_inference_ms", 0.0)
                network_roundtrip_ms = cloud_resp.get("_roundtrip_ms", re_acq_latency_ms)
                display_mode     = "RECOVER"
            else:
                # Cloud returned nothing — LOST
                display_mode    = "LOST"
                target_box      = decider.kalman_predicted_box()
                target_conf     = 0.0

        # ── Local recovery (local mode) ───────────────────────────────────────
        elif decision == "RECOVER" and args.mode == "local":
            cloud_triggered     = False   # no cloud in local mode
            b, c, t             = best_local_detection(track_results)
            if b is not None:
                decider.reset(b)
                if t is not None and t != prev_track_id and prev_track_id is not None:
                    id_switch_event = True
                target_box      = b
                target_conf     = c
                target_track_id = t
                prev_track_id   = t
                display_mode    = "RECOVER"
            else:
                display_mode    = "LOST"
                target_box      = decider.kalman_predicted_box()
                target_conf     = 0.0

        # ── Short-term LOST: use Kalman predicted position ────────────────────
        elif decision == "LOST":
            display_mode = "LOST"
            target_box   = decider.kalman_predicted_box()
            target_conf  = 0.0

        # ── Motor commands ────────────────────────────────────────────────────
        pan_direction = decider.predict_pan_direction()
        angular_vel, linear_vel = compute_motor_commands(
            target_box if display_mode != "LOST" else None,
            decider.baseline_area,
            frame_width,
            pan_direction
        )

        # ── Frame timing ──────────────────────────────────────────────────────
        elapsed = time.perf_counter() - t_frame_start
        fps = 1.0 / max(elapsed, 1e-6)

        # ── Log ───────────────────────────────────────────────────────────────
        logger.log(
            frame_number           = frame_number,
            mode                   = display_mode,
            track_id               = target_track_id,
            tracker_confidence     = target_conf,
            angular_vel            = angular_vel,
            linear_vel             = linear_vel,
            box                    = target_box,
            cloud_call_triggered   = cloud_triggered,
            re_acquisition_latency_ms = re_acq_latency_ms,
            yolo_inference_ms_cloud   = yolo_cloud_ms,
            clip_inference_ms_cloud   = clip_cloud_ms,
            network_roundtrip_ms   = network_roundtrip_ms,
            reid_cosine_similarity = cosine_sim_val,
            id_switch_event        = id_switch_event,
            yolo_local_inference_ms= yolo_local_ms,
            fps                    = fps,
        )

        # ── Visual overlay ────────────────────────────────────────────────────
        draw_overlay(
            frame, display_mode, target_box,
            angular_vel, linear_vel, fps,
            cosine_sim_val, cloud_triggered,
            reid_enabled=(args.mode == "full"),
            track_id=target_track_id,
        )

        # ── Output ────────────────────────────────────────────────────────────
        writer.write(frame)

        if not args.no_display:
            cv2.imshow("VisionGround", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[edge_node] 'q' pressed — stopping.")
                break

        # Progress print every 100 frames
        if frame_number % 100 == 0:
            print(f"[edge_node] Frame {frame_number:5d}  "
                  f"mode={display_mode:8s}  fps={fps:.1f}  "
                  f"cloud_calls={logger._cloud_calls}")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    writer.release()
    if not args.no_display:
        cv2.destroyAllWindows()
    if cloud is not None:
        cloud.close()

    logger.close()
    print(f"[edge_node] Annotated video saved → {args.output}")


if __name__ == "__main__":
    main()
