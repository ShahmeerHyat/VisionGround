# VisionGround

**Cloud-Edge Collaborative Autonomous Object Tracking**

A split-compute architecture simulation for research. The system divides inference between:
- **Cloud node**: YOLO-World (open-vocabulary detection) + CLIP (visual Re-ID)
- **Edge node**: yolov8n + ByteTrack (real-time tracking) + confidence-gated cloud offloading

---

## Installation

### 1. PyTorch (CUDA 12.8 — RTX 5060 / Blackwell)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 2. All other dependencies
```bash
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

Models download automatically on first run (YOLO-World ~50MB, CLIP ViT-B/32 ~340MB).

---

## Running

### Standard run (full system)
```bash
# Terminal 1 — start cloud node
python cloud_node.py

# Terminal 2 — start edge node
python edge_node.py
```

### Change the tracking target
```bash
python edge_node.py --prompt "person in red jacket"
python edge_node.py --prompt "dog"
python edge_node.py --prompt "yellow backpack"
```

### Use your own video
```bash
python edge_node.py --source path/to/video.mp4 --prompt "person"
```

### Use webcam
```bash
python edge_node.py --source 0
```

---

## Ablation Modes

Three modes are provided for paper comparison (Table 1):

| Flag | Mode | Description |
|------|------|-------------|
| `--mode full` | **C — Full system** (default) | Cloud recovery + CLIP Re-ID |
| `--mode cloud` | **B — Cloud, no Re-ID** | Cloud recovery, YOLO confidence only |
| `--mode local` | **A — Local only** | yolov8n + ByteTrack, no cloud |

```bash
# Run ablation mode B (no Re-ID)
python edge_node.py --mode cloud

# Run ablation mode A (local only, no cloud needed)
python edge_node.py --mode local
```

---

## Automated Ablation (generates paper Table 1)

Runs all three modes on the same video and outputs a comparison table:

```bash
python run_ablation.py
python run_ablation.py --source video.mp4 --prompt "person"
```

### WiFi latency simulation (for latency-vs-performance curves)
```bash
python run_ablation.py --latency-ms 0
python run_ablation.py --latency-ms 50
python run_ablation.py --latency-ms 100
python run_ablation.py --latency-ms 150
python run_ablation.py --latency-ms 200
```

Each run produces `ablation_results.txt`. Collect these across latency levels to generate the paper's latency sweep figure.

---

## Output Files

| File | Description |
|------|-------------|
| `output.mp4` | Annotated video with bounding box, mode, FPS, motor command overlays |
| `benchmark_results.csv` | Per-frame statistics for all paper metrics |
| `ablation_results.txt` | Formatted comparison table (from `run_ablation.py`) |
| `benchmark_local/cloud/full.csv` | Per-mode CSVs from ablation runner |

---

## CSV Columns (benchmark_results.csv)

| Column | Description |
|--------|-------------|
| `mode` | TRACK / RECOVER / LOST |
| `track_id` | ByteTrack target ID |
| `tracker_confidence` | Local YOLO detection confidence |
| `angular_vel` | Simulated pan motor command [-1, 1] |
| `linear_vel` | Simulated zoom motor command {-1, 0, 1} |
| `cloud_call_triggered` | True when RECOVER sent to cloud |
| `re_acquisition_latency_ms` | Full round-trip time for cloud recovery |
| `yolo_inference_ms_cloud` | YOLO-World inference time on cloud |
| `clip_inference_ms_cloud` | CLIP embedding time on cloud |
| `network_roundtrip_ms` | Measured network RTT |
| `reid_cosine_similarity` | CLIP cosine similarity during recovery |
| `id_switch_event` | True when ByteTrack track ID changed after recovery |
| `simulated_latency_ms` | Injected artificial latency per direction |
| `fps` | Measured frame processing rate |

---

## Architecture

```
┌─────────────────────────────────┐     ZeroMQ      ┌──────────────────────────────┐
│         CLOUD NODE              │◄───────────────►│         EDGE NODE            │
│  YOLO-World (open-vocab detect) │   port 5555     │  yolov8n (local detector)    │
│  CLIP ViT-B/32 (Re-ID embed)    │                 │  ByteTrack (multi-obj track) │
│  Handles: ACQUIRE, RECOVER      │                 │  Decider (confidence gate)   │
└─────────────────────────────────┘                 │  BenchmarkLogger (CSV)       │
                                                     └──────────────────────────────┘
```

**Decider thresholds** (tune for sensitivity analysis):
- `CONFIDENCE_THRESHOLD = 0.35`
- `MAX_LOST_FRAMES = 10`
- `AREA_CHANGE_THRESHOLD = 0.70`
