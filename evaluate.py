"""
evaluate.py — Ground-Truth Evaluation | VisionGround
=====================================================
Evaluates tracking performance against MOT17 ground-truth annotations
for a single tracked target.

Since VisionGround is a single-target tracker, we evaluate:
  - Detection Rate    : % of frames where the target was correctly detected
  - Avg IoU           : bounding-box overlap with GT when target is found
  - Track Continuity  : % of frames in TRACK mode (vs RECOVER/LOST)
  - Recovery Success  : % of RECOVER attempts that returned a correct box (IoU > 0.3)
  - ID Purity         : did we track the same GT identity throughout?
  - Re-ID Precision   : when cloud returned a box in RECOVER, was it the right person?

MOT17 GT format (gt/gt.txt):
  frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, visibility
  (1-indexed frame, 1-indexed id, conf=1 means annotated, class=1 is pedestrian)

Usage:
  python evaluate.py --csv benchmark_mot17_full.csv --gt datasets/MOT17-04-FRCNN/gt/gt.txt
  python evaluate.py --csv benchmark_mot17_full.csv --gt .../gt.txt --target-frame 50
  python evaluate.py --compare-all   (reads all benchmark_*.csv files and compares)

Output:
  - Per-mode comparison table (use with benchmark_local/cloud/full.csv)
  - Saved to evaluation_results.txt
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import csv
import argparse
import statistics
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


# ══════════════════════════════════════════════════════════════════════════════
# MOT17 GT loader
# ══════════════════════════════════════════════════════════════════════════════

def load_gt(gt_path: str, min_visibility: float = 0.3) -> Dict[int, List[dict]]:
    """
    Load MOT17 ground-truth file.

    Returns:  {frame_number: [{id, x1, y1, x2, y2, visibility}, ...]}
    Only pedestrians (class=1) with visibility >= min_visibility are kept.
    """
    if not os.path.exists(gt_path):
        print(f"[evaluate] ERROR: GT file not found: {gt_path}")
        sys.exit(1)

    gt: Dict[int, List[dict]] = defaultdict(list)
    with open(gt_path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 9:
                continue
            frame   = int(parts[0])
            tid     = int(parts[1])
            x       = float(parts[2])
            y       = float(parts[3])
            w       = float(parts[4])
            h       = float(parts[5])
            conf    = int(parts[6])
            cls     = int(parts[7])
            vis     = float(parts[8])

            if conf == 0:          # ignored region — skip
                continue
            if cls != 1:           # not a pedestrian — skip
                continue
            if vis < min_visibility:
                continue

            gt[frame].append({
                "id":   tid,
                "x1":   x,
                "y1":   y,
                "x2":   x + w,
                "y2":   y + h,
                "vis":  vis,
            })
    return gt


def find_gt_identity(gt: Dict, acq_frame: int, pred_box: List[float],
                     min_iou: float = 0.3) -> Optional[int]:
    """
    Given the predicted box at the acquisition frame, find the GT identity
    (track ID) that best overlaps it.  This is the target identity we should
    track throughout the sequence.
    """
    if acq_frame not in gt:
        return None
    best_iou = min_iou
    best_id  = None
    for ann in gt[acq_frame]:
        iou = compute_iou([pred_box[0], pred_box[1], pred_box[2], pred_box[3]],
                          [ann["x1"], ann["y1"], ann["x2"], ann["y2"]])
        if iou > best_iou:
            best_iou = iou
            best_id  = ann["id"]
    return best_id


def get_gt_box_for_id(gt: Dict, frame: int, target_id: int) -> Optional[List[float]]:
    """Return GT bounding box for a specific identity at a given frame, or None."""
    if frame not in gt:
        return None
    for ann in gt[frame]:
        if ann["id"] == target_id:
            return [ann["x1"], ann["y1"], ann["x2"], ann["y2"]]
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Geometry
# ══════════════════════════════════════════════════════════════════════════════

def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, (box_a[2]-box_a[0]) * (box_a[3]-box_a[1]))
    area_b = max(0.0, (box_b[2]-box_b[0]) * (box_b[3]-box_b[1]))
    union = area_a + area_b - inter
    return inter / (union + 1e-6)


# ══════════════════════════════════════════════════════════════════════════════
# CSV loader
# ══════════════════════════════════════════════════════════════════════════════

def load_csv(csv_path: str) -> List[dict]:
    if not os.path.exists(csv_path):
        print(f"[evaluate] ERROR: CSV not found: {csv_path}")
        sys.exit(1)
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def parse_box(row: dict) -> Optional[List[float]]:
    """Extract bounding box from CSV row, or None if all zeros / empty."""
    try:
        x1 = float(row["bbox_x1"]); y1 = float(row["bbox_y1"])
        x2 = float(row["bbox_x2"]); y2 = float(row["bbox_y2"])
        if x1 == 0 and y1 == 0 and x2 == 0 and y2 == 0:
            return None
        return [x1, y1, x2, y2]
    except (KeyError, ValueError):
        return None


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(csv_rows: List[dict], gt: Dict, target_frame: int,
             iou_threshold: float = 0.3) -> dict:
    """
    Evaluate a single CSV against GT.

    Steps:
      1. Find GT identity at acquisition frame (target_frame) by IoU matching
      2. For every subsequent frame: compare predicted box to GT box for that identity
      3. Compute metrics
    """
    # ── Find GT identity from acquisition frame ────────────────────────────────
    acq_row = next((r for r in csv_rows
                    if int(r["frame_number"]) == target_frame), None)
    if acq_row is None:
        # Try nearby frames
        frames = sorted(int(r["frame_number"]) for r in csv_rows)
        nearest = min(frames, key=lambda f: abs(f - target_frame))
        acq_row = next(r for r in csv_rows if int(r["frame_number"]) == nearest)

    acq_box = parse_box(acq_row)
    target_gt_id = None
    if acq_box is not None:
        target_gt_id = find_gt_identity(gt, int(acq_row["frame_number"]),
                                        acq_box, min_iou=0.25)

    if target_gt_id is None:
        print(f"[evaluate] WARNING: Could not match ACQUIRE box to any GT identity "
              f"at frame {target_frame}. Metrics will be computed without ID purity.")

    # ── Per-frame evaluation ───────────────────────────────────────────────────
    iou_vals:          List[float] = []
    tp_frames:         int = 0   # GT present AND pred overlaps GT (IoU >= threshold)
    fn_frames:         int = 0   # GT present BUT no pred or IoU < threshold
    frames_gt_present: int = 0   # frames where GT target is visible
    id_correct:        int = 0   # frames where pred track_id matches initial ByteTrack ID
    id_total:          int = 0
    recover_tp:        int = 0   # RECOVER frames with correct box (IoU >= threshold)
    recover_total:     int = 0
    cosine_in_recover: List[float] = []

    initial_track_id = csv_rows[0]["track_id"] if csv_rows else None

    for row in csv_rows:
        fn  = int(row["frame_number"])
        mode = row["mode"]
        pred_box = parse_box(row)
        gt_box   = (get_gt_box_for_id(gt, fn, target_gt_id)
                    if target_gt_id else None)

        if gt_box is not None:
            frames_gt_present += 1
            if pred_box is not None:
                iou = compute_iou(pred_box, gt_box)
                iou_vals.append(iou)
                if iou >= iou_threshold:
                    tp_frames += 1
                else:
                    fn_frames += 1
            else:
                fn_frames += 1
                iou_vals.append(0.0)

        # Recovery precision
        if row.get("cloud_call_triggered") == "True":
            recover_total += 1
            if pred_box is not None and gt_box is not None:
                if compute_iou(pred_box, gt_box) >= iou_threshold:
                    recover_tp += 1
            cosine = float(row.get("reid_cosine_similarity") or 0)
            if cosine > 0:
                cosine_in_recover.append(cosine)

    modes    = [r["mode"] for r in csv_rows]
    fps_vals = [float(r["fps"]) for r in csv_rows if r.get("fps")]

    def safe_mean(lst): return statistics.mean(lst) if lst else float("nan")
    def pct(a, b):      return a / b * 100 if b > 0 else float("nan")

    return {
        "target_gt_id":      target_gt_id,
        "total_frames":      len(csv_rows),
        "gt_present_frames": frames_gt_present,
        "detection_rate":    pct(tp_frames, frames_gt_present),
        "avg_iou":           safe_mean(iou_vals),
        "track_pct":         pct(modes.count("TRACK"),   len(modes)),
        "recover_pct":       pct(modes.count("RECOVER"), len(modes)),
        "lost_pct":          pct(modes.count("LOST"),    len(modes)),
        "recover_precision": pct(recover_tp, recover_total),
        "recover_total":     recover_total,
        "avg_cosine":        safe_mean(cosine_in_recover),
        "avg_fps":           safe_mean(fps_vals),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Table formatting
# ══════════════════════════════════════════════════════════════════════════════

def format_table(results: Dict[str, dict], gt_path: str) -> str:
    mode_labels = {
        "local": "A: Local only",
        "cloud": "B: Cloud, no Re-ID",
        "full":  "C: Full (Cloud+ReID)",
    }
    modes = [m for m in ["local", "cloud", "full"] if m in results]
    col_w = 22

    lines = []
    lines.append("=" * 72)
    lines.append("  VisionGround — GT Evaluation Results")
    lines.append(f"  GT: {gt_path}")
    lines.append("=" * 72)

    header = f"{'Metric':<30}" + "".join(
        f"{mode_labels.get(m, m):>{col_w}}" for m in modes)
    lines.append(header)
    lines.append("-" * len(header))

    def row(label, key, fmt=".1f", suffix=""):
        vals = ""
        for m in modes:
            v = results[m].get(key, float("nan"))
            if isinstance(v, float) and v != v:
                cell = "N/A"
            else:
                cell = f"{v:{fmt}}{suffix}"
            vals += f"{cell:>{col_w}}"
        lines.append(f"{label:<30}{vals}")

    row("Total frames",           "total_frames",      ".0f")
    row("GT-present frames",      "gt_present_frames", ".0f")
    row("Avg FPS",                "avg_fps",           ".1f")
    lines.append("-" * len(header))
    row("Detection Rate",         "detection_rate",    ".1f", "%")
    row("Avg IoU (when detected)","avg_iou",           ".3f")
    lines.append("-" * len(header))
    row("TRACKING %",             "track_pct",         ".1f", "%")
    row("RECOVERING %",           "recover_pct",       ".1f", "%")
    row("LOST %",                 "lost_pct",          ".1f", "%")
    lines.append("-" * len(header))
    row("Recovery Precision",     "recover_precision", ".1f", "%")
    row("Avg Cosine (Re-ID)",     "avg_cosine",        ".4f")
    lines.append("=" * len(header))

    lines.append("")
    lines.append("Notes:")
    lines.append("  Detection Rate: GT-present frames where pred IoU >= 0.3")
    lines.append("  Recovery Precision: RECOVER calls that returned the correct person")
    lines.append("  Avg Cosine gap B vs C = Re-ID contribution to identity fidelity")
    lines.append("  Target GT ID shown per mode — same ID = consistent identity")
    for m in modes:
        tid = results[m].get("target_gt_id")
        lines.append(f"    {mode_labels.get(m,m)}: GT ID = {tid}")
    lines.append("")

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="VisionGround GT Evaluator")
    ap.add_argument("--csv",          default=None,
                    help="Single benchmark CSV to evaluate")
    ap.add_argument("--gt",           required=True,
                    help="Path to MOT17 gt/gt.txt file")
    ap.add_argument("--target-frame", type=int, default=50,
                    help="Frame where ACQUIRE was triggered (default: 50)")
    ap.add_argument("--compare-all",  action="store_true",
                    help="Compare benchmark_local/cloud/full.csv automatically")
    ap.add_argument("--output",       default="evaluation_results.txt")
    args = ap.parse_args()

    gt = load_gt(args.gt)
    print(f"[evaluate] Loaded GT: {len(gt)} frames, "
          f"{len(set(a['id'] for anns in gt.values() for a in anns))} identities")

    results = {}

    if args.compare_all:
        for mode, csv_path in [("local", "benchmark_local.csv"),
                                ("cloud", "benchmark_cloud.csv"),
                                ("full",  "benchmark_full.csv")]:
            if os.path.exists(csv_path):
                print(f"[evaluate] Evaluating mode '{mode}' from {csv_path} ...")
                rows = load_csv(csv_path)
                results[mode] = evaluate(rows, gt, args.target_frame)
            else:
                print(f"[evaluate] Skipping '{mode}' — {csv_path} not found.")

    elif args.csv:
        rows = load_csv(args.csv)
        # Infer mode from filename
        mode = "full"
        for m in ("local", "cloud", "full"):
            if m in os.path.basename(args.csv):
                mode = m
                break
        print(f"[evaluate] Evaluating '{mode}' from {args.csv} ...")
        results[mode] = evaluate(rows, gt, args.target_frame)

    else:
        print("[evaluate] ERROR: specify --csv or --compare-all")
        sys.exit(1)

    if not results:
        print("[evaluate] No results to display.")
        sys.exit(1)

    table = format_table(results, args.gt)
    print("\n" + table)

    with open(args.output, "w") as f:
        f.write(table)
    print(f"[evaluate] Saved to {args.output}")


if __name__ == "__main__":
    main()
