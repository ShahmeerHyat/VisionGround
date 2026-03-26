"""
run_ablation.py — Automated Ablation Runner | VisionGround
===========================================================
Runs all three ablation modes on the same video sequentially and produces
a formatted comparison table for paper Table 1.

Modes:
  A  local  — yolov8n + ByteTrack, no cloud interaction
  B  cloud  — cloud recovery, YOLO confidence only (no Re-ID)
  C  full   — cloud recovery + CLIP Re-ID scoring (full system)

The cloud node is started automatically as a subprocess for modes B and C.

Usage:
  python run_ablation.py
  python run_ablation.py --source video.mp4 --prompt "person"
  python run_ablation.py --latency-ms 100   (simulate 100ms one-way WiFi)
  python run_ablation.py --modes local full (run only specific modes)

Output files produced:
  benchmark_local.csv, benchmark_cloud.csv, benchmark_full.csv
  output_local.mp4,    output_cloud.mp4,    output_full.mp4
  ablation_results.txt  ← formatted comparison table

Paper note:
  Run this script at each simulated latency level (0, 50, 100, 150, 200 ms)
  to generate the latency-vs-performance curves.
  The script records all metrics needed to produce:
    - Table 1: mode comparison at latency=0
    - Figure X: latency sweep curves (run with different --latency-ms values)
"""

import sys
import os
import csv
import time
import argparse
import subprocess
import signal
import statistics
from typing import Optional

import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# Argument parsing
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="VisionGround Ablation Runner")
    p.add_argument("--source",      default=None,
                   help="Video path (omit to use sample_video.mp4)")
    p.add_argument("--prompt",      default="person",
                   help='Text prompt, e.g. "person in blue shirt"')
    p.add_argument("--latency-ms",  type=int, default=0,
                   help="Simulated one-way WiFi latency in ms (applied to cloud modes)")
    p.add_argument("--modes",       nargs="+",
                   choices=["local", "cloud", "full"],
                   default=["local", "cloud", "full"],
                   help="Which modes to run (default: all three)")
    p.add_argument("--cloud-warmup-secs", type=int, default=15,
                   help="Seconds to wait for cloud node models to load")
    p.add_argument("--output-dir",  default=".",
                   help="Directory for CSV and video outputs")
    p.add_argument("--target-frame", type=int, default=50,
                   help="Frame where ACQUIRE is triggered (default: 50)")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Cloud node process management
# ══════════════════════════════════════════════════════════════════════════════

def start_cloud_node(warmup_secs: int) -> subprocess.Popen:
    """Spawn cloud_node.py in a subprocess and wait for models to load."""
    print(f"\n[ablation] Starting cloud node (waiting {warmup_secs}s for model load)...")
    proc = subprocess.Popen(
        [sys.executable, "cloud_node.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    # Wait for the "Ready" message or timeout
    deadline = time.time() + warmup_secs
    while time.time() < deadline:
        line = proc.stdout.readline()
        if line:
            print(f"  [cloud] {line.rstrip()}")
        if "Ready" in line or "Listening" in line:
            print("[ablation] Cloud node ready.\n")
            return proc
        if proc.poll() is not None:
            print("[ablation] ERROR: cloud node exited unexpectedly.")
            sys.exit(1)
    print(f"[ablation] WARNING: cloud node warmup timeout ({warmup_secs}s). Proceeding anyway.")
    return proc


def stop_cloud_node(proc: subprocess.Popen):
    """Gracefully terminate the cloud node subprocess."""
    if proc is None or proc.poll() is not None:
        return
    print("\n[ablation] Stopping cloud node ...")
    try:
        proc.send_signal(signal.CTRL_C_EVENT if sys.platform == "win32"
                         else signal.SIGINT)
        proc.wait(timeout=10)
    except Exception:
        proc.terminate()
        proc.wait(timeout=5)
    print("[ablation] Cloud node stopped.")


# ══════════════════════════════════════════════════════════════════════════════
# Edge node runner
# ══════════════════════════════════════════════════════════════════════════════

def run_edge_node(mode: str, source: Optional[str], prompt: str,
                  latency_ms: int, output_dir: str,
                  target_frame: Optional[int] = None) -> tuple:
    """
    Run edge_node.py for a single mode.
    Returns (csv_path, video_path, return_code).
    """
    csv_path   = os.path.join(output_dir, f"benchmark_{mode}.csv")
    video_path = os.path.join(output_dir, f"output_{mode}.mp4")

    cmd = [sys.executable, "edge_node.py",
           "--mode",       mode,
           "--prompt",     prompt,
           "--output",     video_path,
           "--csv",        csv_path,
           "--latency-ms", str(latency_ms),
           "--no-display",
           ]
    if source is not None:
        cmd += ["--source", source]
    if target_frame is not None:
        cmd += ["--target-frame", str(target_frame)]

    print(f"\n[ablation] ── Running mode: {mode.upper()} ──────────────────────")
    print(f"[ablation] Command: {' '.join(cmd)}")
    t0 = time.time()

    result = subprocess.run(cmd)

    elapsed = time.time() - t0
    print(f"[ablation] Mode {mode.upper()} finished in {elapsed:.0f}s  "
          f"(return code {result.returncode})")

    return csv_path, video_path, result.returncode


# ══════════════════════════════════════════════════════════════════════════════
# CSV result parser
# ══════════════════════════════════════════════════════════════════════════════

def parse_csv(csv_path: str) -> Optional[dict]:
    """
    Parse a benchmark CSV and return a summary statistics dict.
    All fields needed for paper Table 1 are included.
    """
    if not os.path.exists(csv_path):
        print(f"[ablation] WARNING: CSV not found: {csv_path}")
        return None

    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print(f"[ablation] WARNING: CSV is empty: {csv_path}")
        return None

    n = len(rows)

    def floats(col):
        return [float(r[col]) for r in rows if r.get(col, "")]

    def bools(col):
        return [r[col].strip().lower() == "true" for r in rows if r.get(col, "")]

    modes = [r.get("mode", "") for r in rows]
    fps_vals     = floats("fps")
    cloud_flags  = bools("cloud_call_triggered")
    id_sw_flags  = bools("id_switch_event")
    cosines      = [float(r["reid_cosine_similarity"]) for r in rows
                    if r.get("reid_cosine_similarity") and
                    float(r["reid_cosine_similarity"]) > 0]
    re_lats      = [float(r["re_acquisition_latency_ms"]) for r in rows
                    if r.get("re_acquisition_latency_ms") and
                    float(r["re_acquisition_latency_ms"]) > 0]
    cloud_yolo   = [float(r["yolo_inference_ms_cloud"]) for r in rows
                    if r.get("yolo_inference_ms_cloud") and
                    float(r["yolo_inference_ms_cloud"]) > 0]
    clip_times   = [float(r["clip_inference_ms_cloud"]) for r in rows
                    if r.get("clip_inference_ms_cloud") and
                    float(r["clip_inference_ms_cloud"]) > 0]
    net_rtt      = [float(r["network_roundtrip_ms"]) for r in rows
                    if r.get("network_roundtrip_ms") and
                    float(r["network_roundtrip_ms"]) > 0]

    cloud_calls = sum(cloud_flags)
    id_switches = sum(id_sw_flags)

    def safe_mean(lst): return statistics.mean(lst) if lst else float("nan")
    def safe_std(lst):  return statistics.stdev(lst) if len(lst) > 1 else 0.0

    return {
        "total_frames":       n,
        "avg_fps":            safe_mean(fps_vals),
        "std_fps":            safe_std(fps_vals),
        "track_pct":          modes.count("TRACK")   / n * 100,
        "recover_pct":        modes.count("RECOVER") / n * 100,
        "lost_pct":           modes.count("LOST")    / n * 100,
        "cloud_calls":        cloud_calls,
        "cloud_call_pct":     cloud_calls / n * 100,
        "id_switches":        id_switches,
        "avg_cosine":         safe_mean(cosines),
        "avg_re_acq_lat_ms":  safe_mean(re_lats),
        "avg_yolo_cloud_ms":  safe_mean(cloud_yolo),
        "avg_clip_ms":        safe_mean(clip_times),
        "avg_net_rtt_ms":     safe_mean(net_rtt),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Table formatter
# ══════════════════════════════════════════════════════════════════════════════

def format_val(v, fmt=".1f"):
    if isinstance(v, float) and (v != v):   # nan check
        return "  N/A "
    return f"{v:{fmt}}"


def print_and_save_table(results: dict, latency_ms: int, output_path: str):
    """
    Print and save the comparison table.
    results: {"local": stats_dict, "cloud": stats_dict, "full": stats_dict}
    """
    modes_order = ["local", "cloud", "full"]
    labels = {
        "local": "A: Local only",
        "cloud": "B: Cloud, no Re-ID",
        "full":  "C: Full (Cloud+ReID)",
    }

    lines = []
    lines.append("=" * 72)
    lines.append("  VisionGround — Ablation Results")
    lines.append(f"  Simulated one-way latency: {latency_ms} ms")
    lines.append("=" * 72)

    # Header
    col_w = 20
    header = f"{'Metric':<28}" + "".join(f"{labels.get(m, m):>{col_w}}" for m in modes_order if m in results)
    lines.append(header)
    lines.append("-" * len(header))

    def row(label, key, fmt=".1f", suffix=""):
        vals = ""
        for m in modes_order:
            if m not in results:
                continue
            v = results[m].get(key, float("nan"))
            cell = format_val(v, fmt) + suffix
            vals += f"{cell:>{col_w}}"
        lines.append(f"{label:<28}{vals}")

    row("Total Frames",            "total_frames",      ".0f")
    row("Avg FPS",                 "avg_fps",           ".1f")
    row("FPS Std Dev",             "std_fps",           ".1f")
    lines.append("-" * len(header))
    row("TRACKING  %",             "track_pct",         ".1f",  "%")
    row("RECOVERING %",            "recover_pct",       ".1f",  "%")
    row("LOST %",                  "lost_pct",          ".1f",  "%")
    lines.append("-" * len(header))
    row("Cloud Calls",             "cloud_calls",       ".0f")
    row("Cloud Call Rate",         "cloud_call_pct",    ".1f",  "%")
    row("ID Switches",             "id_switches",       ".0f")
    lines.append("-" * len(header))
    row("Avg Re-Acq Latency (ms)", "avg_re_acq_lat_ms", ".1f")
    row("Avg YOLO Cloud (ms)",     "avg_yolo_cloud_ms", ".1f")
    row("Avg CLIP Cloud (ms)",     "avg_clip_ms",       ".1f")
    row("Avg Net RTT (ms)",        "avg_net_rtt_ms",    ".1f")
    lines.append("-" * len(header))
    row("Avg Cosine Similarity",   "avg_cosine",        ".4f")
    lines.append("=" * len(header))

    lines.append("")
    lines.append("Notes:")
    lines.append("  Cloud Call Rate: lower = more bandwidth efficient")
    lines.append("  ID Switches: lower = better tracking continuity")
    lines.append("  Cosine Similarity: higher = Re-ID correctly identifies target")
    lines.append("  Mode A has no cloud calls by design (baseline).")
    lines.append("")

    table_str = "\n".join(lines)
    print("\n" + table_str)

    with open(output_path, "w") as f:
        f.write(table_str)
    print(f"[ablation] Table saved → {output_path}\n")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    needs_cloud = any(m in args.modes for m in ("cloud", "full"))
    cloud_proc  = None

    print("\n[ablation] ════════════════════════════════════════════════")
    print("[ablation]  VisionGround Ablation Runner")
    print(f"[ablation]  Modes        : {args.modes}")
    print(f"[ablation]  Prompt       : '{args.prompt}'")
    print(f"[ablation]  Target frame : {args.target_frame}")
    print(f"[ablation]  Latency      : {args.latency_ms} ms/side")
    print(f"[ablation]  Output dir   : {args.output_dir}")
    print("[ablation] ════════════════════════════════════════════════\n")

    try:
        # Start cloud node once for all cloud-requiring modes
        if needs_cloud:
            cloud_proc = start_cloud_node(args.cloud_warmup_secs)

        results = {}

        for mode in args.modes:
            csv_path, video_path, rc = run_edge_node(
                mode         = mode,
                source       = args.source,
                prompt       = args.prompt,
                latency_ms   = args.latency_ms if mode != "local" else 0,
                output_dir   = args.output_dir,
                target_frame = args.target_frame,
            )
            if rc != 0:
                print(f"[ablation] WARNING: mode '{mode}' exited with code {rc}")

            stats = parse_csv(csv_path)
            if stats is not None:
                results[mode] = stats
            else:
                print(f"[ablation] Skipping {mode} in table (no CSV data).")

        # Generate comparison table
        if results:
            table_path = os.path.join(args.output_dir, "ablation_results.txt")
            print_and_save_table(results, args.latency_ms, table_path)
        else:
            print("[ablation] No results to display.")

    finally:
        if cloud_proc is not None:
            stop_cloud_node(cloud_proc)

    print("[ablation] Done.")


if __name__ == "__main__":
    main()
