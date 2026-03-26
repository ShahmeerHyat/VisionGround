"""
prepare_dataset.py — MOT17-04 Dataset Setup | VisionGround
===========================================================
MOT17-04 is the ETH Bahnhof (Zurich train station) sequence from the
MOTChallenge benchmark.  It contains 1050 frames at 30 FPS, 83 unique
pedestrian IDs, and heavy crowd density — ideal for stressing CLIP Re-ID.

This script:
  1. Checks if MOT17-04 is already present
  2. If not, provides step-by-step download instructions
  3. Verifies the folder structure after download
  4. Prints the exact command to run the tracking system on it
  5. Also downloads a fallback crowded video for quick testing

Usage:
  python prepare_dataset.py
  python prepare_dataset.py --mot-path /path/to/MOT17

Citation for your paper:
  Leal-Taixé et al., "MOTChallenge 2015: Towards a Benchmark for
  Multi-Object Tracking", arXiv:1504.01942, 2015.
  Dataset: https://motchallenge.net
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import zipfile
import argparse
import urllib.request
import configparser

# ── Config ─────────────────────────────────────────────────────────────────────
# The sequence we want: MOT17-04 (ETH Bahnhof, crowded, static camera)
# All three detector variants (FRCNN/DPM/SDP) contain identical image frames.
# We use FRCNN simply because it's listed first.
TARGET_SEQ     = "MOT17-04-FRCNN"
TARGET_SEQ_DIR = os.path.join("datasets", TARGET_SEQ, "img1")

# Fallback: a real crowded pedestrian video for quick testing without MOT17
FALLBACK_URL  = ("https://github.com/intel-iot-devkit/sample-videos"
                 "/raw/master/face-demographics-walking.mp4")
FALLBACK_PATH = os.path.join("datasets", "face-demographics-walking.mp4")

# MOT17 download instructions (direct download requires free registration)
MOT17_DOWNLOAD_URL  = "https://motchallenge.net/data/MOT17.zip"
MOT17_REGISTER_URL  = "https://motchallenge.net"


# ══════════════════════════════════════════════════════════════════════════════
# Verification
# ══════════════════════════════════════════════════════════════════════════════

def verify_mot17_sequence(seq_img_dir: str) -> bool:
    """Check that the MOT17-04 img1 folder exists and has enough frames."""
    if not os.path.isdir(seq_img_dir):
        return False
    frames = [f for f in os.listdir(seq_img_dir)
              if f.endswith(".jpg") or f.endswith(".png")]
    if len(frames) < 100:
        print(f"  WARNING: only {len(frames)} frames found — may be incomplete.")
        return False
    return True


def read_seqinfo(seq_dir: str) -> dict:
    """Parse MOT17 seqinfo.ini for sequence metadata."""
    ini = os.path.join(os.path.dirname(seq_dir), "seqinfo.ini")
    if not os.path.exists(ini):
        return {}
    cfg = configparser.ConfigParser()
    cfg.read(ini)
    try:
        return dict(cfg["Sequence"])
    except KeyError:
        return {}


def check_gt(seq_dir: str) -> bool:
    """Check whether ground-truth annotations exist (needed for evaluate.py)."""
    gt = os.path.join(os.path.dirname(seq_dir), "gt", "gt.txt")
    return os.path.exists(gt)


# ══════════════════════════════════════════════════════════════════════════════
# Zip extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_mot17_zip(zip_path: str, out_dir: str):
    """Extract only MOT17-04-FRCNN from the full MOT17 zip (saves disk space)."""
    print(f"\n[prepare] Extracting {TARGET_SEQ} from {zip_path} ...")
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.namelist()
                   if m.startswith(f"train/{TARGET_SEQ}/")]
        if not members:
            # Try without train/ prefix (some MOT17 zips differ)
            members = [m for m in zf.namelist()
                       if TARGET_SEQ in m]
        if not members:
            print(f"[prepare] ERROR: {TARGET_SEQ} not found in zip.")
            print(f"  Contents (first 20): {zf.namelist()[:20]}")
            return False
        print(f"[prepare] Extracting {len(members)} files ...")
        for m in members:
            zf.extract(m, out_dir)
    print("[prepare] Extraction complete.")
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Fallback video download
# ══════════════════════════════════════════════════════════════════════════════

def download_fallback(out_path: str):
    """Download a real crowded pedestrian video for quick local testing."""
    if os.path.exists(out_path):
        print(f"[prepare] Fallback video already exists: {out_path}")
        return True
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"[prepare] Downloading fallback video ...")
    try:
        req = urllib.request.Request(FALLBACK_URL,
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, \
             open(out_path, "wb") as f:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"  {pct:.0f}%  ({downloaded//1024}KB)", end="\r")
        print(f"\n[prepare] Saved: {out_path}")
        return True
    except Exception as exc:
        print(f"[prepare] Fallback download failed: {exc}")
        return False


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Prepare MOT17-04 for VisionGround")
    ap.add_argument("--mot-path", default=None,
                    help="Path to extracted MOT17 folder (if you already downloaded it)")
    ap.add_argument("--mot-zip", default=None,
                    help="Path to MOT17.zip (will extract MOT17-04 from it)")
    ap.add_argument("--skip-fallback", action="store_true",
                    help="Skip downloading the fallback video")
    args = ap.parse_args()

    os.makedirs("datasets", exist_ok=True)
    print("\n" + "=" * 60)
    print("  VisionGround — Dataset Preparation")
    print("=" * 60)

    # ── Step 1: locate or extract MOT17-04 ────────────────────────────────────
    seq_img_dir = TARGET_SEQ_DIR

    # Allow --mot-path to override default location
    if args.mot_path:
        candidate = os.path.join(args.mot_path, TARGET_SEQ, "img1")
        if os.path.isdir(candidate):
            seq_img_dir = candidate
        else:
            # Maybe they pointed directly at the img1 folder
            if os.path.isdir(args.mot_path):
                seq_img_dir = args.mot_path

    # Extract from zip if provided
    if args.mot_zip and not verify_mot17_sequence(seq_img_dir):
        ok = extract_mot17_zip(args.mot_zip, "datasets")
        if ok:
            # Zip extracts as train/MOT17-04-FRCNN/...
            seq_img_dir = os.path.join("datasets", "train", TARGET_SEQ, "img1")

    # ── Step 2: report status ──────────────────────────────────────────────────
    print(f"\n[prepare] Looking for MOT17-04 at: {seq_img_dir}")
    mot17_ready = verify_mot17_sequence(seq_img_dir)

    if mot17_ready:
        info = read_seqinfo(seq_img_dir)
        frames = len([f for f in os.listdir(seq_img_dir)
                      if f.endswith(".jpg") or f.endswith(".png")])
        has_gt = check_gt(seq_img_dir)

        print("\n  MOT17-04 STATUS: READY")
        print(f"  Path         : {seq_img_dir}")
        print(f"  Frames       : {frames}")
        print(f"  FPS          : {info.get('framerate', 'unknown')}")
        print(f"  Resolution   : {info.get('imwidth','?')}x{info.get('imheight','?')}")
        print(f"  Ground truth : {'YES - evaluate.py will work' if has_gt else 'NOT FOUND'}")

    else:
        print("\n  MOT17-04 STATUS: NOT FOUND")
        print("\n" + "-" * 60)
        print("  HOW TO DOWNLOAD MOT17 (free, takes ~2 minutes):")
        print("─" * 60)
        print(f"  1. Register (free) at: {MOT17_REGISTER_URL}")
        print(f"  2. Download MOT17.zip from: {MOT17_DOWNLOAD_URL}")
        print(f"     (approx 5.5 GB for all sequences)")
        print(f"  3. Run this script with the zip:")
        print(f"     python prepare_dataset.py --mot-zip path/to/MOT17.zip")
        print()
        print("  OR, if you already extracted it:")
        print("     python prepare_dataset.py --mot-path path/to/MOT17/train")
        print()
        print("  If you only want MOT17-04, extract just:")
        print(f"     MOT17.zip: train/{TARGET_SEQ}/")
        print("─" * 60)

    # ── Step 3: fallback video ─────────────────────────────────────────────────
    if not args.skip_fallback:
        print("\n[prepare] Downloading fallback crowded pedestrian video ...")
        fallback_ok = download_fallback(FALLBACK_PATH)
    else:
        fallback_ok = os.path.exists(FALLBACK_PATH)

    # ── Step 4: print run commands ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  READY TO RUN")
    print("=" * 60)

    if mot17_ready:
        print("\n  [MOT17-04]  Full pipeline with Re-ID stress test:")
        print(f"    python edge_node.py \\")
        print(f"        --source {seq_img_dir} \\")
        print(f"        --prompt \"person\" \\")
        print(f"        --target-frame 50 \\")
        print(f"        --output output_mot17.mp4 \\")
        print(f"        --csv benchmark_mot17.csv")
        print()
        print("  [Ablation]  All 3 modes on MOT17-04:")
        print(f"    python run_ablation.py \\")
        print(f"        --source {seq_img_dir} \\")
        print(f"        --prompt \"person\" \\")
        print(f"        --target-frame 50")
        print()
        if has_gt:
            print("  [Evaluate]  Compute metrics against GT:")
            gt_path = os.path.join(os.path.dirname(seq_img_dir), "gt", "gt.txt")
            print(f"    python evaluate.py \\")
            print(f"        --csv benchmark_mot17_full.csv \\")
            print(f"        --gt {gt_path} \\")
            print(f"        --target-frame 50")

    if fallback_ok:
        print(f"\n  [FALLBACK]  Quick test (no MOT17 needed):")
        print(f"    python edge_node.py \\")
        print(f"        --source {FALLBACK_PATH} \\")
        print(f"        --prompt \"person\" \\")
        print(f"        --target-frame 10")

    print("\n  NOTE: --target-frame 50 means ByteTrack warms up on frames 1-49,")
    print("  then ACQUIRE fires on frame 50.  Use the SAME value for all")
    print("  ablation modes to guarantee you track the same person.")
    print()


if __name__ == "__main__":
    main()
