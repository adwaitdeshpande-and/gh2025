#!/usr/bin/env python3
"""
Preprocessing & Forensics module.

Usage:
    python src/forensics/preprocess.py --input /path/to/video.mp4 --outdir outputs/preproc --frame-skip 30

Outputs:
 - outputs/preproc/original_sha256.txt
 - outputs/preproc/frames/frame_000000.jpg  (cropped frames)
 - outputs/preproc/frame_hashes.json
 - outputs/preproc/manifest.json  (combined metadata + hashes)
 - outputs/preproc/buftool.json (if buftool available)
 - outputs/preproc/exiftool.txt (if exiftool available)
"""
import argparse
import os
import hashlib
import json
import cv2
import datetime
from pathlib import Path
import subprocess
import sys

# Import buftool wrapper (must exist in repo)
try:
    from .buftool_wrapper import run_buftool
except Exception:
    # Try relative import when run as script
    try:
        from buftool_wrapper import run_buftool
    except Exception:
        run_buftool = None

def sha256_file(path, block_size=65536):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            h.update(block)
    return h.hexdigest()

def compute_sha256_bytes(b: bytes):
    h = hashlib.sha256()
    h.update(b)
    return h.hexdigest()

def run_exiftool(path, out_txt):
    """Run exiftool if available (writes output to out_txt)"""
    try:
        proc = subprocess.run(["exiftool", path], capture_output=True, text=True, timeout=30)
        with open(out_txt, "w") as f:
            f.write(proc.stdout)
        return {"status": "ok", "outfile": out_txt}
    except FileNotFoundError:
        return {"status": "not_installed", "message": "exiftool not found"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def extract_frames(video_path, out_frames_dir, frame_skip=30, max_frames=None):
    """
    Extract frames from video using OpenCV.
    frame_skip = 1 -> every frame, 30 -> every 30th frame
    Returns list of dicts: [{"frame_index": i, "timestamp_sec": t, "filename": fname, "sha256": h}, ...]
    """
    os.makedirs(out_frames_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    results = []
    frame_idx = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_skip == 0:
            timestamp_sec = frame_idx / fps
            fname = f"frame_{saved:06d}.jpg"
            out_path = os.path.join(out_frames_dir, fname)
            # encode as JPEG
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                raise RuntimeError("Failed to encode frame to JPEG")
            data = buf.tobytes()
            with open(out_path, "wb") as f:
                f.write(data)
            h = compute_sha256_bytes(data)
            results.append({"frame_index": frame_idx, "timestamp_sec": timestamp_sec, "filename": fname, "sha256": h})
            saved += 1
            if max_frames and saved >= max_frames:
                break
        frame_idx += 1
    cap.release()
    return {"fps": fps, "total_frames": total_frames, "saved_frames": saved, "frames": results}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True, help="Input video/image path")
    parser.add_argument("--outdir", "-o", default="outputs/preproc", help="Output directory to store manifest & frames")
    parser.add_argument("--frame-skip", type=int, default=30, help="Save every Nth frame (frame skip). Default 30.")
    parser.add_argument("--max-frames", type=int, default=200, help="Maximum frames to save (for demo). Default 200.")
    parser.add_argument("--use-buftool", action="store_true", help="Attempt to run buftool (if installed)")
    parser.add_argument("--use-exiftool", action="store_true", help="Attempt to run exiftool (if installed)")
    args = parser.parse_args()

    inp = args.input
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    frames_dir = outdir / "frames"
    frames_dir.mkdir(exist_ok=True)

    # 1) SHA256 of original file
    if not os.path.exists(inp):
        print("Input file not found:", inp)
        sys.exit(2)
    file_hash = sha256_file(inp)
    with open(outdir / "original_sha256.txt", "w") as f:
        f.write(file_hash + "\n")
    print("Original file SHA256:", file_hash)

    manifest = {
        "input_file": os.path.abspath(inp),
        "original_sha256": file_hash,
        "processed_at": datetime.datetime.utcnow().isoformat() + "Z",
        "tools": {},
    }

    # 2) exiftool optional
    if args.use_exiftool:
        exif_out = outdir / "exiftool.txt"
        res_exif = run_exiftool(inp, str(exif_out))
        manifest["tools"]["exiftool"] = res_exif

    # 3) buftool optional
    if args.use_buftool and run_buftool is not None:
        try:
            buftool_res = run_buftool(inp)
            # save raw buftool json if dict
            if isinstance(buftool_res, dict):
                with open(outdir / "buftool.json", "w") as f:
                    json.dump(buftool_res, f, indent=2)
            manifest["tools"]["buftool"] = {"status": "ran", "summary": "see buftool.json"}
        except Exception as e:
            manifest["tools"]["buftool"] = {"status": "error", "message": str(e)}
    else:
        manifest["tools"]["buftool"] = {"status": "skipped_or_unavailable"}

    # 4) extract frames & compute per-frame hashes
    print("Extracting frames (skip every", args.frame_skip, "frames), max_frames=", args.max_frames)
    frames_info = extract_frames(inp, str(frames_dir), frame_skip=args.frame_skip, max_frames=args.max_frames)
    with open(outdir / "frame_hashes.json", "w") as f:
        json.dump(frames_info, f, indent=2)

    manifest["frames_info"] = frames_info

    # 5) save manifest
    with open(outdir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("Preprocessing finished. Outputs saved to:", str(outdir))

if __name__ == "__main__":
    main()
