"""
Run full detection + simple tracking pipeline on a video.
Produces: detections.json, tracks.json, annotated_video.mp4
"""
import os, subprocess, json, shutil, tempfile
from pathlib import Path

def run_pipeline(video_path, model="yolov8n.pt", conf=0.4, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    det_json = os.path.join(out_dir, "detections.json")
    annotated = os.path.join(out_dir, "annotated.mp4")
    # Call yolo_infer.py
    cmd = ["python", os.path.join("src","detection","yolo_infer.py"),
           "--source", video_path, "--model", model, "--conf", str(conf),
           "--out", det_json, "--save-annotated", annotated]
    print("Running detection:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    # Run tracker on detections
    tracks_json = os.path.join(out_dir, "tracks.json")
    cmd2 = ["python", os.path.join("src","tracking","simple_tracker.py"),
            "--detections", det_json, "--out", tracks_json]
    print("Running tracker:", " ".join(cmd2))
    subprocess.run(cmd2, check=True)
    print("Pipeline finished. Outputs in", out_dir)
    return det_json, tracks_json, annotated

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()
    run_pipeline(args.video, args.model, args.conf, args.outdir)
