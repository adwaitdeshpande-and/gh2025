import os
from src.detection.detector import Detector
from src.tracking.tracker import Tracker

def run_pipeline(video_path, out_dir="outputs", modules=None):
    modules = modules or ["detection","tracking"]
    os.makedirs(out_dir, exist_ok=True)

    det = Detector()
    tracker = Tracker()

    print(f"Running pipeline on {video_path}")
    detections = det.run(video_path, conf=0.4, save_dir=out_dir)

    # Tracker loop (placeholder)
    tracked = []
    for frame_idx, frame_dets in enumerate(detections):
        tr = tracker.update(None, frame_dets)
        tracked.append(tr)

    print("Pipeline complete. Frames processed:", len(tracked))
    return tracked

if __name__ == "__main__":
    run_pipeline("sample.mp4")
