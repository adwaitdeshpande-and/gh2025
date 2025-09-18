#!/usr/bin/env python3
"""
YOLOv8 Detection Module (with COCO class names)
-----------------------------------------------
Run object detection on extracted frames (from preprocess.py) or directly on a video.

Usage:
    # Run on frames (recommended after preprocessing)
    python src/detection/yolo_infer.py --frames outputs/preproc/frames --model yolov8n.pt --outdir outputs/detect

    # Run directly on video (slower, extracts frames internally)
    python src/detection/yolo_infer.py --video data/sample_videos/sample1.mp4 --model yolov8n.pt --outdir outputs/detect --save-video
"""
import argparse, os, json, cv2
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

# COCO class names (80 classes)
COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
    "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
    "dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
    "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]

def class_name_from_id(cid):
    if isinstance(cid, int) and 0 <= cid < len(COCO_CLASSES):
        return COCO_CLASSES[cid]
    return str(cid)

def run_on_frames(model, frames_dir, outdir, conf=0.4):
    outdir = Path(outdir)
    (outdir / "annotated").mkdir(parents=True, exist_ok=True)

    results_all = {"frames": []}
    frame_files = sorted(Path(frames_dir).glob("*.jpg"))

    for i, fpath in enumerate(tqdm(frame_files, desc="Detecting")):
        img = cv2.imread(str(fpath))
        preds = model(img, conf=conf, verbose=False)
        frame_dets = []
        for r in preds:
            for box in r.boxes:
                xyxy = box.xyxy.tolist()[0]
                conf_val = float(box.conf.tolist()[0])
                cls_id = int(box.cls.tolist()[0])
                cls_name = class_name_from_id(cls_id)
                frame_dets.append({
                    "frame_file": fpath.name,
                    "bbox": [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])],
                    "confidence": conf_val,
                    "class_id": cls_id,
                    "class": cls_name
                })
                # Draw bbox
                x1,y1,x2,y2 = map(int, xyxy)
                cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(img, f"{cls_name}:{conf_val:.2f}", (x1, max(y1-5,0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,0,0), 1)
        results_all["frames"].append({
            "frame_file": fpath.name,
            "detections": frame_dets
        })
        cv2.imwrite(str(outdir / "annotated" / fpath.name), img)

    with open(outdir / "detections.json", "w") as f:
        json.dump(results_all, f, indent=2)
    print("Saved detections to", outdir / "detections.json")

def run_on_video(model, video_path, outdir, conf=0.4, save_video=False):
    outdir = Path(outdir)
    (outdir / "annotated").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(outdir / "annotated_video.mp4"), fourcc, fps, (w,h))

    results_all = {"frames": []}
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        preds = model(frame, conf=conf, verbose=False)
        frame_dets = []
        for r in preds:
            for box in r.boxes:
                xyxy = box.xyxy.tolist()[0]
                conf_val = float(box.conf.tolist()[0])
                cls_id = int(box.cls.tolist()[0])
                cls_name = class_name_from_id(cls_id)
                frame_dets.append({
                    "frame_index": frame_idx,
                    "bbox": [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])],
                    "confidence": conf_val,
                    "class_id": cls_id,
                    "class": cls_name
                })
                # Draw bbox
                x1,y1,x2,y2 = map(int, xyxy)
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, f"{cls_name}:{conf_val:.2f}", (x1, max(y1-5,0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,0,0), 1)
        results_all["frames"].append({
            "frame_index": frame_idx,
            "detections": frame_dets
        })
        if writer:
            writer.write(frame)
        frame_idx += 1

    cap.release()
    if writer:
        writer.release()
    with open(outdir / "detections.json", "w") as f:
        json.dump(results_all, f, indent=2)
    print("Saved detections to", outdir / "detections.json")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", help="Path to frames directory (from preprocess.py)")
    parser.add_argument("--video", help="Path to video file")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model (auto-download if missing)")
    parser.add_argument("--outdir", default="outputs/detect")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--save-video", action="store_true", help="Save annotated video when running on --video")
    args = parser.parse_args()

    model = YOLO(args.model)

    if args.frames:
        run_on_frames(model, args.frames, args.outdir, args.conf)
    elif args.video:
        run_on_video(model, args.video, args.outdir, args.conf, args.save_video)
    else:
        print("Please provide --frames or --video")

if __name__ == "__main__":
    main()
