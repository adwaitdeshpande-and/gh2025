#!/usr/bin/env python3
"""
Export crops per track and render annotated video with track IDs.

Usage (from repo root):
python src/tracking/export_crops_and_visualize.py \
  --tracks outputs/track_appearance.json \
  --frames outputs/preproc/frames \
  --annotated_out outputs/annotated_tracks \
  --crops_out outputs/crops \
  --video_out outputs/annotated_tracks.mp4 \
  --fps 5

Outputs:
 - annotated frames -> annotated_out/ (png)
 - annotated video -> video_out (mp4)
 - crops -> crops_out/<class>/track_<id>/frame_000123.jpg
 - summary JSON -> annotated_out/summary.json
"""
import argparse, json, os, math
from pathlib import Path
import cv2

def mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def draw_box_label(img, bbox, label, color=(0,255,0), thickness=2):
    x1,y1,x2,y2 = map(int, bbox)
    cv2.rectangle(img, (x1,y1), (x2,y2), color, thickness)
    # label background
    (w,h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x1, max(y1-20,0)), (x1 + w + 6, y1), color, -1)
    cv2.putText(img, label, (x1+3, max(y1-5,0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

def safe_crop_and_save(img, bbox, save_path):
    x1,y1,x2,y2 = [int(max(0,round(v))) for v in bbox]
    h,w = img.shape[:2]
    x1 = max(0,min(x1,w-1))
    x2 = max(0,min(x2,w-1))
    y1 = max(0,min(y1,h-1))
    y2 = max(0,min(y2,h-1))
    if x2 <= x1 or y2 <= y1:
        crop = cv2.resize(img, (128,128))
    else:
        crop = img[y1:y2, x1:x2]
    cv2.imwrite(str(save_path), crop)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", required=True, help="Track JSON produced by appearance tracker")
    parser.add_argument("--frames", required=True, help="Folder with extracted frames (jpg)")
    parser.add_argument("--annotated_out", default="outputs/annotated_tracks", help="Folder for annotated frames and summary")
    parser.add_argument("--crops_out", default="outputs/crops", help="Folder for saved crops")
    parser.add_argument("--video_out", default="outputs/annotated_tracks.mp4", help="Output annotated video path")
    parser.add_argument("--fps", type=float, default=5.0, help="FPS for output video")
    args = parser.parse_args()

    # load tracks
    with open(args.tracks, "r") as f:
        data = json.load(f)
    # data expected to be {"tracks": {"<id>": [events...]}} or similar
    tracks = data.get("tracks", data)

    frames_dir = Path(args.frames)
    annotated_dir = Path(args.annotated_out)
    crops_dir = Path(args.crops_out)
    mkdir(annotated_dir)
    mkdir(crops_dir)

    # Build mapping frame_file -> list of (track_id, event)
    frame_map = {}
    for tid, events in tracks.items():
        for ev in events:
            ff = ev.get("frame_file")
            if ff is None:
                # try synthesizing from frame index if present
                if "frame" in ev:
                    ff = f"frame_{int(ev['frame']):06d}.jpg"
                else:
                    continue
            frame_map.setdefault(ff, []).append((tid, ev))

    frame_files = sorted([p.name for p in frames_dir.glob("*.jpg")])
    if len(frame_files) == 0:
        print("No frames found in", frames_dir)
        return

    # Prepare video writer
    sample_img = cv2.imread(str(frames_dir / frame_files[0]))
    H, W = sample_img.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(args.video_out), fourcc, args.fps, (W,H))

    colors = {}
    def get_color_for_id(tid):
        if tid in colors:
            return colors[tid]
        # deterministic color from id
        n = int(tid) if str(tid).isdigit() else abs(hash(tid))%256
        c = (int((n*37)%256), int((n*97)%256), int((n*157)%256))
        colors[tid] = c
        return c

    summary = {"tracks": {}, "frames_processed": len(frame_files)}
    for idx, fname in enumerate(frame_files):
        img_path = frames_dir / fname
        img = cv2.imread(str(img_path))
        if img is None:
            print("Warning: could not read", img_path)
            continue
        # copy for annotation
        ann = img.copy()
        events = frame_map.get(fname, [])
        for tid, ev in events:
            bbox = ev.get("bbox")
            cls = ev.get("class", str(ev.get("class_id", "")))
            conf = ev.get("confidence", None)
            label = f"ID:{tid} {cls}" + (f" {conf:.2f}" if conf is not None else "")
            color = get_color_for_id(tid)
            if bbox:
                draw_box_label(ann, bbox, label, color=color)
                # Save crop
                crop_dir = crops_dir / f"{cls}" / f"track_{tid}"
                mkdir(crop_dir)
                crop_fname = f"{Path(fname).stem}_track{tid}.jpg"
                crop_path = crop_dir / crop_fname
                try:
                    safe_crop_and_save(img, bbox, crop_path)
                except Exception as e:
                    print("Crop save failed:", e)
            # update summary
            summary["tracks"].setdefault(str(tid), {"class": cls, "samples": 0})
            summary["tracks"][str(tid)]["samples"] += 1

        # write annotated frame
        out_frame = annotated_dir / fname
        cv2.imwrite(str(out_frame), ann)
        writer.write(ann)

    writer.release()
    # write summary
    with open(annotated_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Annotated frames saved to:", annotated_dir)
    print("Annotated video saved to:", args.video_out)
    print("Crops saved under:", crops_dir)

if __name__ == "__main__":
    main()
