"""
Simple IOU tracker (updated to handle detections.json with either 'frame_index' or 'frame_file').

Usage:
    python src/tracking/simple_tracker.py --detections outputs/detect/detections.json --out outputs/track_simple.json
"""
import json, os
from collections import defaultdict

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    boxAArea = max(0, boxA[2]-boxA[0]) * max(0, boxA[3]-boxA[1])
    boxBArea = max(0, boxB[2]-boxB[0]) * max(0, boxB[3]-boxB[1])
    if boxAArea + boxBArea - interArea == 0:
        return 0.0
    return interArea / float(boxAArea + boxBArea - interArea)

class SimpleTracker:
    def __init__(self, iou_threshold=0.3, max_lost=5):
        self.iou_threshold = iou_threshold
        self.max_lost = max_lost
        self.next_id = 1
        self.tracks = {}  # id -> {bbox, last_frame, lost, class}
        self.history = defaultdict(list)

    def update(self, detections, frame_idx):
        assigned = {}
        # match existing tracks to detections via IOU
        for tid, t in list(self.tracks.items()):
            best_iou = 0
            best_det_idx = -1
            for di, det in enumerate(detections):
                if di in assigned.values():
                    continue
                # match by class if class present
                if "class" in det and "class" in t and det["class"] != t["class"]:
                    continue
                score = iou(t["bbox"], det["bbox"])
                if score > best_iou:
                    best_iou = score
                    best_det_idx = di
            if best_iou >= self.iou_threshold and best_det_idx != -1:
                det = detections[best_det_idx]
                self.tracks[tid]["bbox"] = det["bbox"]
                self.tracks[tid]["last_frame"] = frame_idx
                self.tracks[tid]["lost"] = 0
                assigned[tid] = best_det_idx
                self.history[tid].append({"frame": frame_idx, "bbox": det["bbox"], "confidence": det.get("confidence", None), "class": det.get("class", None), "frame_file": det.get("frame_file", None)})
            else:
                # increase lost count
                self.tracks[tid]["lost"] += 1

        # create new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di in assigned.values():
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {"bbox": det["bbox"], "last_frame": frame_idx, "lost": 0, "class": det.get("class", None)}
            self.history[tid].append({"frame": frame_idx, "bbox": det["bbox"], "confidence": det.get("confidence", None), "class": det.get("class", None), "frame_file": det.get("frame_file", None)})

        # remove tracks lost for too long
        to_delete = [tid for tid,t in self.tracks.items() if t["lost"] > self.max_lost]
        for tid in to_delete:
            del self.tracks[tid]

    def get_history(self):
        return self.history

def run_tracker(detections_json, out_tracks_json="tracks.json"):
    with open(detections_json, "r") as f:
        dets = json.load(f)

    frames = dets.get("frames", [])
    # Normalize frames to contain a frame_index and a list of detections with bbox/class/conf/frame_file
    norm_frames = []
    for i, fr in enumerate(frames):
        # If frame has 'frame_index', use it. Else, use index order.
        if "frame_index" in fr:
            idx = fr["frame_index"]
        else:
            idx = i
        # Detections could be in 'detections' key, ensure a list
        dets_list = fr.get("detections", [])
        # Normalize each detection: ensure bbox is list of 4 floats and include frame_file if present
        norm_dets = []
        for d in dets_list:
            bbox = d.get("bbox")
            if bbox is None:
                continue
            norm_dets.append({
                "bbox": [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                "confidence": d.get("confidence", None),
                "class": d.get("class", d.get("class_id", None)),
                "frame_file": d.get("frame_file", None),
            })
        norm_frames.append({"frame_index": idx, "detections": norm_dets})

    tracker = SimpleTracker()
    for fr in norm_frames:
        frame_idx = fr["frame_index"]
        detections = fr["detections"]
        tracker.update(detections, frame_idx)

    history = tracker.get_history()
    out = {"tracks": {}}
    for tid, events in history.items():
        out["tracks"][str(tid)] = events

    # Save to out path
    with open(out_tracks_json, "w") as f:
        json.dump(out, f, indent=2)
    # Print a short summary
    num_tracks = len(out["tracks"])
    total_events = sum(len(v) for v in out["tracks"].values())
    print(f"Saved tracks to {out_tracks_json}. Tracks: {num_tracks}, total track events: {total_events}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--detections", required=True)
    parser.add_argument("--out", default="tracks.json")
    args = parser.parse_args()
    run_tracker(args.detections, args.out)
