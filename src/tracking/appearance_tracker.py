#!/usr/bin/env python3
"""
Appearance + IOU tracker.

Usage:
    python src/tracking/appearance_tracker.py --detections outputs/detect/detections.json --frames outputs/preproc/frames --out outputs/track_appearance.json

Notes:
 - Requires torch and torchvision (ResNet18), numpy, opencv (cv2).
 - Works on detection JSON produced by yolo_infer.py (expects 'frame_file' per detection).
"""
import argparse, json, os, time
from collections import defaultdict
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    areaA = max(0, boxA[2]-boxA[0]) * max(0, boxA[3]-boxA[1])
    areaB = max(0, boxB[2]-boxB[0]) * max(0, boxB[3]-boxB[1])
    denom = float(areaA + areaB - interArea)
    if denom <= 0:
        return 0.0
    return interArea / denom

class AppearanceTracker:
    def __init__(self, iou_thresh=0.3, sim_thresh=0.55, max_lost=5, device='cpu'):
        self.iou_thresh = iou_thresh
        self.sim_thresh = sim_thresh
        self.max_lost = max_lost
        self.device = device

        self.next_id = 1
        self.tracks = {}  # id -> {bbox, last_frame, lost, class, embedding}
        self.history = defaultdict(list)

        # prepare embedding model (ResNet18, remove final classifier)
        self.model = models.resnet18(pretrained=True)
        # remove fc and use avgpool features -> 512-d
        self.model.fc = nn.Identity()
        self.model.to(self.device).eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((128,128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

    def embed_crop(self, img_crop):
        """
        img_crop: BGR numpy array (cv2)
        returns: numpy L2-normalized embedding vector (512,)
        """
        try:
            img = self.transform(img_crop)  # C,H,W
        except Exception as e:
            # fallback: convert manually
            img = cv2.resize(img_crop, (128,128))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = torch.from_numpy(img).permute(2,0,1).float() / 255.0
            img = transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])(img)
        tensor = img.unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model(tensor)  # (1,512)
            feat = feat.cpu().numpy().reshape(-1)
        # L2 normalize
        norm = np.linalg.norm(feat) + 1e-6
        return feat / norm

    def match(self, dets, frame_idx):
        """
        dets: list of dicts with keys: bbox (x1,y1,x2,y2), class, confidence, frame_file
        returns: mapping det_idx -> track_id
        """
        # produce candidate embeddings for each detection (assumes dets include 'embed')
        N = len(dets)
        M = len(self.tracks)
        if M == 0:
            # start all as new tracks
            assigned = {}
            for i in range(N):
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"bbox": dets[i]["bbox"], "last_frame": frame_idx, "lost": 0, "class": dets[i].get("class"), "embedding": dets[i].get("embed")}
                self.history[tid].append({"frame": frame_idx, "bbox": dets[i]["bbox"], "confidence": dets[i].get("confidence"), "class": dets[i].get("class"), "frame_file": dets[i].get("frame_file")})
                assigned[i] = tid
            return assigned

        # build arrays
        track_ids = list(self.tracks.keys())
        T = len(track_ids)
        emb_dim = len(dets[0].get("embed")) if N>0 and self.tracks[track_ids[0]].get("embedding") is not None else 0

        # compute appearance similarity matrix (N x T)
        sim = np.zeros((N, T), dtype=np.float32)
        for i in range(N):
            ei = dets[i].get("embed")
            if ei is None:
                continue
            for j, tid in enumerate(track_ids):
                ej = self.tracks[tid].get("embedding")
                if ej is None:
                    sim[i, j] = 0.0
                else:
                    sim[i, j] = float(np.dot(ei, ej))  # both L2-normalized -> cosine similarity

        # compute IoU matrix (N x T)
        iou_mat = np.zeros((N, T), dtype=np.float32)
        for i in range(N):
            for j, tid in enumerate(track_ids):
                iou_mat[i, j] = iou(dets[i]["bbox"], self.tracks[tid]["bbox"])

        # assignment: prefer high appearance similarity; fallback to IoU
        assigned = {}
        used_tracks = set()
        used_dets = set()

        # first pass: assign by appearance if sim >= sim_thresh
        for i in range(N):
            best_j = int(np.argmax(sim[i]))
            best_sim = sim[i, best_j] if sim.size else 0.0
            if best_sim >= self.sim_thresh:
                tid = track_ids[best_j]
                # assign only if track not used and det not used
                if tid not in used_tracks and i not in used_dets:
                    assigned[i] = tid
                    used_tracks.add(tid)
                    used_dets.add(i)

        # second pass: assign remaining by IoU threshold
        for i in range(N):
            if i in used_dets: continue
            best_j = int(np.argmax(iou_mat[i]))
            best_iou = float(iou_mat[i, best_j]) if iou_mat.size else 0.0
            if best_iou >= self.iou_thresh:
                tid = track_ids[best_j]
                if tid not in used_tracks:
                    assigned[i] = tid
                    used_tracks.add(tid)
                    used_dets.add(i)

        # remaining unmatched detections -> new tracks
        for i in range(N):
            if i not in assigned:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"bbox": dets[i]["bbox"], "last_frame": frame_idx, "lost": 0, "class": dets[i].get("class"), "embedding": dets[i].get("embed")}
                self.history[tid].append({"frame": frame_idx, "bbox": dets[i]["bbox"], "confidence": dets[i].get("confidence"), "class": dets[i].get("class"), "frame_file": dets[i].get("frame_file")})
                assigned[i] = tid

        # update assigned tracks with new bbox/embedding
        for det_idx, tid in assigned.items():
            d = dets[det_idx]
            self.tracks[tid]["bbox"] = d["bbox"]
            self.tracks[tid]["last_frame"] = frame_idx
            self.tracks[tid]["lost"] = 0
            if d.get("embed") is not None:
                self.tracks[tid]["embedding"] = d["embed"]
            self.history[tid].append({"frame": frame_idx, "bbox": d["bbox"], "confidence": d.get("confidence"), "class": d.get("class"), "frame_file": d.get("frame_file")})

        # age non-updated tracks
        for tid in list(self.tracks.keys()):
            if self.tracks[tid]["last_frame"] != frame_idx:
                self.tracks[tid]["lost"] += 1
                if self.tracks[tid]["lost"] > self.max_lost:
                    del self.tracks[tid]

        return assigned

def run(detections_json, frames_dir, out_json, device='cpu', iou_thresh=0.3, sim_thresh=0.55, max_lost=5):
    with open(detections_json, "r") as f:
        det_all = json.load(f)
    frames = det_all.get("frames", [])
    # index detections by frame_file for quick lookup
    dets_by_frame = {}
    for fr in frames:
        ff = fr.get("frame_file", None) or fr.get("frame_file")
        if ff is None:
            # fallback: if frames are keyed by frame_file inside, else use frame_index (not ideal for appearance)
            ff = fr.get("frame_file") if "frame_file" in fr else None
        dets_by_frame[ff] = fr.get("detections", [])

    tracker = AppearanceTracker(iou_thresh=iou_thresh, sim_thresh=sim_thresh, max_lost=max_lost, device=device)

    # iterate through frames in sorted order by filename
    frame_files = sorted([p for p in os.listdir(frames_dir) if p.lower().endswith(".jpg")])
    total = len(frame_files)
    start = time.time()
    for idx, fname in enumerate(frame_files):
        full = os.path.join(frames_dir, fname)
        img = cv2.imread(full)
        dets = dets_by_frame.get(fname, [])
        dets_copy = []
        # compute embedding for each det (crop)
        for d in dets:
            bbox = [int(max(0, round(x))) for x in d["bbox"]]
            x1,y1,x2,y2 = bbox
            h,w = img.shape[:2]
            # clip
            x1 = max(0, min(x1, w-1))
            x2 = max(0, min(x2, w-1))
            y1 = max(0, min(y1, h-1))
            y2 = max(0, min(y2, h-1))
            if x2 <= x1 or y2 <= y1:
                crop = cv2.resize(img, (128,128))
            else:
                crop = img[y1:y2, x1:x2]
            # compute embedding
            try:
                emb = tracker.embed_crop(crop)
            except Exception as e:
                emb = None
            dets_copy.append({
                "bbox": [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                "confidence": d.get("confidence"),
                "class": d.get("class"),
                "frame_file": fname,
                "embed": emb.tolist() if emb is not None else None
            })
        # match & update
        tracker.match(dets_copy, idx)

    duration = time.time() - start
    # prepare output
    out = {"tracks": {}}
    for tid, events in tracker.history.items():
        out[str(tid)] = events
    # Save under top-level "tracks" key to be consistent
    out_tracks = {"tracks": out}
    with open(out_json, "w") as f:
        json.dump(out_tracks, f, indent=2)
    print(f"Appearance tracker finished. Frames={total}, time={duration:.2f}s, tracks={len(tracker.history)}")
    return out_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detections", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--out", default="outputs/track_appearance.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iou-thresh", type=float, default=0.3)
    parser.add_argument("--sim-thresh", type=float, default=0.55)
    parser.add_argument("--max-lost", type=int, default=5)
    args = parser.parse_args()
    run(args.detections, args.frames, args.out, device=args.device, iou_thresh=args.iou_thresh, sim_thresh=args.sim_thresh, max_lost=args.max_lost)
