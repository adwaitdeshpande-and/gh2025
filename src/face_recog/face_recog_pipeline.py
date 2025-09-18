#!/usr/bin/env python3
"""
Face recognition pipeline.

Inputs:
 - gallery_encodings.pkl (created by gallery_manager)
 - person crops folder (e.g. outputs/crops_new/person/track_5/*.jpg)

Outputs:
 - outputs/face_recog/results.json  (list of detections with matches)
 - outputs/face_recog/results.csv
 - outputs/face_recog/matches/<track_id>/*  (face thumbnails with name label)
"""
import argparse, os, json, pickle, csv
from pathlib import Path
import face_recognition
import numpy as np
import cv2
import pandas as pd

def load_gallery(pkl_path):
    with open(pkl_path, "rb") as f:
        gallery = pickle.load(f)
    # For convenience, create name->mean_embedding and keep raw arrays
    gallery_mean = {}
    for name, arr in gallery.items():
        gallery_mean[name] = np.mean(arr, axis=0)
    return gallery, gallery_mean

def match_embedding(emb, gallery_mean, threshold=0.55):
    # cosine similarity between emb and each gallery_mean
    best_name = None
    best_score = -1.0
    for name, gm in gallery_mean.items():
        score = float(np.dot(emb, gm) / (np.linalg.norm(emb) * np.linalg.norm(gm) + 1e-8))
        if score > best_score:
            best_score = score
            best_name = name
    # note: cosine similarity ranges [-1,1], higher better
    if best_score >= threshold:
        return best_name, best_score
    return None, best_score

def process_crops(crops_root, gallery_pkl, out_root, threshold=0.55):
    crops_root = Path(crops_root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    results = []
    gallery, gallery_mean = load_gallery(gallery_pkl)
    # iterate person crop directories
    person_dir = crops_root / "person"
    if not person_dir.exists():
        print("No person crops found at", person_dir)
        return []
    # track dirs
    for track_dir in sorted(person_dir.iterdir()):
        if not track_dir.is_dir(): continue
        tid = track_dir.name.replace("track_","")
        match_dir = out_root / "matches" / f"track_{tid}"
        match_dir.mkdir(parents=True, exist_ok=True)
        for imgp in sorted(track_dir.glob("*.jpg")):
            img = face_recognition.load_image_file(str(imgp))
            boxes = face_recognition.face_locations(img, model="hog")
            encs = face_recognition.face_encodings(img, boxes)
            if not encs:
                # optional: try using whole image
                continue
            # For each face encoded, match to gallery
            for i, emb in enumerate(encs):
                # L2 normalize for cosine
                emb_norm = emb / (np.linalg.norm(emb)+1e-8)
                name, score = match_embedding(emb_norm, gallery_mean, threshold=threshold)
                result = {
                    "track_id": tid,
                    "image": str(imgp),
                    "face_index": i,
                    "match_name": name,
                    "match_score": float(score)
                }
                results.append(result)
                # save thumbnail with label
                top, right, bottom, left = boxes[i]
                crop = img[top:bottom, left:right]
                crop_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                label = name if name else f"unknown_{score:.2f}"
                out_file = match_dir / f"{Path(imgp).stem}_face{i}_{label}.jpg"
                cv2.imwrite(str(out_file), crop_bgr)
    # save results
    with open(out_root / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    if results:
        df = pd.DataFrame(results)
        df.to_csv(out_root / "results.csv", index=False)
    else:
        pd.DataFrame(columns=["track_id","image","face_index","match_name","match_score"]).to_csv(out_root / "results.csv", index=False)
    print("Saved face recognition results to", out_root)
    return results

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gallery", default="data/gallery_encodings.pkl", help="Gallery pickle")
    p.add_argument("--crops", default="outputs/crops_new", help="Root crop folder (contains person/...)")
    p.add_argument("--out", default="outputs/face_recog", help="Output folder")
    p.add_argument("--threshold", type=float, default=0.55, help="Cosine similarity threshold (0.5-0.65 recommended)")
    args = p.parse_args()
    process_crops(args.crops, args.gallery, args.out, args.threshold)
