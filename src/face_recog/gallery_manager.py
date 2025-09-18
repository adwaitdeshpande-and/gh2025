#!/usr/bin/env python3
"""
Gallery manager: build face encodings from a folder of known people.

Folder structure:
data/known_faces/
  Alice/
    img1.jpg
    img2.jpg
  Bob/
    img1.jpg

Output:
  gallery_encodings.pkl  (pickle file with {name: [encoding, ...]})
"""
import os, pickle, argparse
from pathlib import Path
import face_recognition
import numpy as np

def build_gallery(known_faces_dir, out_path, max_images_per_person=20):
    known_faces_dir = Path(known_faces_dir)
    gallery = {}
    for person_dir in sorted(known_faces_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        name = person_dir.name
        encs = []
        imgs = list(person_dir.glob("*"))
        for i, imgp in enumerate(imgs):
            if i >= max_images_per_person:
                break
            try:
                img = face_recognition.load_image_file(str(imgp))
                boxes = face_recognition.face_locations(img, model="hog")
                if len(boxes) == 0:
                    print(f"[gallery] no face found in {imgp}, skipping")
                    continue
                # take first face
                enc = face_recognition.face_encodings(img, known_face_locations=[boxes[0]])
                if enc:
                    encs.append(enc[0])
            except Exception as e:
                print(f"[gallery] error {imgp}: {e}")
        if encs:
            gallery[name] = np.stack(encs)
            print(f"[gallery] added {len(encs)} encodings for {name}")
        else:
            print(f"[gallery] WARNING: no encodings for {name}")
    # save
    with open(out_path, "wb") as f:
        pickle.dump(gallery, f)
    print("Saved gallery to", out_path)
    return gallery

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--known", default="data/known_faces", help="Folder with known faces (subfolders per person)")
    p.add_argument("--out", default="data/gallery_encodings.pkl", help="Output pickle file")
    args = p.parse_args()
    build_gallery(args.known, args.out)
