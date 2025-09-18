#!/usr/bin/env python3
"""
ANPR pipeline (EasyOCR primary, pytesseract fallback) with preprocessing.

Scans vehicle crop folders created by export_crops_and_visualize.py under:
  outputs/crops/<class>/track_<id>/...

Example run:
python src/anpr/anpr_pipeline.py --crops_dir outputs/crops --out_dir outputs/anpr --vehicle_classes car truck bus --use_tesseract

Outputs:
- outputs/anpr/results.json
- outputs/anpr/results.csv
- outputs/anpr/plates/track_<id>/ (saved plate crops)
"""
import argparse, os, re, json
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
import pandas as pd

# Try EasyOCR first; fallback to pytesseract
try:
    import easyocr
    _HAS_EASYOCR = True
except Exception:
    _HAS_EASYOCR = False

try:
    import pytesseract
    _HAS_TESSERACT = True
except Exception:
    _HAS_TESSERACT = False

# plate-like regex: letters+digits, length 3-12 (looser)
PLATE_RE = re.compile(r"[A-Z0-9]{3,12}")

def normalize_plate(s):
    # uppercase, remove spaces and hyphens, keep alphanumerics
    s2 = re.sub(r"[^A-Z0-9]", "", s.upper())
    return s2

def easyocr_read_image_numpy(img_np, reader):
    """Run EasyOCR on an OpenCV image (numpy BGR).
    Returns list of tuples (text, confidence, bbox)
    """
    # EasyOCR expects RGB
    img_rgb = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
    res = reader.readtext(img_rgb)
    out = []
    for bbox, text, conf in res:
        out.append((text, float(conf), bbox))
    return out

def pytesseract_read_image(img_input):
    """
    Run pytesseract on either a file path or a numpy array.
    Returns list [(text, conf, bbox)] (bbox is None here).
    """
    if isinstance(img_input, (str, Path)):
        img = Image.open(str(img_input))
    else:
        # assume numpy array (BGR) -> convert to PIL RGB
        arr = img_input
        if arr is None:
            return []
        if arr.dtype != np.uint8:
            arr = (arr * 255).astype(np.uint8)
        img_rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img_rgb)
    try:
        txt = pytesseract.image_to_string(img)
        # pytesseract doesn't give per-box confidences easily without configs; set placeholder conf 0.5
        return [(txt.strip(), 0.5, None)]
    except Exception as e:
        return []

def detect_plate_region(img):
    """Simple heuristic plate region detection"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    grad = cv2.Sobel(blur, cv2.CV_8U, 1, 0, ksize=3)
    _, th = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17,3))
    mor = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    h,w = img.shape[:2]
    for cnt in contours:
        x,y,ww,hh = cv2.boundingRect(cnt)
        if ww < 0.15*w or hh < 0.03*h:
            continue
        ar = ww/float(hh) if hh>0 else 0
        if ar < 2 or ar > 12:
            continue
        candidates.append((x,y,x+ww,y+hh))
    # fallback: whole image
    if not candidates:
        candidates.append((0,0,w,h))
    return candidates

def preprocess_for_ocr(bgr_img, upscale=3):
    """Enhance crop for OCR: upscale, CLAHE, bilateral, unsharp mask."""
    h,w = bgr_img.shape[:2]
    new_w, new_h = int(w*upscale), int(h*upscale)
    img = cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(gray)
    den = cv2.bilateralFilter(cl, d=9, sigmaColor=75, sigmaSpace=75)
    blur = cv2.GaussianBlur(den, (3,3), 0)
    sharp = cv2.addWeighted(den, 1.5, blur, -0.5, 0)
    final = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
    return final

def run_on_crop_image(img_path_or_np, reader=None, use_tesseract=False, save_plate_crop=None, do_preprocess=True):
    """
    img_path_or_np: either Path/str to image file OR numpy BGR image array
    reader: easyocr.Reader instance or None
    use_tesseract: bool, allow pytesseract fallback
    save_plate_crop: path to save candidate plate crop (first candidate) - optional
    do_preprocess: whether to preprocess for OCR
    """
    # Load image if a path is provided
    if isinstance(img_path_or_np, (str, Path)):
        img = cv2.imread(str(img_path_or_np))
    else:
        img = img_path_or_np

    if img is None:
        return []

    results = []
    candidates = detect_plate_region(img)
    for i, (x1,y1,x2,y2) in enumerate(candidates):
        crop = img[y1:y2, x1:x2]
        if do_preprocess:
            crop_proc = preprocess_for_ocr(crop, upscale=3)
        else:
            crop_proc = crop
        # optionally save candidate crop for inspection
        if save_plate_crop:
            Path(save_plate_crop).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_plate_crop), crop_proc)
        # OCR
        texts = []
        if reader is not None:
            try:
                texts = easyocr_read_image_numpy(crop_proc, reader)
            except Exception:
                texts = []
        if (not texts) and use_tesseract and _HAS_TESSERACT:
            try:
                texts = pytesseract_read_image(crop_proc)
            except Exception:
                texts = []
        for txt, conf, bbox in texts:
            if not txt:
                continue
            norm = normalize_plate(txt)
            if PLATE_RE.search(norm):
                results.append({"raw_text": txt, "norm": norm, "conf": float(conf), "bbox": [int(x1),int(y1),int(x2),int(y2)]})
    # Deduplicate by norm (keep highest conf)
    uniq = {}
    for r in results:
        n = r["norm"]
        if n not in uniq or r["conf"] > uniq[n]["conf"]:
            uniq[n] = r
    return list(uniq.values())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crops_dir", default="outputs/crops", help="Root folder of crops")
    parser.add_argument("--out_dir", default="outputs/anpr", help="Output folder")
    parser.add_argument("--vehicle_classes", nargs="+", default=["car","truck","bus","motorcycle"], help="Which crop folders to scan")
    parser.add_argument("--use_tesseract", action="store_true", help="Allow pytesseract fallback if EasyOCR not available")
    parser.add_argument("--no_preprocess", action="store_true", help="Disable preprocessing for OCR (use raw crops)")
    args = parser.parse_args()

    crops_root = Path(args.crops_dir)
    out_root = Path(args.out_dir)
    (out_root / "plates").mkdir(parents=True, exist_ok=True)

    # init easyocr reader
    reader = None
    if _HAS_EASYOCR:
        reader = easyocr.Reader(['en'], gpu=False)  # don't use GPU by default

    results = []
    for cls in args.vehicle_classes:
        cls_dir = crops_root / cls
        if not cls_dir.exists():
            continue
        track_dirs = [p for p in cls_dir.iterdir() if p.is_dir()]
        for track_dir in track_dirs:
            tid = track_dir.name.replace("track_","")
            img_files = sorted([p for p in track_dir.glob("*.jpg")])
            for imgp in img_files:
                save_plate_path = out_root / "plates" / f"track_{tid}" / imgp.name
                detections = run_on_crop_image(imgp, reader=reader, use_tesseract=args.use_tesseract and _HAS_TESSERACT, save_plate_crop=save_plate_path, do_preprocess=(not args.no_preprocess))
                if detections:
                    for d in detections:
                        results.append({
                            "track_id": tid,
                            "class": cls,
                            "crop_file": str(imgp),
                            "plate_text_raw": d["raw_text"],
                            "plate_norm": d["norm"],
                            "conf": float(d["conf"]),
                            "bbox": d["bbox"],
                            "plate_crop": str(save_plate_path)
                        })
    # Save results
    out_json = out_root / "results.json"
    out_csv = out_root / "results.csv"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    if results:
        df = pd.DataFrame(results)
        df.to_csv(out_csv, index=False)
    else:
        # write empty csv
        pd.DataFrame(columns=["track_id","class","crop_file","plate_text_raw","plate_norm","conf","bbox","plate_crop"]).to_csv(out_csv, index=False)
    print("ANPR done. Results:", len(results), "Saved to", out_json, out_csv)

if __name__ == "__main__":
    main()
