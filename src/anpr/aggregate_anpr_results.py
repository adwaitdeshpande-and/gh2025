#!/usr/bin/env python3
import json, collections, argparse
from pathlib import Path
import csv

def aggregate(in_json, out_json, out_csv):
    with open(in_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # data: list of detections with keys: track_id, plate_norm, conf
    by_track = {}
    for r in data:
        tid = str(r.get("track_id"))
        norm = r.get("plate_norm","").strip()
        conf = float(r.get("conf") or 0.0)
        if not norm:
            continue
        by_track.setdefault(tid, []).append((norm, conf, r))
    results = []
    for tid, items in by_track.items():
        stats = {}
        for norm, conf, raw in items:
            stats.setdefault(norm, []).append(conf)
        scored = []
        for norm, confs in stats.items():
            score = len(confs) * (sum(confs)/len(confs) if len(confs)>0 else 0.0)
            scored.append((score, norm, confs))
        scored.sort(reverse=True)
        best = scored[0]
        best_norm = best[1]
        avg_conf = sum(best[2]) / len(best[2])
        results.append({"track_id": tid, "plate": best_norm, "score": float(best[0]), "avg_conf": float(avg_conf), "samples": len(best[2])})
    # save
    with open(out_json, "w", encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    # CSV
    with open(out_csv, "w", newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["track_id","plate","score","avg_conf","samples"])
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print("Aggregated", len(results), "tracks ->", out_json, out_csv)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_json", default="outputs/anpr_new/results.json")
    p.add_argument("--out", dest="out_json", default="outputs/anpr_new/aggregated.json")
    p.add_argument("--csv", dest="out_csv", default="outputs/anpr_new/aggregated.csv")
    args = p.parse_args()
    aggregate(args.in_json, args.out_json, args.out_csv)
