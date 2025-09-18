# AI-Based CCTV & Digital Media Forensic Analysis Tool

This repository is a hackathon-ready implementation for the Goa Police Hackathon 2025 — Problem VII.
It provides a batch-mode pipeline to analyze CCTV footage and digital media to detect/track people & vehicles,
perform face recognition, ANPR (license plate recognition), tamper detection, metadata extraction, and
produce a courtroom-ready evidence package (hash manifests, PDF report, annotated video).

> This initial commit includes repository skeleton, requirements, Dockerfile (CPU), BufTool wrapper, and Streamlit app skeleton.

## Getting started (quick)
- Python 3.10+ recommended.
- Create venv and install requirements: `pip install -r requirements.txt`
- Run Streamlit demo (CPU): `streamlit run streamlit_app/app.py`

## Backend pipeline + API

### New dependencies

`requirements.txt` now includes the following core libraries for the backend service:

- `fastapi` / `uvicorn` for the REST API
- `insightface` + `onnxruntime` for ArcFace embeddings
- `pydantic` for request/response models

Install everything via `pip install -r requirements.txt` (CPU friendly).

### Run the analytics pipeline

```bash
python src/run_pipeline.py --config config.yaml --source data/sample_videos/clip.mp4
```

Outputs (events JSONL + SQLite DB, crops, enrollments) are written under `data/outputs/`,
`data/crops/`, and `data/enrollments/`. Update `config.yaml` to point to your streams and
regions of interest.

### Start the FastAPI service

```bash
uvicorn api.server:app --reload --port 8000
```

The server shares the same configuration and enrollments as the pipeline.

### Example API calls

Enroll a new identity from an image:

```bash
curl -X POST \
  -F "name=alice" \
  -F "image=@/path/to/alice.jpg" \
  http://localhost:8000/enroll/face
```

Search for matches using a stored crop (relative to `data/crops/` by default):

```bash
curl "http://localhost:8000/search/face?track_crop_path=track_5.jpg"
```

Query persisted events:

```bash
curl "http://localhost:8000/events?type=intrusion"
```

## Contents
- `src/` : core modules and pipeline
- `notebooks/` : starter notebooks for preprocess, detection, ANPR, tamper detection
- `docker/` : Dockerfiles for CPU/GPU deployment
- `streamlit_app/` : Streamlit demo application skeleton
- `data/sample_videos` : placeholder for sample clips

## License
MIT (change as needed)

