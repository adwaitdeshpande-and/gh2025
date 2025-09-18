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

## Contents
- `src/` : core modules and pipeline
- `notebooks/` : starter notebooks for preprocess, detection, ANPR, tamper detection
- `docker/` : Dockerfiles for CPU/GPU deployment
- `streamlit_app/` : Streamlit demo application skeleton
- `data/sample_videos` : placeholder for sample clips

## License
MIT (change as needed)

