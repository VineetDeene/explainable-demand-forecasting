# Deploying the dashboard (read-only results viewer)

The deployed app only DISPLAYS saved results in `results/`. It does not train or run models, so it needs only the
small `app/requirements.txt` (no torch). Check that on your machine first:

    python scripts/check_deploy_imports.py        # must print "OK"

## What to publish (and what not)
* Publish: `src/ app/ configs/ results/synthetic/ requirements.txt` etc.
* Do NOT publish `data/raw/` (Kaggle M5 files - competition rules restrict redistribution), `.venv`, `artifacts/`.
* `results/m5/` contains forecasts derived from M5 data. Safest for a public demo: publish only `results/synthetic/`
  (clearly labelled SYNTHETIC in the app). Add `results/m5/` to `.gitignore` before pushing.
* Page 2 (Demand Forecasting) rebuilds the history chart from the raw files; with synthetic results this works
  anywhere, with M5 results it needs the raw CSVs, so a public M5 deployment is not supported.

## Option A - Streamlit Community Cloud (free, easiest)
1. Push the project to a public GitHub repository.
2. share.streamlit.io -> New app -> pick the repo, branch `main`, main file path `app/streamlit_app.py`.
3. It installs `app/requirements.txt` (the file next to the main file takes precedence over the root one - confirm in
   the build log that torch is NOT being installed; if it is, delete the root `requirements.txt` from the deployed branch).

## Option B - Docker (any server) / Hugging Face Spaces
    docker build -t demand-dashboard .
    docker run -p 8501:8501 demand-dashboard      # http://localhost:8501
Hugging Face Spaces: create a Space with the Docker SDK, upload the repo, set `app_port: 7860` in the Space README
header and the variable `PORT=7860`.

## Option C - run locally for a demo
    streamlit run app/streamlit_app.py

## Status
These deployment files were written WITHOUT being built or run (no Docker, no Streamlit in the author's sandbox).
`scripts/check_deploy_imports.py` and a local `docker build` are the first real checks; send any error you get.
