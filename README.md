# Smart Racing AI

An original arcade-style browser racing prototype with session telemetry, a local Python API and an analytics dashboard. This repository contains the recovered browser/telemetry/dashboard project snapshot.

## Architecture

```mermaid
flowchart LR
    A[Three.js browser game] -->|Completed race JSON| B[FastAPI telemetry API]
    B --> C[(Local gameplay CSV)]
    C --> D[Streamlit analytics]
    D --> E[Visualizations and ML baselines]
```

## Setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Activate .venv for your platform
python -m pip install -r requirements.txt
```

In separate terminals in the project directory, run:

```bash
python -m uvicorn telemetry_api:app --host 127.0.0.1 --port 8001
python -m streamlit run dashboard_v2.py --server.port 8502
python -m http.server 8080 --bind 127.0.0.1
```

Open http://localhost:8080/ to play and http://localhost:8502/ for the dashboard. The game loads Three.js from a CDN, so it needs internet access. Complete a race to generate the local `data/gameplay.csv`; the dashboard depends on recorded sessions.

## Included components

- `index.html`: racing controls, arcade physics, weather and browser telemetry.
- `telemetry_api.py`: FastAPI health endpoint and race ingestion.
- `dashboard_v2.py`: descriptive analytics, visualizations, a chronological Ridge regression baseline for lap-time prediction, and K-means clustering when sufficient sessions are available.
- Driving-style labels are rule-based, not a trained neural network.

## Offline telemetry tests

The telemetry API rejects negative timings, speeds and event counts, and non-finite numeric race statistics before appending to the CSV. A zero best-lap time remains the browser's sentinel for no recorded lap. Scores may be negative.

```bash
python -m pip install fastapi httpx
python -m unittest discover -s tests -v
```

Tests use a temporary CSV and synthetic requests; no gameplay data or running browser is required.

## Limitations

This is a local coursework prototype, not a professional simulator. It has no authentication and is not intended to expose the API publicly. Record enough sessions before interpreting the model metrics. Generated telemetry is excluded from version control; no fabricated measurements are bundled.
