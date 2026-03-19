# Linea

Linea is a synthetic mortgage demo that turns a loan folder into structured facts, validation results, an AUS-shaped payload, a compliance decision, a one-page underwriter brief, and a lineage trail for metrics and artifact inspection.

## What the app does

1. Intake reads a case folder containing `loan.json`, `urla_ulad.xml`, and supporting PDFs.
2. Validation applies cross-document and policy checks.
3. AUS adapter builds a DU/LPA-shaped mock payload.
4. Compliance generates specific adverse-action reasons when needed.
5. Summarizer produces a brief for the underwriter.
6. Lineage stores run metadata, metrics, and artifact paths in SQLite.
7. Streamlit shows recent runs, KPIs, and generated artifacts.

## Repo layout

- `main.py`: main FastAPI app that mounts the sub-services and exposes the orchestration endpoints.
- `apps/ui/Home.py`: Streamlit dashboard.
- `services/`: individual FastAPI services for intake, validation, AUS adapter, compliance, summarizer, and lineage.
- `scripts/run_demo_end_to_end.py`: CLI runner for a single synthetic case.
- `evals/`: KPI helpers and demo datasets.
- `data/synth/`: synthetic loan cases used for demo runs.
- `data/policy/`, `data/schemas/`, `prompts/`, `tests/`: placeholders for policy, schemas, prompts, and tests.

## Requirements

- Python 3.11+
- Tesseract OCR installed locally if you want OCR enabled outside Docker
- Docker and Docker Compose if you want the containerized flow

## Local setup

```bash
make bootstrap
```

That creates `.venv` and installs `requirements.txt`.

Optional:

```bash
cp .env.example .env
```

The shipped `.env.example` currently exposes `LLM_MODEL` and `LLM_TEMPERATURE`.

## Run locally

Start the API:

```bash
. .venv/bin/activate
uvicorn main:app --reload
```

Start the UI in a second terminal:

```bash
. .venv/bin/activate
streamlit run apps/ui/Home.py
```

Endpoints:

- API: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`
- API health: `http://localhost:8000/healthz`
- UI: `http://localhost:8501`

## Run with Docker

```bash
docker compose build
docker compose up
```

This starts:

- API on `http://localhost:8000`
- UI on `http://localhost:8501`

## Demo data

Synthetic cases live under `data/synth/A/CASE0001` through `data/synth/A/CASE0010`.

Each case contains:

- `loan.json`
- `urla_ulad.xml`
- `w2_2024.pdf`
- `paystub_may.pdf`
- `bank_apr_may.pdf`

Some cases also include `*_noisy.pdf` variants used by intake when present.

## Running a demo case

With the API running, trigger one case through the main orchestration endpoint:

```bash
curl -X POST http://localhost:8000/run \
  -H 'Content-Type: application/json' \
  -d '{"case":"data/synth/A/CASE0001","dataset":"cohort_A"}'
```

Or run the end-to-end CLI directly against the individual services:

```bash
. .venv/bin/activate
python scripts/run_demo_end_to_end.py --case data/synth/A/CASE0001
```

Generated outputs are written to `artifacts/<CASE_ID>/` and lineage state is stored in `.data/lineage.db`.

## Environment variables

- `INTAKE_OCR`: defaults to `on`; set to `off` to disable OCR in the intake service.
- `LLM_MODEL`: passed through in Docker; current app code defaults to `gpt-5-codex` where model metadata is recorded.
- `LLM_TEMPERATURE`: passed through in Docker for compatibility with future model-backed flows.

## Tooling

- `make bootstrap`: create virtualenv and install dependencies.
- `make up`: start Docker Compose with a rebuild.
- `make down`: stop Docker Compose and remove volumes.
- `make fmt`: run `ruff check --fix`.
- `make test`: run `pytest -q`.

## Notes for a fresh GitHub repo

- Runtime outputs such as `.venv/`, `.data/`, `artifacts/`, caches, and local SQLite files are intentionally ignored.
- The committed demo data under `data/synth/` is kept because the app relies on it for reproducible runs.
