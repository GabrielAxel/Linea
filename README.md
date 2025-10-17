# AmeriSave AI – Doc-to-Decision + Compliance + Eval (Demo)

This repo is a **board-ready demo** of how a CAIO would ship agentic AI for a mortgage lender—focusing on **throughput, quality, and governance**.

**90-second Goal:** Drop a **synthetic loan folder**. App extracts facts, validates, builds a **DU/LPA-shaped payload** (mock submit), produces a **one-page underwriter brief**, and—if denied—emits **specific adverse-action reasons** with an **audit trail**. The **dashboard** shows **AUS-ready%**, **touches/file**, and **time-to-brief**.

## What it does
1. **Doc-to-Decision Agent**: Ingests synthetic **URLA/ULAD-like XML** + **W-2/paystub/bank PDFs**, extracts facts, runs **ULAD-style** and **cross-doc** checks, and produces a concise **underwriter brief** with **conditions to clear**.  
2. **AUS-shaped Adapter**: Builds a **DU/LPA-shaped** payload (mock submit) to prove compatibility with standard rails.  
3. **Compliance Guardian**: For denials or counteroffers, generates **Reg-B-style specific reasons** (no boilerplate) with an **audit trail** and policy guardrails.  
4. **Eval & Lineage**: Logs every run (inputs → prompts → model/version → outputs → metrics) and shows a **dashboard** of KPIs: **AUS-ready %**, **touches/file**, **time-to-brief**, **adverse-action specificity**, **extraction F1**.

## Quickstart
**Docker**
```bash
docker compose build
docker compose up
# API: http://localhost:8000  |  UI: http://localhost:8501
# Health: http://localhost:8000/healthz  |  Docs: http://localhost:8000/docs

------
Local

make bootstrap
uvicorn main:app --reload
# In another terminal:
streamlit run apps/ui/Home.py


Data & Demo

make data      # (Step 3 will add generators)
make demo      # (Step 10 will add the end-to-end runner)

Repo at a glance

services/ — FastAPI micro-services: intake, validation, aus_adapter, compliance, summarizer, lineage

scripts/ — Synthetic data generators and end-to-end runner

evals/ — Datasets and metrics

apps/ui/ — Streamlit dashboard (KPIs, drill-down)

prompts/ — Runtime prompts (validator/brief/adverse-action)

data/ — policy/ (reason templates, guardrails), schemas/ (summaries), synth/ (generated cases)

KPIs

AUS-ready on first pass (%)

Touches per file (proxy: # of “conditions to clear”)

Time to underwriter brief (s)

Adverse-action specificity (numeric + field anchors; no banned phrases)

Extraction F1 (extracted facts vs. synthetic truth)

Guardrails

Structured outputs only (JSON schema + retries)

Synthetic data only; PII placeholders; redact logs

Forbid vague “algorithm decided” phrasing; require specific reasons

Every run versioned (dataset, prompts, model, metrics)

DB: SQLite (WAL); API writes, UI reads.
LLM runtime env: LLM_MODEL (default gpt-5-codex), LLM_TEMPERATURE (default 0.2).
