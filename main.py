# main.py
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import httpx
from evals.metrics.metrics import (
    adverse_action_specificity,
    aus_ready_rate,
    extraction_f1,
    touches_per_file,
)
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel, Field

# Mount existing sub-apps
from services.aus_adapter.main import app as aus_app
from services.compliance.main import app as compliance_app
from services.intake.main import app as intake_app
from services.lineage.main import app as lineage_app
from services.summarizer.main import app as summarizer_app
from services.validation.main import app as validation_app


# ---------- Logging ----------
logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    diagnose=False,
    backtrace=False,
)

# ---------- Constants ----------
APP_TITLE = "Linea — Main API"

MODEL_ID = "gpt-5-codex"
PROMPT_VERSIONS: Dict[str, str] = {"validator": "v1", "brief": "v1"}
REQUIRED_CASE_FILES = ("loan.json", "urla_ulad.xml")

SERVICE_PORTS: Dict[str, int] = {
    "intake": 8011,
    "validation": 8012,
    "aus": 8013,
    "compliance": 8014,
    "summarizer": 8015,
    "lineage": 8016,
}

SERVICE_HEALTH_PATHS: Dict[str, str] = {
    "intake": "/docs",
    "validation": "/docs",
    "aus": "/docs",
    "compliance": "/docs",
    "summarizer": "/docs",
    "lineage": "/lineage/runs",
}

LINEAGE_ENDPOINTS: Dict[str, str] = {
    "start": "/lineage/start",
    "metric": "/lineage/metric",
    "artifact": "/lineage/artifact",
    "end": "/lineage/end",
}


# ---------- Errors ----------
class ServiceError(Exception):
    """Raised when an HTTP interaction fails."""


class OrchestrationError(Exception):
    """Raised when the orchestration pipeline fails."""

    def __init__(self, message: str, run_id: Optional[str] = None) -> None:
        super().__init__(message)
        self.run_id = run_id


# ---------- Models ----------
class RunRequest(BaseModel):
    case: str = Field(..., description="Path to the case directory (e.g., data/synth/A/CASE0001).")
    dataset: str = Field("cohort_A", description="Dataset identifier for lineage grouping.")


class RunSummary(BaseModel):
    run_id: str
    case_id: str
    kpis: Dict[str, Optional[float]]
    artifact_paths: Dict[str, str]


# ---------- FastAPI app ----------
app = FastAPI(title=APP_TITLE)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount sub-services
app.mount("/intake", intake_app)
app.mount("/validation", validation_app)
app.mount("/aus", aus_app)
app.mount("/compliance", compliance_app)
app.mount("/summarizer", summarizer_app)
app.mount("/lineage", lineage_app)


# ---------- Helpers ----------
def _service_base(name: str) -> str:
    return f"http://localhost:{SERVICE_PORTS[name]}"


def _case_id_from_path(path: Path) -> str:
    name = path.name.strip()
    if not name:
        raise ValueError("Unable to derive case identifier from path.")
    return name.upper()


def _normalize_artifact_path(path: Path) -> str:
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.as_posix()


def _ensure_mapping(obj: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ServiceError(f"{context} must be an object.")
    return obj


def _require_field(data: Mapping[str, Any], field: str, context: str) -> Any:
    if field not in data:
        raise ServiceError(f"{context} missing '{field}' field.")
    return data[field]


async def _post_json(
    client: httpx.AsyncClient,
    name: str,
    url: str,
    payload: Mapping[str, Any],
    timeout: float = 15.0,
) -> Any:
    try:
        response = await client.post(url, json=payload, timeout=timeout)
    except httpx.HTTPError as exc:
        raise ServiceError(f"{name} POST {url} failed: connection error {exc}") from exc

    snippet = response.text[:200] if response.text else ""
    if response.status_code != 200:
        raise ServiceError(f"{name} POST {url} failed: {response.status_code} {snippet}")

    if not response.text.strip():
        return {}
    try:
        return response.json()
    except json.JSONDecodeError as exc:
        raise ServiceError(f"{name} POST {url} failed: invalid JSON {snippet}") from exc


async def _send_lineage_metric(client: httpx.AsyncClient, run_id: str, key: str, value: str) -> None:
    url = f"{_service_base('lineage')}{LINEAGE_ENDPOINTS['metric']}"
    await _post_json(client, f"Lineage metric '{key}'", url, {"run_id": run_id, "key": key, "value": value})


async def _send_lineage_artifact(client: httpx.AsyncClient, run_id: str, key: str, path: str) -> None:
    url = f"{_service_base('lineage')}{LINEAGE_ENDPOINTS['artifact']}"
    await _post_json(client, f"Lineage artifact '{key}'", url, {"run_id": run_id, "key": key, "path": path})


def _write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True)
    path.write_text(f"{text}\n", encoding="utf-8")
    return path


def _write_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not content.endswith("\n"):
        content = f"{content}\n"
    path.write_text(content, encoding="utf-8")
    return path


async def _probe_service(client: httpx.AsyncClient, name: str) -> tuple[str, str]:
    url = f"{_service_base(name)}{SERVICE_HEALTH_PATHS[name]}"
    try:
        response = await client.get(url, timeout=1.0)
        status = "ok" if response.status_code == 200 else f"down({response.status_code})"
    except httpx.HTTPError:
        status = "down"
    return name, status


# ---------- Orchestration ----------
async def _orchestrate_case(case_path: Path, dataset: str) -> RunSummary:
    case_id = _case_id_from_path(case_path)
    artifacts_root = Path("artifacts") / case_id

    metrics: Dict[str, Optional[float]] = {
        "aus_ready_rate": None,
        "touches_per_file": None,
        "adverse_action_specificity": None,
        "extraction_f1": None,
    }
    artifact_paths: Dict[str, str] = {}

    run_id: Optional[str] = None
    lineage_base = _service_base("lineage")

    async with httpx.AsyncClient() as client:
        try:
            # Start lineage run
            start_payload = {
                "case_id": case_id,
                "dataset": dataset,
                "model": MODEL_ID,
                "prompt_versions": PROMPT_VERSIONS,
            }
            start_response = await _post_json(client, "Lineage start", f"{lineage_base}{LINEAGE_ENDPOINTS['start']}", start_payload)
            run_id_value = start_response.get("run_id")
            if run_id_value is None:
                raise ServiceError("Lineage start response missing 'run_id'.")
            run_id = str(run_id_value)
            logger.info(f"Lineage run_id acquired: {run_id}")

            # Intake
            facts = await _post_json(client, "Intake", f"{_service_base('intake')}/intake/run", {"folder": case_path.as_posix()})

            # Validation (send facts directly)
            validation = await _post_json(client, "Validation", f"{_service_base('validation')}/validation/run", facts)

            # AUS
            aus = await _post_json(client, "AUS", f"{_service_base('aus')}/aus/build", {"facts": facts, "validation": validation})
            aus_map = _ensure_mapping(aus, "AUS response")
            aus_mock = _require_field(aus_map, "mock", "AUS response")
            aus_payload = _require_field(aus_map, "payload", "AUS response")

            # Compliance
            decision = await _post_json(
                client, "Compliance", f"{_service_base('compliance')}/compliance/explain",
                {"facts": facts, "validation": validation, "aus_mock": aus_mock}
            )

            # Summarizer
            brief = await _post_json(
                client, "Summarizer", f"{_service_base('summarizer')}/summarizer/brief",
                {"facts": facts, "validation": validation, "aus_payload": aus_payload, "aus_mock": aus_mock, "decision": decision}
            )

            # Persist artifacts locally (for dashboard viewing)
            artifact_paths["facts"] = _normalize_artifact_path(_write_json(artifacts_root / "facts.json", facts))
            artifact_paths["validation"] = _normalize_artifact_path(_write_json(artifacts_root / "val.json", validation))
            artifact_paths["aus"] = _normalize_artifact_path(_write_json(artifacts_root / "aus.json", aus))
            artifact_paths["decision"] = _normalize_artifact_path(_write_json(artifacts_root / "decision.json", decision))

            # Brief content normalization
            if isinstance(brief, str):
                brief_content = brief
            elif isinstance(brief, Mapping):
                # allow either {"markdown": "..."} or {"content": "..."}
                brief_content = (
                    brief.get("markdown")
                    or brief.get("content")
                    or json.dumps(brief, indent=2, sort_keys=True)
                )
            else:
                brief_content = json.dumps(brief, indent=2, sort_keys=True)

            artifact_paths["brief"] = _normalize_artifact_path(_write_text(artifacts_root / "brief.md", brief_content))

            # Compute KPIs from this run's artifacts
            val_record: Optional[Mapping[str, Any]] = validation if isinstance(validation, Mapping) else None
            decision_record: Optional[Mapping[str, Any]] = decision if isinstance(decision, Mapping) else None

            if val_record is not None:
                metrics["aus_ready_rate"] = aus_ready_rate([val_record])
                metrics["touches_per_file"] = touches_per_file([val_record])
            else:
                logger.warning("Validation response missing mapping payload; KPI metrics skipped.")

            if decision_record is not None:
                metrics["adverse_action_specificity"] = adverse_action_specificity([decision_record])
            else:
                logger.warning("Compliance response missing mapping payload; specificity metric skipped.")

            if isinstance(facts, Mapping):
                # F1 as a self-match sanity (truth=extracted for demo)
                metrics["extraction_f1"] = extraction_f1(facts, facts)
            else:
                logger.warning("Facts response missing mapping payload; F1 metric skipped.")

            # Log artifacts & metrics to Lineage
            #   Artifacts
            for k, p in artifact_paths.items():
                try:
                    await _send_lineage_artifact(client, run_id, k, p)
                except Exception as exc:
                    logger.error(f"Lineage artifact '{k}' error: {exc}")

            #   Metrics
            for k, v in metrics.items():
                try:
                    val_str = f"{(v if v is not None else 0.0):.4f}"
                    await _send_lineage_metric(client, run_id, k, val_str)
                except Exception as exc:
                    logger.error(f"Lineage metric '{k}' error: {exc}")

        except Exception as exc:
            # Attempt to end the run even on error
            if run_id:
                try:
                    await _post_json(client, "Lineage end (error)", f"{lineage_base}{LINEAGE_ENDPOINTS['end']}", {"run_id": run_id})
                except Exception as end_exc:
                    logger.error(f"Lineage end failed after error: {end_exc}")
            raise OrchestrationError(str(exc), run_id=run_id) from exc

        # End lineage run (success path)
        try:
            await _post_json(client, "Lineage end", f"{lineage_base}{LINEAGE_ENDPOINTS['end']}", {"run_id": run_id})
        except Exception as end_exc:
            logger.error(f"Lineage end failed: {end_exc}")

    return RunSummary(run_id=run_id or "", case_id=case_id, kpis=metrics, artifact_paths=artifact_paths)


# ---------- Routes ----------
@app.get("/")
def root() -> Dict[str, str]:
    return {"app": APP_TITLE, "message": "See /health and /run_one, or use mounted sub-apps."}


@app.get("/health")
async def health() -> Dict[str, Any]:
    """Probe sub-services and return a quick summary JSON (ok/down)."""
    async with httpx.AsyncClient(timeout=1.0) as client:
        results = dict(await asyncio.gather(*[_probe_service(client, s) for s in SERVICE_PORTS.keys()]))

    overall = "ok" if all(v.startswith("ok") for v in results.values()) else "degraded"
    return {"status": overall, "services": results}


@app.post("/run_one", response_model=RunSummary)
async def run_one(req: RunRequest) -> RunSummary:
    """Orchestrate a single case end-to-end and return summary (run_id, KPIs, artifacts)."""
    case_path = Path(req.case).resolve()
    if not case_path.exists():
        raise HTTPException(status_code=400, detail=f"Case folder not found: {req.case}")

    # Warn (don’t block) if expected files are missing; many demos still work.
    missing = [f for f in REQUIRED_CASE_FILES if not (case_path / f).exists()]
    if missing:
        logger.warning(f"Case {case_path.name} missing files: {missing}")

    try:
        summary = await _orchestrate_case(case_path, req.dataset)
        return summary
    except OrchestrationError as exc:
        raise HTTPException(status_code=500, detail=f"Orchestration failed: {exc}") from exc

