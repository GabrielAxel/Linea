"""Async lineage service for tracking model runs, metrics, and artifacts."""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel, Field
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

DB_URL = "sqlite+aiosqlite:///./.data/lineage.db"
DATA_DIR = Path(".data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

engine: AsyncEngine = create_async_engine(DB_URL, echo=False, poolclass=NullPool)
AsyncSessionMaker = async_sessionmaker(engine, expire_on_commit=False)


@event.listens_for(engine.sync_engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA synchronous=NORMAL;")
    cursor.execute("PRAGMA temp_store=MEMORY;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.close()


async def _create_tables() -> None:
    create_runs = """
        CREATE TABLE IF NOT EXISTS runs (
            id TEXT PRIMARY KEY,
            started_at TIMESTAMP NOT NULL,
            ended_at TIMESTAMP NULL,
            model TEXT NOT NULL,
            prompt_versions TEXT NOT NULL,
            dataset TEXT NOT NULL,
            case_id TEXT NOT NULL
        );
    """
    create_metrics = """
        CREATE TABLE IF NOT EXISTS metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            created_at TIMESTAMP NOT NULL,
            FOREIGN KEY(run_id) REFERENCES runs(id)
        );
    """
    create_artifacts = """
        CREATE TABLE IF NOT EXISTS artifacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            key TEXT NOT NULL,
            path TEXT NOT NULL,
            created_at TIMESTAMP NOT NULL,
            FOREIGN KEY(run_id) REFERENCES runs(id)
        );
    """
    async with engine.begin() as conn:
        await conn.execute(text(create_runs))
        await conn.execute(text(create_metrics))
        await conn.execute(text(create_artifacts))


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _serialize_prompt_versions(prompt_versions: Dict[str, Any]) -> str:
    try:
        return json.dumps(prompt_versions, sort_keys=True)
    except TypeError as exc:
        raise ValueError("prompt_versions must be JSON-serializable") from exc


def _deserialize_prompt_versions(raw: str) -> Dict[str, Any]:
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        logger.error("Failed to decode prompt_versions; returning empty dict.")
        return {}


def _normalize_artifact_path(path: str) -> str:
    normalized = path.strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if normalized.startswith("/"):
        normalized = normalized.lstrip("/")
    return normalized


async def _run_exists(run_id: str, session: Optional[AsyncSession] = None) -> bool:
    owns_session = session is None
    if owns_session:
        session = AsyncSessionMaker()
    try:
        assert session is not None
        result = await session.execute(text("SELECT 1 FROM runs WHERE id = :run_id"), {"run_id": run_id})
        return result.scalar_one_or_none() is not None
    finally:
        if owns_session:
            await session.close()


async def start_run(model: str, prompt_versions: Dict[str, Any], dataset: str, case_id: str) -> str:
    run_id = str(uuid4())
    started_at = _utc_now().isoformat()
    prompt_json = _serialize_prompt_versions(prompt_versions)
    async with AsyncSessionMaker() as session:
        await session.execute(
            text(
                """
                INSERT INTO runs (id, started_at, ended_at, model, prompt_versions, dataset, case_id)
                VALUES (:id, :started_at, NULL, :model, :prompt_versions, :dataset, :case_id)
                """
            ),
            {
                "id": run_id,
                "started_at": started_at,
                "model": model,
                "prompt_versions": prompt_json,
                "dataset": dataset,
                "case_id": case_id,
            },
        )
        await session.commit()
    logger.info(
        "Lineage run started | run_id={run_id} model={model} dataset={dataset} case_id={case_id}",
        run_id=run_id,
        model=model,
        dataset=dataset,
        case_id=case_id,
    )
    return run_id


async def log_metric(run_id: str, key: str, value: Union[str, float, int]) -> None:
    async with AsyncSessionMaker() as session:
        if not await _run_exists(run_id, session=session):
            raise ValueError(f"Run {run_id} not found")
        await session.execute(
            text(
                """
                INSERT INTO metrics (run_id, key, value, created_at)
                VALUES (:run_id, :key, :value, :created_at)
                """
            ),
            {
                "run_id": run_id,
                "key": key,
                "value": str(value),
                "created_at": _utc_now().isoformat(),
            },
        )
        await session.commit()
    logger.info("Metric logged | run_id={run_id} key={key} value={value}", run_id=run_id, key=key, value=value)


async def log_artifact(run_id: str, key: str, path: str) -> None:
    normalized_path = _normalize_artifact_path(path)
    async with AsyncSessionMaker() as session:
        if not await _run_exists(run_id, session=session):
            raise ValueError(f"Run {run_id} not found")
        await session.execute(
            text(
                """
                INSERT INTO artifacts (run_id, key, path, created_at)
                VALUES (:run_id, :key, :path, :created_at)
                """
            ),
            {
                "run_id": run_id,
                "key": key,
                "path": normalized_path,
                "created_at": _utc_now().isoformat(),
            },
        )
        await session.commit()
    logger.info(
        "Artifact logged | run_id={run_id} key={key} path={path}",
        run_id=run_id,
        key=key,
        path=normalized_path,
    )


async def end_run(run_id: str) -> None:
    ended_at = _utc_now().isoformat()
    async with AsyncSessionMaker() as session:
        result = await session.execute(
            text(
                """
                UPDATE runs
                SET ended_at = :ended_at
                WHERE id = :run_id
                """
            ),
            {"ended_at": ended_at, "run_id": run_id},
        )
        if result.rowcount == 0:
            raise ValueError(f"Run {run_id} not found")
        await session.commit()
    logger.info("Lineage run ended | run_id={run_id}", run_id=run_id)


async def _fetch_run_summaries() -> List[Dict[str, Any]]:
    query = text(
        """
        SELECT
            r.id,
            r.started_at,
            r.ended_at,
            r.model,
            r.prompt_versions,
            r.dataset,
            r.case_id,
            (SELECT COUNT(1) FROM metrics m WHERE m.run_id = r.id) AS metrics_count,
            (SELECT COUNT(1) FROM artifacts a WHERE a.run_id = r.id) AS artifacts_count
        FROM runs r
        ORDER BY r.started_at DESC
        """
    )
    async with AsyncSessionMaker() as session:
        result = await session.execute(query)
        rows = result.mappings().all()
    summaries: List[Dict[str, Any]] = []
    for row in rows:
        summaries.append(
            {
                "id": row["id"],
                "started_at": row["started_at"],
                "ended_at": row["ended_at"],
                "model": row["model"],
                "prompt_versions": _deserialize_prompt_versions(row["prompt_versions"]),
                "dataset": row["dataset"],
                "case_id": row["case_id"],
                "metrics_count": int(row["metrics_count"]),
                "artifacts_count": int(row["artifacts_count"]),
            }
        )
    return summaries


async def _fetch_run_detail(run_id: str) -> Optional[Dict[str, Any]]:
    run_query = text(
        """
        SELECT
            id,
            started_at,
            ended_at,
            model,
            prompt_versions,
            dataset,
            case_id
        FROM runs
        WHERE id = :run_id
        """
    )
    metrics_query = text(
        """
        SELECT id, key, value, created_at
        FROM metrics
        WHERE run_id = :run_id
        ORDER BY created_at ASC
        """
    )
    artifacts_query = text(
        """
        SELECT id, key, path, created_at
        FROM artifacts
        WHERE run_id = :run_id
        ORDER BY created_at ASC
        """
    )
    async with AsyncSessionMaker() as session:
        run_result = await session.execute(run_query, {"run_id": run_id})
        run_row = run_result.mappings().one_or_none()
        if run_row is None:
            return None
        metrics_result = await session.execute(metrics_query, {"run_id": run_id})
        metrics_rows = metrics_result.mappings().all()
        artifacts_result = await session.execute(artifacts_query, {"run_id": run_id})
        artifacts_rows = artifacts_result.mappings().all()

    run_payload = {
        "id": run_row["id"],
        "started_at": run_row["started_at"],
        "ended_at": run_row["ended_at"],
        "model": run_row["model"],
        "prompt_versions": _deserialize_prompt_versions(run_row["prompt_versions"]),
        "dataset": run_row["dataset"],
        "case_id": run_row["case_id"],
    }
    metrics_payload = [
        {
            "id": metric["id"],
            "key": metric["key"],
            "value": metric["value"],
            "created_at": metric["created_at"],
        }
        for metric in metrics_rows
    ]
    artifacts_payload = [
        {
            "id": artifact["id"],
            "key": artifact["key"],
            "path": artifact["path"],
            "created_at": artifact["created_at"],
        }
        for artifact in artifacts_rows
    ]
    return {"run": run_payload, "metrics": metrics_payload, "artifacts": artifacts_payload}


class StartRunRequest(BaseModel):
    model: str
    prompt_versions: Dict[str, Any]
    dataset: str
    case_id: str


class StartRunResponse(BaseModel):
    run_id: str


class MetricRequest(BaseModel):
    run_id: str
    key: str
    value: Union[str, float, int]


class ArtifactRequest(BaseModel):
    run_id: str
    key: str
    path: str


class EndRunRequest(BaseModel):
    run_id: str


class StatusResponse(BaseModel):
    status: str = Field(default="ok")


class RunSummary(BaseModel):
    id: str
    started_at: datetime
    ended_at: Optional[datetime]
    model: str
    prompt_versions: Dict[str, Any]
    dataset: str
    case_id: str
    metrics_count: int
    artifacts_count: int


class MetricRecord(BaseModel):
    id: int
    key: str
    value: str
    created_at: datetime


class ArtifactRecord(BaseModel):
    id: int
    key: str
    path: str
    created_at: datetime


class RunDetail(BaseModel):
    run: RunSummary
    metrics: List[MetricRecord]
    artifacts: List[ArtifactRecord]


app = FastAPI(title="Lineage Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def _on_startup() -> None:
    await _create_tables()
    logger.info("Lineage service ready | database={db}", db=DB_URL)


@app.post("/lineage/start", response_model=StartRunResponse)
async def api_start_run(payload: StartRunRequest) -> StartRunResponse:
    run_id = await start_run(
        model=payload.model,
        prompt_versions=payload.prompt_versions,
        dataset=payload.dataset,
        case_id=payload.case_id,
    )
    return StartRunResponse(run_id=run_id)


@app.post("/lineage/metric", response_model=StatusResponse)
async def api_log_metric(payload: MetricRequest) -> StatusResponse:
    try:
        await log_metric(payload.run_id, payload.key, payload.value)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return StatusResponse()


@app.post("/lineage/artifact", response_model=StatusResponse)
async def api_log_artifact(payload: ArtifactRequest) -> StatusResponse:
    try:
        await log_artifact(payload.run_id, payload.key, payload.path)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return StatusResponse()


@app.post("/lineage/end", response_model=StatusResponse)
async def api_end_run(payload: EndRunRequest) -> StatusResponse:
    try:
        await end_run(payload.run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return StatusResponse()


@app.get("/lineage/runs", response_model=List[RunSummary])
async def api_list_runs() -> List[RunSummary]:
    summaries_raw = await _fetch_run_summaries()
    return [RunSummary.model_validate(summary) for summary in summaries_raw]


@app.get("/lineage/run/{run_id}", response_model=RunDetail)
async def api_get_run(run_id: str) -> RunDetail:
    detail = await _fetch_run_detail(run_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    run_summary = RunSummary.model_validate(
        {
            **detail["run"],
            "metrics_count": len(detail["metrics"]),
            "artifacts_count": len(detail["artifacts"]),
        }
    )
    metrics = [MetricRecord.model_validate(metric) for metric in detail["metrics"]]
    artifacts = [ArtifactRecord.model_validate(artifact) for artifact in detail["artifacts"]]
    return RunDetail(run=run_summary, metrics=metrics, artifacts=artifacts)


async def _run_demo() -> None:
    run_id = await start_run(
        model="gpt-5-codex",
        prompt_versions={"intake": "v1.2.0", "aus": "v0.9.1"},
        dataset="demo_dataset",
        case_id="CASE-DEMO-01",
    )
    await log_metric(run_id, "aus_ready", 0.87)
    await log_artifact(run_id, "decision_json", "artifacts/demo_decision.json")
    await end_run(run_id)
    detail = await _fetch_run_detail(run_id)
    if detail:
        total_metrics = len(detail["metrics"])
        total_artifacts = len(detail["artifacts"])
        logger.info(
            "Demo lineage run complete | run_id={run_id} metrics={metrics} artifacts={artifacts}",
            run_id=run_id,
            metrics=total_metrics,
            artifacts=total_artifacts,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lineage service utilities.")
    parser.add_argument("--demo", action="store_true", help="Run a demo lineage capture.")
    args = parser.parse_args()
    if args.demo:
        asyncio.run(_run_demo())
    else:
        logger.info("Lineage service module loaded. Use --demo to run the sample workflow.")


if __name__ == "__main__":
    main()
