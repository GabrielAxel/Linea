from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional
from urllib import error, request

import typer
from evals.metrics.metrics import (
    adverse_action_specificity,
    aus_ready_rate,
    extraction_f1,
    touches_per_file,
)
from loguru import logger


class ServiceError(Exception):
    """Raised when an HTTP interaction fails."""


app = typer.Typer(add_completion=False)


def _configure_logging() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
        diagnose=False,
        backtrace=False,
    )


def _case_id_from_path(path: str) -> str:
    name = Path(path).name.strip()
    if not name:
        raise ValueError("Unable to derive case identifier from path.")
    return name.upper()


def _service_url(port: int, path: str) -> str:
    base = f"http://localhost:{port}"
    if not path.startswith("/"):
        path = f"/{path}"
    return f"{base}{path}"


def _post_json(url: str, body: Mapping[str, Any], timeout: float = 15.0) -> Any:
    raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
    req = request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            status = resp.getcode()
            payload = resp.read()
    except error.HTTPError as exc:
        data = exc.read() if exc.fp else b""
        snippet = data.decode("utf-8", errors="replace")[:200]
        raise ServiceError(f"{exc.code}: {snippet}") from exc
    except error.URLError as exc:
        raise ServiceError(f"connection error: {exc.reason}") from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise ServiceError(f"unexpected error: {exc}") from exc

    if status != 200:
        snippet = payload.decode("utf-8", errors="replace")[:200]
        raise ServiceError(f"{status}: {snippet}")
    if not payload:
        raise ServiceError("empty response body")
    try:
        return json.loads(payload.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ServiceError(f"invalid JSON: {exc.msg}") from exc


def _write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True)
    path.write_text(f"{text}\n", encoding="utf-8")
    return path


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else f"{text}\n", encoding="utf-8")
    return path


def _normalize_artifact_path(path: Path) -> str:
    try:
        relative = path.relative_to(Path.cwd())
    except ValueError:
        relative = path
    return relative.as_posix()


def _require_field(data: Mapping[str, Any], field: str, context: str) -> Any:
    if field not in data:
        raise ServiceError(f"{context} missing '{field}' field.")
    return data[field]


def _iterate_metrics(values: Mapping[str, float]) -> Iterable[tuple[str, float]]:
    for key, value in values.items():
        yield key, value


def _call_service(name: str, url: str, payload: Mapping[str, Any]) -> Any:
    logger.info(f"{name} POST -> {url}")
    try:
        response = _post_json(url, payload)
    except ServiceError as exc:
        raise ServiceError(f"{name} error {exc}") from exc
    logger.info(f"{name} POST <- 200")
    return response


@app.command()
def main(
    case: Path = typer.Option(..., "--case", exists=True, dir_okay=True, resolve_path=True, help="Case folder path."),
    dataset: str = typer.Option("cohort_A", "--dataset", help="Dataset identifier."),
    intake_port: int = typer.Option(8011, "--ports-intake", min=1, max=65535, help="Intake service port."),
    validation_port: int = typer.Option(8012, "--ports-validation", min=1, max=65535, help="Validation service port."),
    aus_port: int = typer.Option(8013, "--ports-aus", min=1, max=65535, help="AUS service port."),
    compliance_port: int = typer.Option(8014, "--ports-compliance", min=1, max=65535, help="Compliance service port."),
    summarizer_port: int = typer.Option(8015, "--ports-summarizer", min=1, max=65535, help="Summarizer service port."),
    lineage_port: int = typer.Option(8016, "--ports-lineage", min=1, max=65535, help="Lineage service port."),
    run_metrics: bool = typer.Option(True, "--run-metrics/--no-run-metrics", help="Toggle KPI computation."),
    save_artifacts: bool = typer.Option(True, "--save-artifacts/--no-save-artifacts", help="Toggle artifact persistence."),
    model: str = typer.Option("gpt-5-codex", "--model", help="Model identifier."),
    prompt_versions: str = typer.Option(
        '{"validator":"v1","brief":"v1"}',
        "--prompt-versions",
        help="JSON string with prompt version info.",
    ),
) -> None:
    _configure_logging()

    try:
        prompt_versions_dict = json.loads(prompt_versions)
        if not isinstance(prompt_versions_dict, dict):
            raise ValueError("Prompt versions must decode to an object.")
    except (json.JSONDecodeError, ValueError) as exc:
        logger.error(f"Prompt versions invalid: {exc}")
        raise typer.Exit(1) from exc

    required_files = ["loan.json", "urla_ulad.xml"]
    missing = [name for name in required_files if not (case / name).exists()]
    if missing:
        logger.error(f"Case folder missing required files: {', '.join(missing)}")
        raise typer.Exit(1)

    case_id = _case_id_from_path(case.as_posix())
    artifacts_root = Path("artifacts") / case_id
    lineage_base = f"http://localhost:{lineage_port}"

    metrics_values: Dict[str, Optional[float]] = {
        "aus_ready_rate": None,
        "touches_per_file": None,
        "adverse_action_specificity": None,
        "extraction_f1": None,
    }
    artifacts_written: Dict[str, Path] = {}

    run_id: Optional[str] = None
    run_failed = False
    exit_exc: Optional[BaseException] = None

    try:
        start_payload = {
            "case_id": case_id,
            "dataset": dataset,
            "model": model,
            "prompt_versions": prompt_versions_dict,
        }
        logger.info(f"Lineage start POST -> {lineage_base}/lineage/start")
        start_response = _post_json(f"{lineage_base}/lineage/start", start_payload)
        run_id_value = start_response.get("run_id")
        if run_id_value is None:
            raise ServiceError("Lineage start missing run_id.")
        run_id = str(run_id_value)
        logger.info(f"Lineage run_id: {run_id}")

        facts = _call_service(
            "Intake",
            _service_url(intake_port, "/intake/run"),
            {"folder": case.as_posix()},
        )

        validation = _call_service(
            "Validation",
            _service_url(validation_port, "/validation/run"),
            facts,
        )

        aus = _call_service(
            "AUS",
            _service_url(aus_port, "/aus/build"),
            {"facts": facts, "validation": validation},
        )

        aus_mock = _require_field(aus, "mock", "AUS response")
        aus_payload = _require_field(aus, "payload", "AUS response")

        decision = _call_service(
            "Compliance",
            _service_url(compliance_port, "/compliance/explain"),
            {"facts": facts, "validation": validation, "aus_mock": aus_mock},
        )

        brief = _call_service(
            "Summarizer",
            _service_url(summarizer_port, "/summarizer/brief"),
            {
                "facts": facts,
                "validation": validation,
                "aus_payload": aus_payload,
                "aus_mock": aus_mock,
                "decision": decision,
            },
        )

        if save_artifacts:
            artifacts_written["facts"] = _write_json(artifacts_root / "facts.json", facts)
            artifacts_written["validation"] = _write_json(artifacts_root / "val.json", validation)
            artifacts_written["aus"] = _write_json(artifacts_root / "aus.json", aus)
            artifacts_written["decision"] = _write_json(artifacts_root / "decision.json", decision)
            if isinstance(brief, str):
                brief_content = brief
            elif isinstance(brief, dict):
                content = brief.get("content")
                brief_content = content if isinstance(content, str) else json.dumps(brief, indent=2, sort_keys=True)
            else:
                brief_content = json.dumps(brief, indent=2, sort_keys=True)
            artifacts_written["brief"] = _write_text(artifacts_root / "brief.md", brief_content)

        if run_metrics:
            val_record: Optional[Mapping[str, Any]] = None
            if isinstance(validation, Mapping):
                val_record = validation
            elif isinstance(validation, list):
                val_record = next((item for item in validation if isinstance(item, Mapping)), None)

            decision_record: Optional[Mapping[str, Any]] = None
            if isinstance(decision, Mapping):
                decision_record = decision
            elif isinstance(decision, list):
                decision_record = next((item for item in decision if isinstance(item, Mapping)), None)

            if val_record is not None:
                metrics_values["aus_ready_rate"] = aus_ready_rate([val_record])
                metrics_values["touches_per_file"] = touches_per_file([val_record])
            else:
                logger.warning("Validation response missing mapping payload; KPI metrics skipped.")

            if decision_record is not None:
                metrics_values["adverse_action_specificity"] = adverse_action_specificity([decision_record])
            else:
                logger.warning("Compliance response missing mapping payload; specificity metric skipped.")

            if isinstance(facts, Mapping):
                metrics_values["extraction_f1"] = extraction_f1(facts, facts)
            else:
                logger.warning("Facts response missing mapping payload; F1 metric skipped.")

            if run_id:
                metric_payloads = {
                    name: value for name, value in metrics_values.items() if value is not None
                }
                for metric_name, metric_value in _iterate_metrics(metric_payloads):
                    payload = {
                        "run_id": run_id,
                        "key": metric_name,
                        "value": f"{metric_value:.4f}",
                    }
                    try:
                        _post_json(f"{lineage_base}/lineage/metric", payload)
                    except ServiceError as exc:
                        logger.error(f"Lineage metric '{metric_name}' error {exc}")

        if save_artifacts and run_id:
            for artifact_key, path in artifacts_written.items():
                payload = {
                    "run_id": run_id,
                    "key": artifact_key,
                    "path": _normalize_artifact_path(path),
                }
                try:
                    _post_json(f"{lineage_base}/lineage/artifact", payload)
                except ServiceError as exc:
                    logger.error(f"Lineage artifact '{artifact_key}' error {exc}")

    except ServiceError as exc:
        run_failed = True
        exit_exc = exc
        logger.error(str(exc))
        if run_id:
            try:
                _post_json(
                    f"{lineage_base}/lineage/metric",
                    {"run_id": run_id, "key": "status", "value": "error"},
                )
            except ServiceError as metric_exc:
                logger.error(f"Lineage status metric error {metric_exc}")
    except Exception as exc:  # pragma: no cover - defensive
        run_failed = True
        exit_exc = exc
        logger.exception(f"Unhandled exception: {exc}")
        if run_id:
            try:
                _post_json(
                    f"{lineage_base}/lineage/metric",
                    {"run_id": run_id, "key": "status", "value": "error"},
                )
            except ServiceError as metric_exc:
                logger.error(f"Lineage status metric error {metric_exc}")
    finally:
        if run_id:
            try:
                _post_json(f"{lineage_base}/lineage/end", {"run_id": run_id})
            except ServiceError as exc:
                logger.error(f"Lineage end error {exc}")

    if run_failed:
        if exit_exc:
            raise typer.Exit(1) from exit_exc
        raise typer.Exit(1)

    aus_ready_display = (
        f"{metrics_values['aus_ready_rate']:.2f}" if metrics_values["aus_ready_rate"] is not None else "n/a"
    )
    touches_display = (
        f"{metrics_values['touches_per_file']:.2f}" if metrics_values["touches_per_file"] is not None else "n/a"
    )
    adverse_display = (
        f"{metrics_values['adverse_action_specificity']:.2f}"
        if metrics_values["adverse_action_specificity"] is not None
        else "n/a"
    )
    f1_display = (
        f"{metrics_values['extraction_f1']:.2f}" if metrics_values["extraction_f1"] is not None else "n/a"
    )
    artifacts_display = f"{_normalize_artifact_path(artifacts_root)}/" if save_artifacts else "artifacts: disabled"

    print(
        f"{case_id} | AUS-ready: {aus_ready_display} | touches: {touches_display} | "
        f"adverse-spec: {adverse_display} | F1: {f1_display} | artifacts: {artifacts_display}"
    )


if __name__ == "__main__":
    app()
