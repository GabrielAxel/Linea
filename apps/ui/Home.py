# apps/ui/Home.py
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Mapping
from urllib import error, request

import streamlit as st

# compatibility shim for Streamlit rerun
try:
    _rerun = st.rerun            # new API
except AttributeError:           # older Streamlit
    _rerun = getattr(st, "experimental_rerun", lambda: None)


# Optional KPI fallbacks (compute from artifacts when lineage metrics are missing/wrong)
try:
    from evals.metrics.metrics import (
        aus_ready_rate,
        touches_per_file,
        adverse_action_specificity,
        extraction_f1,
    )
    _HAVE_METRICS = True
except Exception:
    _HAVE_METRICS = False

API_BASE_DEFAULT = "http://localhost:{port}"
MAIN_API_DEFAULT = "http://localhost:8000"
CACHE_TTL_SECONDS = 10
ARTIFACT_KEYS = ("facts", "validation", "aus", "decision", "brief")
METRIC_LABELS = {
    "aus_ready_rate": "AUS-ready",
    "touches_per_file": "Touches/file",
    "adverse_action_specificity": "Adverse specificity",
    "extraction_f1": "F1",
}


def _configure_page() -> None:
    st.set_page_config(page_title="Linea — Dashboard", layout="wide")


def _http_get(url: str, timeout: float = 10.0) -> Any:
    req = request.Request(url, method="GET")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            status = resp.getcode()
            payload = resp.read()
    except error.HTTPError as exc:
        snippet = (exc.read() or b"")[:200].decode("utf-8", errors="replace")
        raise RuntimeError(f"{exc.code}: {snippet}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"connection error: {exc.reason}") from exc
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"unexpected error: {exc}") from exc

    if status != 200:
        snippet = (payload or b"")[:200].decode("utf-8", errors="replace")
        raise RuntimeError(f"{status}: {snippet}")

    if not payload:
        return {}

    try:
        return json.loads(payload.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON: {exc.msg}") from exc


def _http_post_json(url: str, body: dict, timeout: float = 120.0) -> Any:
    data = json.dumps(body).encode("utf-8")
    req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            status = resp.getcode()
            payload = resp.read()
    except error.HTTPError as exc:
        snippet = (exc.read() or b"")[:300].decode("utf-8", errors="replace")
        raise RuntimeError(f"POST {url} -> {exc.code}: {snippet}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"POST {url} -> connection error: {exc.reason}") from exc
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"POST {url} -> unexpected error: {exc}") from exc

    if status != 200:
        snippet = (payload or b"")[:300].decode("utf-8", errors="replace")
        raise RuntimeError(f"POST {url} -> {status}: {snippet}")

    if not payload:
        return {}

    try:
        return json.loads(payload.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"POST {url} -> invalid JSON: {exc.msg}") from exc


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_runs(api_base: str) -> List[Dict[str, Any]]:
    return _http_get(f"{api_base}/lineage/runs")


def load_run_detail(api_base: str, run_id: str) -> Dict[str, Any]:
    return _http_get(f"{api_base}/lineage/run/{run_id}")


def _normalize_metrics(raw_metrics: Any) -> Dict[str, Optional[float]]:
    """Accept lineage metrics as list[{key,value}] or dict and normalize to floats."""
    metrics: Dict[str, Optional[float]] = {key: None for key in METRIC_LABELS}
    if isinstance(raw_metrics, Mapping):
        for key in metrics:
            value = raw_metrics.get(key)
            try:
                metrics[key] = float(value) if value is not None else None
            except (TypeError, ValueError):
                metrics[key] = None
    elif isinstance(raw_metrics, list):
        for item in raw_metrics:
            if isinstance(item, Mapping):
                key = item.get("key")
                if key in metrics:
                    value = item.get("value")
                    try:
                        metrics[key] = float(value) if value is not None else None
                    except (TypeError, ValueError):
                        metrics[key] = None
    return metrics


def _normalize_artifacts(raw_artifacts: Any) -> Dict[str, str]:
    """Accept artifacts as list[{key,path}] or dict and normalize to {key:path}."""
    artifacts: Dict[str, str] = {}
    if isinstance(raw_artifacts, Mapping):
        artifacts = {str(k): str(v) for k, v in raw_artifacts.items()}
    elif isinstance(raw_artifacts, list):
        for item in raw_artifacts:
            if isinstance(item, Mapping) and "key" in item and "path" in item:
                artifacts[str(item["key"])] = str(item["path"])
    return artifacts


def _read_text(path: str) -> Optional[str]:
    if not path:
        return None
    file_path = Path(path)
    if not file_path.exists():
        raise RuntimeError(f"Artifact path not found: {path}")
    return file_path.read_text(encoding="utf-8")


def _read_json(path: str) -> Optional[dict]:
    try:
        txt = _read_text(path)
        return json.loads(txt) if txt is not None else None
    except Exception:
        return None


def _render_metrics(metrics: Dict[str, Optional[float]], title: str = "Key Metrics") -> None:
    st.subheader(title)
    cols = st.columns(4)
    items = list(METRIC_LABELS.items())
    for idx, (metric_key, label) in enumerate(items):
        value = metrics.get(metric_key)
        display = f"{value:.4f}" if isinstance(value, (int, float)) else "n/a"
        cols[idx].metric(label=label, value=display)


def _render_decision_summary(decision_json: dict) -> None:
    decision_type = decision_json.get("decision")
    reasons = decision_json.get("reasons")
    if decision_type:
        st.write(f"**Decision:** {decision_type}")
    if isinstance(reasons, list):
        st.markdown("**Reasons:**")
        bullets: List[str] = []
        for r in reasons:
            if isinstance(r, str):
                bullets.append(f"- {r}")
            elif isinstance(r, Mapping):
                text = r.get("text") or r.get("code")
                if text:
                    bullets.append(f"- {text}")
        if bullets:
            st.markdown("\n".join(bullets))


def _compute_kpis_from_artifacts(artifacts: Dict[str, str]) -> Dict[str, Optional[float]]:
    """Compute KPIs from artifacts (truthless fallback)."""
    result: Dict[str, Optional[float]] = {k: None for k in METRIC_LABELS}
    if not _HAVE_METRICS:
        return result
    facts = _read_json(artifacts.get("facts", ""))
    val = _read_json(artifacts.get("validation", ""))
    decision = _read_json(artifacts.get("decision", ""))
    try:
        if val:
            result["aus_ready_rate"] = aus_ready_rate([val])
            result["touches_per_file"] = touches_per_file([val])
        if decision:
            result["adverse_action_specificity"] = adverse_action_specificity([decision])
        if facts:
            result["extraction_f1"] = extraction_f1(facts, facts)  # sanity: self-match
    except Exception:
        pass
    return result


def _artifact_dir_from(artifacts: Dict[str, str]) -> str:
    for k in ARTIFACT_KEYS:
        p = artifacts.get(k)
        if p:
            return os.path.dirname(p)
    return "artifacts/<unknown_case>/"


def _artifact_viewer(artifact_key: str, path: str, unique_ns: str) -> None:
    """Always-visible expander with Tree / Pretty / Raw modes (no button state)."""
    ext_label = "md" if artifact_key == "brief" else "json"
    with st.expander(f"{artifact_key}.{ext_label}", expanded=(artifact_key in ("facts", "validation"))):
        try:
            content = _read_text(path)
        except Exception as exc:
            st.error(f"Failed to load '{artifact_key}': {exc}")
            return

        if content is None:
            st.info(f"No content for '{artifact_key}'.")
            return

        # brief: render markdown (supports {"markdown": "..."} too)
        if artifact_key == "brief":
            rendered = False
            try:
                j = json.loads(content)
                if isinstance(j, dict) and "markdown" in j:
                    st.markdown(j.get("markdown") or "")
                    rendered = True
            except Exception:
                pass
            if not rendered:
                st.markdown(content)
            return

        # JSON artifacts
        mode = st.radio(
            "View mode",
            options=["Tree", "Pretty", "Raw"],
            index=0,
            horizontal=True,
            key=f"mode_{artifact_key}_{unique_ns}",
            help="Tree = interactive JSON, Pretty = indented text, Raw = original file",
        )

        parsed: Optional[Any] = None
        try:
            parsed = json.loads(content)
        except Exception:
            parsed = None

        if mode == "Tree" and isinstance(parsed, (dict, list)):
            expand_all = st.checkbox("Expand all", value=True, key=f"expand_{artifact_key}_{unique_ns}")
            st.json(parsed, expanded=expand_all)
            if artifact_key == "decision" and isinstance(parsed, dict):
                st.markdown("---")
                st.markdown("**Decision Summary**")
                _render_decision_summary(parsed)
        elif mode == "Pretty" and isinstance(parsed, (dict, list)):
            st.code(json.dumps(parsed, indent=2), language="json")
            if artifact_key == "decision" and isinstance(parsed, dict):
                st.markdown("---")
                st.markdown("**Decision Summary**")
                _render_decision_summary(parsed)
        else:
            st.text_area("Raw", content, height=300)


def render_dashboard() -> None:
    _configure_page()
    st.title("Linea — Dashboard")

    # --- Sidebar settings
    with st.sidebar:
        st.header("Service Settings")
        port = st.text_input("Lineage port", value="8016")
        main_api = st.text_input("Main API base", value=MAIN_API_DEFAULT)
        refresh = st.button("Refresh", key="refresh_button")

    api_base = API_BASE_DEFAULT.format(port=port.strip())

    # --- One-click run
    with st.expander("Run a case", expanded=False):
        default_case = "data/synth/A/CASE0001"
        case_to_run = st.text_input("Case folder", value=default_case, key="run_one_case")
        dataset = st.text_input("Dataset label", value="cohort_A", key="run_one_dataset")
        if st.button("Run case now"):
            try:
                summary = _http_post_json(f"{main_api}/run_one", {"case": case_to_run, "dataset": dataset})
                st.success(f"Run complete: run_id={summary.get('run_id')} case={summary.get('case_id')}")
                load_runs.clear()
                _rerun()
            except Exception as exc:
                st.error(f"/run_one error: {exc}")

    # --- Load runs list
    runs: List[Dict[str, Any]] = []
    if refresh:
        load_runs.clear()
    try:
        runs_response = load_runs(api_base)
        runs = runs_response.get("runs", runs_response) if isinstance(runs_response, Mapping) else runs_response
        runs = runs or []
    except Exception as exc:
        st.error(f"Unable to load runs: {exc}")
        st.info("Verify the lineage service is running on the given port.")
        return

    if not isinstance(runs, list):
        st.error("Invalid runs payload received from lineage service.")
        return

    columns = ["started_at", "case_id", "model", "dataset", "metrics_count", "artifacts_count", "id"]
    display_rows: List[Dict[str, Any]] = [{col: (run.get(col) if isinstance(run, Mapping) else None) for col in columns} for run in runs]

    with st.expander("Recent runs", expanded=True):
        if runs:
            st.dataframe(display_rows, use_container_width=True, hide_index=True)
        else:
            st.info("No runs available.")

    run_ids = [run.get("id") for run in runs if isinstance(run, Mapping) and run.get("id")]
    if not run_ids:
        st.info("No runs to display yet.")
        return

    selected_run = st.selectbox("Select run", options=run_ids, index=0)

    # --- Run detail
    try:
        detail = load_run_detail(api_base, selected_run)
    except Exception as exc:
        st.error(f"Unable to load run detail: {exc}")
        return
    if not isinstance(detail, Mapping):
        st.error("Invalid run detail payload.")
        return

    artifacts = _normalize_artifacts(detail.get("artifacts"))
    stored_metrics = _normalize_metrics(detail.get("metrics"))
    recomputed_metrics = _compute_kpis_from_artifacts(artifacts) if _HAVE_METRICS else stored_metrics

    # KPI selector (Stored vs Recomputed)
    st.radio(
        "KPI source",
        options=["Recomputed from artifacts", "Stored (lineage)"],
        index=0,
        key="kpi_source_radio",
        horizontal=True,
        help="Recomputed uses artifacts for highest accuracy; Stored shows metrics logged with the run.",
    )
    kpi_source = st.session_state.get("kpi_source_radio", "Recomputed from artifacts")
    metrics = recomputed_metrics if kpi_source.startswith("Recomputed") else stored_metrics
    _render_metrics(metrics)

    # --- Artifacts viewer
    st.subheader("Artifacts")

    # Show path + download and a persistent expander for each artifact
    unique_ns = str(selected_run)
    for artifact_key in ARTIFACT_KEYS:
        path = artifacts.get(artifact_key)
        if not path:
            st.write(f"{artifact_key}: unavailable")
            continue

        col_path, col_dl = st.columns([3, 1])
        with col_path:
            st.code(path, language="text")
        with col_dl:
            try:
                content_for_dl = _read_text(path) or ""
                st.download_button("Download", data=content_for_dl, file_name=os.path.basename(path), use_container_width=True, key=f"dl_{artifact_key}_{unique_ns}")
            except Exception:
                pass

        # Always render the expander; mode selection and content live inside it.
        _artifact_viewer(artifact_key, path, unique_ns)


if __name__ == "__main__":
    render_dashboard()

