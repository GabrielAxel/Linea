# evals/metrics/metrics.py
"""Evaluation KPIs for intake→decision pipeline."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Mapping

# ---- Constants ----------------------------------------------------------------

# Blockers for AUS-ready
BLOCKER_PREFIXES: Tuple[str, ...] = ("REQ-", "RANGE-")

# Numeric detection: integers, decimals, or percentages
NUMERIC_PATTERN = re.compile(r"(?:\d+(?:\.\d+)?%?)")

# Canonical anchors we count as "field anchors"
FIELD_ANCHORS: set[str] = {"DTI", "LTV", "FICO", "months", "income", "reserves"}

# Natural-language phrases that should count as anchors (mapped to canonical)
ANCHOR_SYNONYMS: Dict[str, str] = {
    "loan-to-value": "LTV",
    "loan to value": "LTV",
    "ltv": "LTV",
    "debt-to-income": "DTI",
    "debt to income": "DTI",
    "dti": "DTI",
    "fico": "FICO",
    "credit score": "FICO",
    "reserves": "reserves",
    "months": "months",
    "income": "income",
}

# ---- Metrics ------------------------------------------------------------------


def aus_ready_rate(validation_results: List[Dict[str, Any]]) -> float:
    """Fraction of files with no 'blocker' failures (0..1).

    Blockers are checks whose code starts with 'REQ-' or 'RANGE-' and have pass==False.

    Example:
        >>> aus_ready_rate([{"checks": [{"code": "REQ-X", "pass": True}]}])
        1.0
    """
    if not validation_results:
        return 0.0
    total = len(validation_results)
    ready = 0
    for result in validation_results:
        checks = result.get("checks")
        checks = checks if isinstance(checks, list) else []
        has_blocker = False
        for check in checks:
            if not isinstance(check, dict):
                continue
            code = str(check.get("code", ""))
            passed = bool(check.get("pass"))
            if any(code.startswith(prefix) for prefix in BLOCKER_PREFIXES) and not passed:
                has_blocker = True
                break
        if not has_blocker:
            ready += 1
    return ready / total if total else 0.0


def touches_per_file(validation_results: List[Dict[str, Any]]) -> float:
    """Average count of 'conditions' per file (proxy for underwriter touches).

    Example:
        >>> touches_per_file([{"conditions": ["A", "B"]}, {"conditions": []}])
        1.0
    """
    if not validation_results:
        return 0.0
    total_conditions = 0
    for result in validation_results:
        conditions = result.get("conditions")
        total_conditions += len(conditions) if isinstance(conditions, list) else 0
    return total_conditions / len(validation_results)


def time_to_brief_s(timestamps: List[Dict[str, Any]]) -> float:
    """Average seconds from intake start to brief ready (ignore bad/missing pairs).

    Example:
        >>> time_to_brief_s([{"intake_start": "2024-05-01T12:00:00Z", "brief_ready": "2024-05-01T12:05:00Z"}])
        300.0
    """
    if not timestamps:
        return 0.0
    total = 0.0
    count = 0
    for rec in timestamps:
        start = _parse_iso8601(rec.get("intake_start"))
        end = _parse_iso8601(rec.get("brief_ready"))
        if start is None or end is None:
            continue
        delta = (end - start).total_seconds()
        if delta < 0:
            continue
        total += delta
        count += 1
    return total / count if count else 0.0


def _has_anchor(text: str, code: Optional[str] = None) -> bool:
    """Return True if the reason text (or code) contains a recognized anchor.

    We accept natural-language phrases (e.g., 'loan-to-value', 'debt-to-income'),
    literal tokens (LTV/DTI/FICO), or—if text is ambiguous—the reason *code*
    containing those tokens (e.g., LTV_EXCESS).
    """
    lower = text.lower()
    # phrase-based matches
    for phrase in ANCHOR_SYNONYMS.keys():
        if phrase in lower:
            return True
    # literal tokens in ALL CAPS
    upper = text.upper()
    if any(tok in upper for tok in ("LTV", "DTI", "FICO")):
        return True
    # fallback to the reason code, e.g., LTV_EXCESS, DTI_EXCESS
    if isinstance(code, str) and any(tok in code.upper() for tok in ("LTV", "DTI", "FICO")):
        return True
    return False


def adverse_action_specificity(decisions: List[Dict[str, Any]]) -> float:
    """Share of adverse decisions (deny/counteroffer) whose reasons include
    BOTH a number and a field anchor (DTI/LTV/FICO/months/income/reserves).

    Reasons can be a list of strings or a list of dicts with {'text','code'}.

    Example:
        >>> adverse_action_specificity([{"decision":"deny","reasons":[{"code":"LTV_EXCESS","text":"loan-to-value 0.81 > 0.80"}]}])
        1.0
    """
    applicable = 0
    score = 0
    for dec in decisions or []:
        dtype = str(dec.get("decision", "")).lower()
        if dtype not in {"deny", "counteroffer"}:
            continue
        applicable += 1
        reasons = dec.get("reasons") or []
        matched = False
        for r in reasons:
            # normalize to (text, code)
            if isinstance(r, str):
                text, code = r, None
            elif isinstance(r, Mapping):
                text = (r.get("text") or r.get("code") or "").strip()
                code = r.get("code")
            else:
                continue

            if not text:
                continue

            has_num = bool(NUMERIC_PATTERN.search(text))
            if has_num and _has_anchor(text, code):
                matched = True
                break

        if matched:
            score += 1

    if applicable == 0:
        return 1.0
    return score / applicable


# ---- Extraction F1 ------------------------------------------------------------

DEFAULT_FIELDS: List[str] = [
    "product.fico",
    "product.dti",
    "product.ltv",
    "incomes[0].monthly_income",
    "assets[0].avg_balance",
]

DEFAULT_TOL: Dict[str, float] = {
    "product.fico": 1.0,                  # absolute points
    "product.dti": 0.01,                  # 1% relative
    "product.ltv": 0.01,                  # 1% relative
    "incomes[0].monthly_income": 0.03,    # 3% relative
    "assets[0].avg_balance": 0.10,        # 10% relative
}


def extraction_f1(
    facts: Dict[str, Any],
    truth: Dict[str, Any],
    fields: Optional[List[str]] = None,
    tol: Optional[Dict[str, float]] = None,
) -> float:
    """Macro-F1 over numeric fields with tolerance.

    F1 here equals the fraction of fields that 'match' within tolerance,
    because precision=recall=(matches/fields) for this deterministic set.

    Example:
        >>> extraction_f1({"product":{"fico":720}}, {"product":{"fico":721}})
        1.0
    """
    if not facts or not truth:
        return 0.0
    fields_to_check = list(fields) if fields else list(DEFAULT_FIELDS)
    tolerances = dict(DEFAULT_TOL)
    if tol:
        tolerances.update(tol)
    matches = 0
    total = 0
    for field in fields_to_check:
        pred = _get(facts, field)
        exp = _get(truth, field)
        total += 1
        if pred is None or exp is None:
            continue
        try:
            pval = float(pred)
            eval_ = float(exp)
        except (TypeError, ValueError):
            continue
        if field == "product.fico":
            if abs(pval - eval_) <= tolerances.get(field, 0.0):
                matches += 1
        else:
            if math.isclose(eval_, 0.0, abs_tol=1e-12):
                if abs(pval) <= tolerances.get(field, 0.0):
                    matches += 1
            else:
                pct = _pct_delta(pval, eval_)
                if pct is not None and pct <= tolerances.get(field, 0.0):
                    matches += 1
    return matches / total if total else 0.0


# ---- Helpers ------------------------------------------------------------------


def _get(data: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Navigate dictionaries using dotted paths with list indices.

    Example:
        >>> _get({"a": {"b": [1, 2]}}, "a.b[1]")
        2
    """
    current: Any = data
    for part in dotted.split("."):
        if isinstance(current, dict):
            key, idx = _split_index(part)
            current = current.get(key, default)
            if idx is not None:
                if isinstance(current, list) and 0 <= idx < len(current):
                    current = current[idx]
                else:
                    return default
        elif isinstance(current, list):
            key, idx = _split_index(part)
            if key:
                return default
            if idx is not None and 0 <= idx < len(current):
                current = current[idx]
            else:
                return default
        else:
            return default
    return current


def _split_index(part: str) -> Tuple[str, Optional[int]]:
    if "[" in part and part.endswith("]"):
        name, idx = part[:-1].split("[", 1)
        try:
            return name, int(idx)
        except ValueError:
            return name, None
    return part, None


def _pct_delta(a: float, b: float) -> Optional[float]:
    """Return |a-b|/|b| if denominator non-zero, otherwise None."""
    denom = abs(b)
    if denom == 0:
        return None
    return abs(a - b) / denom


def _parse_iso8601(raw: Any) -> Optional[datetime]:
    """Parse ISO-8601 timestamps (supports trailing 'Z') into aware UTC datetimes."""
    if not isinstance(raw, str) or not raw:
        return None
    try:
        s = raw
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


# ---- Demo runner --------------------------------------------------------------

if __name__ == "__main__":
    base = Path(".")
    try:
        facts_path = base / "facts.json"
        truth_path = base / "truth.json"
        val_path = base / "val.json"
        decision_path = base / "decision.json"
        timestamps_path = base / "timestamps.json"

        facts_data = json.loads(facts_path.read_text()) if facts_path.exists() else None
        truth_data = json.loads(truth_path.read_text()) if truth_path.exists() else facts_data
        val_data = json.loads(val_path.read_text()) if val_path.exists() else None
        decision_data = json.loads(decision_path.read_text()) if decision_path.exists() else None
        timestamps_data = json.loads(timestamps_path.read_text()) if timestamps_path.exists() else None

        aus_input = [val_data] if isinstance(val_data, dict) else (val_data or [])
        aus_rate = aus_ready_rate(aus_input)
        touches = touches_per_file(aus_input)

        adverse_input = [decision_data] if isinstance(decision_data, dict) else (decision_data or [])
        adverse = adverse_action_specificity(adverse_input)

        if isinstance(facts_data, dict) and isinstance(truth_data, dict):
            f1 = extraction_f1(facts_data, truth_data)
        else:
            f1 = float("nan")

        time_input = timestamps_data if isinstance(timestamps_data, list) else []
        time_metric = time_to_brief_s(time_input)

        print(f"AUS ready rate: {aus_rate:.2f}")
        print(f"Touches per file: {touches:.2f}")
        print(f"Adverse action specificity: {adverse:.2f}")
        if math.isnan(f1):
            print("Extraction F1: n/a")
        else:
            print(f"Extraction F1: {f1:.2f}")
        print(f"Time to brief (s): {time_metric:.2f}")
    except Exception as exc:  # demo convenience
        print(f"Demo failed: {exc}")

