"""Compliance guardian that issues Reg-B style reasons with audit trace.

The service aligns AUS-like decisions with policy guardrails, ensuring the loan
facts and validation outcomes translate into specific, numeric adverse-action
reasons without leaking PII.

Example:
    uvicorn services.compliance.main:app --port 8014 --reload
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml
from fastapi import FastAPI
from loguru import logger
from pydantic import BaseModel

from services.lineage.schemas import Decision, LoanFacts, ValidationCheck, ValidationResult

app = FastAPI(title="Compliance Guardian")

REASONS_DEFAULT = {
    "LOW_FICO": "Your credit score ({fico:.0f}) is below the minimum required.",
    "DTI_EXCESS": "Your debt-to-income ratio ({dti:.2f}) exceeds the allowable limit ({required_dti_limit:.2f}).",
    "LTV_EXCESS": "Your loan-to-value ratio ({ltv:.2f}) is above the permitted maximum ({required_ltv_limit:.2f}).",
    "INSUFFICIENT_RESERVES": "Your verified reserves ({reserves_months:.1f} months) are below the required {required_reserves_months} months.",
    "INSUFFICIENT_INCOME": "Your documented monthly income ({income_monthly:.2f}) is below the required {income_required:.2f} for this loan.",
    "REQ_VOE": "Recent verification of employment is required (last 30 days).",
    "REQ_BANK60": "A recent 60-day bank statement is required to verify funds.",
    "ADVISORY_WARNINGS": "Non-blocking validation items remain: {warnings}. Provide documentation within 48 hours.",
}

GUARDRAILS_DEFAULT = {
    "language": {
        "banned_phrases": ["algorithm decided", "ai says"],
        "field_anchors": ["fico", "dti", "ltv", "income", "reserves", "months", "loan"],
    },
    "privacy": {
        "pii_redact": ["ssn", "account_number"],
    },
}


class ComplianceRequest(BaseModel):
    facts: LoanFacts
    validation: ValidationResult
    aus_mock: Optional[Dict[str, object]] = None


def _load_yaml_or_default(path: Path, default: Dict[str, object]) -> Dict[str, object]:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if not isinstance(data, dict):
            logger.warning("Policy file %s contained non-mapping payload; using defaults.", path)
            return default
        merged = default.copy()
        merged.update(data)
        return merged
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Failed to load policy file %s: %s; using defaults.", path, exc)
        return default


def _safe_float(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    try:
        cleaned = str(value).strip().replace(",", "")
        if not cleaned:
            return default
        return float(cleaned)
    except (ValueError, TypeError):
        return default


def _monthly_income(facts: LoanFacts) -> float:
    total = 0.0
    for entry in facts.incomes or []:
        monthly = _safe_float(entry.get("monthly_income"))
        if monthly > 0:
            total += monthly
        else:
            annual = _safe_float(entry.get("annual_income"))
            if annual > 0:
                total += annual / 12.0
    return round(total, 2)


def _liquid_assets(facts: LoanFacts) -> float:
    return round(sum(_safe_float(asset.get("avg_balance")) for asset in facts.assets or []), 2)


def _reserves(liquid_assets: float, purchase_price: float) -> float:
    piti = max(purchase_price * 0.006, 1.0)
    return round(liquid_assets / piti, 2)


def _compute_metrics(facts: LoanFacts) -> Dict[str, float]:
    product = facts.product or {}
    property_info = facts.property or {}
    loan_amount = _safe_float(product.get("loan_amount"))
    purchase_price = _safe_float(property_info.get("purchase_price"))
    income = _monthly_income(facts)
    liquid = _liquid_assets(facts)
    reserves = _reserves(liquid, purchase_price)
    income_required = 0.0
    piti = purchase_price * 0.006
    if piti > 0:
        income_required = round(piti / 0.43, 2)

    metrics = {
        "fico": _safe_float(product.get("fico")),
        "dti": round(_safe_float(product.get("dti")), 4),
        "ltv": round(_safe_float(product.get("ltv")), 4),
        "loan_amount": loan_amount,
        "purchase_price": purchase_price,
        "income_monthly": income,
        "income_required": income_required,
        "reserves_months": reserves,
        "liquid_assets": liquid,
        "required_dti_limit": 0.43,
        "required_ltv_limit": 0.80,
        "required_reserves_months": 2.0,
    }
    return metrics


def _determine_reason_codes(metrics: Dict[str, float]) -> List[str]:
    reasons: List[str] = []
    if metrics["fico"] < 680:
        reasons.append("LOW_FICO")
    if metrics["dti"] > 0.43:
        reasons.append("DTI_EXCESS")
    if metrics["ltv"] > 0.80:
        reasons.append("LTV_EXCESS")
    if metrics["reserves_months"] < 2.0:
        reasons.append("INSUFFICIENT_RESERVES")
    if metrics["income_monthly"] < metrics["income_required"] and metrics["income_required"] > 0:
        reasons.append("INSUFFICIENT_INCOME")
    return reasons


def _derive_decision(metrics: Dict[str, float]) -> Tuple[str, List[str]]:
    reasons = _determine_reason_codes(metrics)
    decision = "approve"
    if reasons:
        if reasons == ["LTV_EXCESS"] and 0.80 < metrics["ltv"] <= 0.89 and metrics["fico"] >= 680 and metrics["dti"] <= 0.43 and metrics["reserves_months"] >= 2.0:
            decision = "counteroffer"
        else:
            decision = "deny"
    return decision, reasons


def _reason_text(code: str, template: str, metrics: Dict[str, float]) -> str:
    try:
        return template.format(**metrics)
    except KeyError as exc:
        logger.warning("Missing template variable %s for code %s", exc, code)
        return template


def _ensure_specificity(text: str, metrics: Dict[str, float], guardrails: Dict[str, object]) -> str:
    language = guardrails.get("language", {})
    anchors = [a.lower() for a in language.get("field_anchors", [])]
    has_digit = any(ch.isdigit() for ch in text)
    has_anchor = any(anchor in text.lower() for anchor in anchors) if anchors else True
    if not has_digit:
        text = f"{text} Numeric reference: FICO {metrics['fico']:.0f}."
    if not has_anchor:
        text = f"{text} (DTI metric {metrics['dti']:.2f})"
    return text


def _apply_language_guardrails(text: str, guardrails: Dict[str, object]) -> str:
    language = guardrails.get("language", {})
    banned = language.get("banned_phrases", [])
    for phrase in banned:
        pattern = re.compile(re.escape(phrase), re.IGNORECASE)
        text = pattern.sub("this determination", text)
    return text


def _apply_privacy_guardrails(text: str, guardrails: Dict[str, object]) -> str:
    privacy = guardrails.get("privacy", {})
    pii_patterns = privacy.get("pii_redact", [])
    for keyword in pii_patterns:
        regex = re.compile(rf"({re.escape(keyword)}[^0-9]*)(\d+)", re.IGNORECASE)
        text = regex.sub(lambda m: f"{m.group(1)}{'*' * len(m.group(2))}", text)
    return text


def _apply_guardrails(reasons: List[Dict[str, str]], guardrails: Dict[str, object], metrics: Dict[str, float]) -> List[Dict[str, str]]:
    adjusted: List[Dict[str, str]] = []
    for reason in reasons:
        text = reason["text"]
        text = _ensure_specificity(text, metrics, guardrails)
        text = _apply_language_guardrails(text, guardrails)
        text = _apply_privacy_guardrails(text, guardrails)
        adjusted.append({"code": reason["code"], "text": text})
    return adjusted


def _reason_list_from_codes(codes: Sequence[str], metrics: Dict[str, float], reasons_map: Dict[str, str]) -> List[Dict[str, str]]:
    reasons: List[Dict[str, str]] = []
    for code in codes:
        template = reasons_map.get(code, REASONS_DEFAULT.get(code, code))
        text = _reason_text(code, template, metrics)
        reasons.append({"code": code, "text": text})
    return reasons


def _validation_warnings(validation: ValidationResult) -> List[str]:
    warnings = []
    for check in validation.checks:
        if check.code.startswith("XDOC") and not check.pass_:
            warnings.append(check.code)
    return warnings


def _decision_from_request(request: ComplianceRequest, reasons_map: Dict[str, str], guardrails: Dict[str, object]) -> Decision:
    metrics = _compute_metrics(request.facts)
    trace = [
        {
            "step": "compute_metrics",
            "evidence": f"fico={metrics['fico']:.0f},dti={metrics['dti']:.2f},ltv={metrics['ltv']:.2f},reserves={metrics['reserves_months']:.2f}",
        }
    ]

    if request.aus_mock:
        mock_decision = str(request.aus_mock.get("decision", "")).lower()
        decision = mock_decision if mock_decision in {"approve", "deny", "counteroffer"} else "approve"
        mock_reasons = request.aus_mock.get("reasons", []) or []
        codes = [str(code) for code in mock_reasons]
        if not codes:
            _, codes = _derive_decision(metrics)
        trace.append({"step": "aus_mock", "evidence": f"decision={decision},codes={','.join(codes)}"})
    else:
        decision, codes = _derive_decision(metrics)
        trace.append({"step": "policy_decision", "evidence": f"decision={decision},codes={','.join(codes)}"})

    warnings = _validation_warnings(request.validation)
    if warnings:
        trace.append({"step": "validation", "evidence": ",".join(warnings)})

    reasons = _reason_list_from_codes(codes, metrics, reasons_map)

    if decision == "approve" and warnings:
        template = reasons_map.get("ADVISORY_WARNINGS", REASONS_DEFAULT["ADVISORY_WARNINGS"])
        reasons.append(
            {
                "code": "ADVISORY_WARNINGS",
                "text": template.format(warnings=", ".join(warnings), **metrics),
            }
        )

    reasons = _apply_guardrails(reasons, guardrails, metrics)

    trace.append({"step": "finalize", "evidence": f"reasons={','.join(reason['code'] for reason in reasons)}"})

    decision_obj = Decision(
        loan_id=request.facts.loan_id,
        decision=decision,  # type: ignore[arg-type]
        reasons=reasons,
        trace=trace,
    )
    return decision_obj


@app.post("/compliance/explain")
async def compliance_explain(request: ComplianceRequest) -> Decision:
    policy_dir = Path("data/policy")
    reasons_map = _load_yaml_or_default(policy_dir / "reasons_map.yml", REASONS_DEFAULT)
    guardrails = _load_yaml_or_default(policy_dir / "guardrails.yml", GUARDRAILS_DEFAULT)
    decision = _decision_from_request(request, reasons_map, guardrails)
    logger.info(
        "compliance decision | loan_id={loan_id} decision={decision} reasons={codes}",
        loan_id=decision.loan_id,
        decision=decision.decision,
        codes=",".join(reason["code"] for reason in decision.reasons),
    )
    return decision


def _load_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _main_cli() -> None:
    parser = argparse.ArgumentParser(description="Generate compliance decision given LoanFacts and ValidationResult.")
    parser.add_argument("--facts", required=True, help="Path to LoanFacts JSON.")
    parser.add_argument("--validation", required=True, help="Path to ValidationResult JSON.")
    parser.add_argument("--aus", help="Optional path to AUS mock JSON.")
    args = parser.parse_args()

    facts = LoanFacts.model_validate(_load_json(Path(args.facts).expanduser()))
    validation = ValidationResult.model_validate(_load_json(Path(args.validation).expanduser()))
    aus_mock = None
    if args.aus:
        aus_mock = _load_json(Path(args.aus).expanduser())

    request = ComplianceRequest(facts=facts, validation=validation, aus_mock=aus_mock)
    policy_dir = Path("data/policy")
    reasons_map = _load_yaml_or_default(policy_dir / "reasons_map.yml", REASONS_DEFAULT)
    guardrails = _load_yaml_or_default(policy_dir / "guardrails.yml", GUARDRAILS_DEFAULT)
    decision = _decision_from_request(request, reasons_map, guardrails)

    output_path = Path(args.facts).with_name("decision.json")
    output_path.write_text(decision.model_dump_json(indent=2), encoding="utf-8")

    logger.info(
        "compliance summary | loan_id={loan_id} decision={decision} reasons={codes} output={output}",
        loan_id=decision.loan_id,
        decision=decision.decision,
        codes=",".join(reason["code"] for reason in decision.reasons),
        output=output_path,
    )


if __name__ == "__main__":
    _main_cli()
