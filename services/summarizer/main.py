"""Summarizer service producing an executive underwriter brief with numeric anchors.

Sections highlight program/decision context, income and asset corroboration,
collateral metrics, required conditions, and adverse-action language within
regulatory guardrails, all in under 300 words.

Example:
    uvicorn services.summarizer.main:app --port 8015 --reload
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from fastapi import FastAPI
from jinja2 import Environment, Template
from loguru import logger
from pydantic import BaseModel

from services.lineage.schemas import AUSPayload, Brief, Decision, LoanFacts, ValidationResult

app = FastAPI(title="Summarizer")


def fmt_money(x: float | int | None) -> str:
    try:
        return f"${float(x):,.2f}"
    except Exception:
        return "$0.00"


def fmt_ratio(x: float | int | None, decimals: int = 2) -> str:
    try:
        return f"{float(x):.{decimals}f}"
    except Exception:
        return "0.00"


def pct(x: float | int | None, decimals: int = 1) -> str:
    try:
        return f"{100.0 * float(x):.{decimals}f}%"
    except Exception:
        return "0.0%"


def months1(x: float | int | None) -> str:
    try:
        v = float(x)
        return f"{v:.1f}"
    except Exception:
        return "0.0"


env = Environment(trim_blocks=True, lstrip_blocks=True)
env.filters["money"] = fmt_money
env.filters["fmt_ratio"] = fmt_ratio
env.filters["ratio"] = fmt_ratio
env.filters["pct"] = pct
env.filters["months1"] = months1

BRIEF_TEMPLATE = env.from_string(
    """
# Underwriter Brief — {{ loan_id }}

## Summary
- Program: **{{ program }}** · Decision: **{{ decision|upper }}**
- Key metrics: FICO {{ metrics.fico }}, DTI {{ metrics.dti|ratio }}, LTV {{ metrics.ltv|ratio }}, Reserves {{ metrics.reserves_months|months1 }} mo

## Income
- Monthly base: {{ metrics.income_monthly|money }}
{% if ocr.income_ocr is not none -%}
- OCR corroboration: {{ ocr.income_ocr|money }} (Δ {{ delta_income|pct }})
{%- endif %}

## Assets
- Liquid: {{ assets_liquid|money }} · Reserves: {{ metrics.reserves_months|months1 }} mo
{% if ocr.assets_ocr is not none -%}
- Bank OCR corroboration: {{ ocr.assets_ocr|money }} (Δ {{ delta_assets|pct }})
{%- endif %}

## Collateral
- State: {{ metrics.state }} · Purchase Price: {{ metrics.price|money }} · LTV {{ metrics.ltv|ratio }}

## Flags & Conditions to Clear
{% if conditions -%}
{% for c in conditions -%}
- [{{ c.severity|upper }}] {{ c.code }} — {{ c.label }}
{% endfor -%}
{%- else -%}
- None
{%- endif %}

{% if adverse_reasons -%}
## Adverse Action / Advisory
{% for r in adverse_reasons -%}
- ({{ r.code }}) {{ r.text }}
{% endfor -%}
{%- endif %}

## Evidence
{% for p in evidence -%}
- {{ p.source_file }}:p{{ p.page }}
{% endfor -%}
"""
)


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


@dataclass
class Metrics:
    fico: float
    dti: float
    ltv: float
    reserves_months: float
    income_monthly: float
    income_required: float
    purchase_price: float
    liquid_assets: float
    state: str
    required_dti_limit: float = 0.43
    required_ltv_limit: float = 0.80
    required_reserves_months: float = 2.0


def _metrics(facts: LoanFacts, aus_payload: AUSPayload) -> Metrics:
    product = facts.product or {}
    property_info = facts.property or {}
    purchase_price = _safe_float(property_info.get("purchase_price"))
    liquid_assets = _liquid_assets(facts)
    reserves_months = aus_payload.assets_calc.get("reserves_months")
    if reserves_months is None:
        reserves_months = _reserves(liquid_assets, purchase_price)
    piti = purchase_price * 0.006
    income_required = round(piti / 0.43, 2) if piti > 0 else 0.0
    return Metrics(
        fico=_safe_float(product.get("fico")),
        dti=round(_safe_float(product.get("dti")), 4),
        ltv=round(_safe_float(product.get("ltv")), 4),
        reserves_months=round(_safe_float(reserves_months), 2),
        income_monthly=_monthly_income(facts),
        income_required=income_required,
        purchase_price=purchase_price,
        liquid_assets=liquid_assets,
        state=str(property_info.get("state") or ""),
    )


def _ocr_peeks(provenance: Sequence[Dict[str, object]]) -> Dict[str, Tuple[float, str, int]]:
    info: Dict[str, Tuple[float, str, int]] = {}
    for entry in provenance or []:
        key = str(entry.get("key", "")).lower()
        source = str(entry.get("source_file", ""))
        page = int(entry.get("page", 1))
        value = entry.get("value")
        parsed = _safe_float(value)
        if parsed <= 0:
            continue
        if "paystub_gross_current" in key and "income_ocr" not in info:
            info["income_ocr"] = (parsed, source, page)
        if "avg_balance.ocr" in key and "assets_ocr" not in info:
            info["assets_ocr"] = (parsed, source, page)
    return info


REASON_SUMMARIES = {
    "LOW_FICO": "FICO {fico:.0f} below 680 threshold.",
    "DTI_EXCESS": "DTI {dti:.2f} exceeds 0.43 cap.",
    "LTV_EXCESS": "LTV {ltv:.2f} above 0.80 limit.",
    "INSUFFICIENT_RESERVES": "Reserves {reserves_months:.1f} months < 2 required.",
    "INSUFFICIENT_INCOME": "Income {income_monthly:.2f}/mo below required {income_required:.2f}.",
    "REQ_VOE": "Provide VOE covering last 30 days.",
    "REQ_BANK60": "Provide 60-day bank statement for funds.",
    "XDOC_INCOME": "Explain income variance between documents.",
    "XDOC-INCOME-MISMATCH": "Explain income variance: XML {income_monthly:.2f}/mo vs OCR support.",
    "XDOC-ASSETS-MISMATCH": "Reconcile asset variance: declared {liquid_assets:.2f} vs statement evidence.",
}


def _decision_details(
    decision: Optional[Decision],
    aus_mock: Optional[Dict[str, object]],
    metrics: Metrics,
    validation: ValidationResult,
) -> Tuple[str, List[Dict[str, str]], List[str]]:
    decision_label = "approve"
    reasons: List[Dict[str, str]] = []
    if decision:
        decision_label = decision.decision
        for reason in decision.reasons:
            text = reason["text"]
            if "{" in text and "}" in text:
                try:
                    text = text.format(**metrics.__dict__)
                except KeyError:
                    pass
            reasons.append({"code": reason["code"], "text": text})
    elif aus_mock:
        decision_label = str(aus_mock.get("decision", "approve"))
        for code in aus_mock.get("reasons", []) or []:
            template = REASON_SUMMARIES.get(code, str(code))
            try:
                text = template.format(**metrics.__dict__)
            except KeyError:
                text = template
            reasons.append({"code": code, "text": text})
    else:
        decision_label = "approve"

    warnings = [
        check.code
        for check in validation.checks
        if check.code.startswith("XDOC") and not check.pass_
    ]

    if not reasons:
        for code in warnings:
            template = REASON_SUMMARIES.get(code, f"Address {code.lower().replace('_', ' ')}.")
            reasons.append({"code": code, "text": template.format(**metrics.__dict__)})

    return decision_label, reasons, warnings


def _evidence_entries(provenance: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    seen: OrderedDict[str, Dict[str, object]] = OrderedDict()
    for entry in provenance or []:
        source = entry.get("source_file")
        page = entry.get("page", 1)
        if not source:
            continue
        label = f"{source}:{page}"
        if label not in seen:
            seen[label] = {"source_file": source, "page": page}
        if len(seen) >= 6:
            break
    if not seen:
        return [{"source_file": "lineage.db", "page": 1}]
    return list(seen.values())


class SummarizerRequest(BaseModel):
    facts: LoanFacts
    validation: ValidationResult
    aus_payload: AUSPayload
    aus_mock: Optional[Dict[str, object]] = None
    decision: Optional[Decision] = None


def build_brief(request: SummarizerRequest) -> Brief:
    metrics = _metrics(request.facts, request.aus_payload)
    setattr(metrics, "price", metrics.purchase_price)
    ocr_peeks = _ocr_peeks(request.facts.provenance or [])
    decision_label, adverse_lines, warnings = _decision_details(
        request.decision,
        request.aus_mock,
        metrics,
        request.validation,
    )

    income_ocr = ocr_peeks.get("income_ocr", (None, "", 0))[0]
    assets_ocr = ocr_peeks.get("assets_ocr", (None, "", 0))[0]
    delta_income = 0.0
    delta_assets = 0.0
    if income_ocr is not None:
        delta_income = abs(income_ocr - metrics.income_monthly) / max(abs(metrics.income_monthly), 1e-6)
    if assets_ocr is not None:
        delta_assets = abs(assets_ocr - metrics.liquid_assets) / max(abs(metrics.liquid_assets), 1e-6)

    evidence_entries = _evidence_entries(request.facts.provenance or [])

    context = {
        "loan_id": request.facts.loan_id,
        "program": request.aus_payload.program,
        "decision": decision_label,
        "metrics": metrics,
        "ocr": {
            "income_ocr": income_ocr,
            "assets_ocr": assets_ocr,
        },
        "delta_income": delta_income,
        "delta_assets": delta_assets,
        "assets_liquid": metrics.liquid_assets,
        "conditions": request.validation.conditions or [],
        "adverse_reasons": adverse_lines,
        "evidence": evidence_entries,
    }
    markdown = BRIEF_TEMPLATE.render(**context)
    return Brief(loan_id=request.facts.loan_id, markdown=markdown.strip())


@app.post("/summarizer/brief")
async def summarizer_brief(request: SummarizerRequest) -> Brief:
    brief = build_brief(request)
    logger.info(
        "summarizer brief | loan_id={loan_id} decision={decision}",
        loan_id=brief.loan_id,
        decision=request.aus_mock.get("decision") if request.aus_mock else "n/a",
    )
    return brief


def _load_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _main_cli() -> None:
    parser = argparse.ArgumentParser(description="Render an underwriter brief from synth pipeline artifacts.")
    parser.add_argument("--facts", required=True, help="Path to LoanFacts JSON.")
    parser.add_argument("--validation", required=True, help="Path to ValidationResult JSON.")
    parser.add_argument("--aus", required=True, help="Path to AUS payload JSON.")
    parser.add_argument("--aus-mock", help="Optional path to AUS mock decision JSON.")
    parser.add_argument("--decision", help="Optional path to compliance decision JSON.")
    args = parser.parse_args()

    facts = LoanFacts.model_validate(_load_json(Path(args.facts).expanduser()))
    validation = ValidationResult.model_validate(_load_json(Path(args.validation).expanduser()))
    aus_payload = AUSPayload.model_validate(_load_json(Path(args.aus).expanduser()))
    aus_mock = None
    if args.aus_mock:
        aus_mock = _load_json(Path(args.aus_mock).expanduser())
    decision = None
    if args.decision:
        decision = Decision.model_validate(_load_json(Path(args.decision).expanduser()))

    brief = build_brief(
        SummarizerRequest(
            facts=facts,
            validation=validation,
            aus_payload=aus_payload,
            aus_mock=aus_mock,
            decision=decision,
        )
    )

    output_path = Path(args.facts).with_name("brief.md")
    output_path.write_text(brief.markdown, encoding="utf-8")
    logger.info(
        "summarizer brief generated | loan_id={loan_id} output={output}",
        loan_id=brief.loan_id,
        output=output_path,
    )
    import sys

    sys.stdout.write(brief.markdown + "\n")


if __name__ == "__main__":
    _main_cli()
