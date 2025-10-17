"""AUS adapter that reshapes LoanFacts + Validation results into DU/LPA-style payloads.

The adapter normalizes key risk metrics, mirrors validation flags into AUS-ready
signals, and produces a mock decision aligned with the synthetic dataset rules.
This simulates how a mortgage lender would stage payloads for Desktop Underwriter
or Loan Product Advisor while surfacing clear adverse-action reasons.

Example:
    uvicorn services.aus_adapter.main:app --port 8013 --reload
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from fastapi import FastAPI
from loguru import logger
from pydantic import BaseModel

from services.lineage.schemas import AUSPayload, LoanFacts, ValidationCheck, ValidationResult

app = FastAPI(title="AUS Adapter")

PROGRAM_MAP = {"30yr_fixed": "CONF_30YR_FIXED"}
FLAG_MAP = {
    "REQ-EMPLOYMENT": "REQ_VOE",
    "XDOC-INCOME-MISMATCH": "XDOC_INCOME",
    "XDOC-ASSETS-MISMATCH": "REQ_BANK60",
}
REASON_MESSAGES = {
    "LOW_FICO": "Borrower FICO score below 680 threshold.",
    "DTI_EXCESS": "Debt-to-income ratio exceeds 43%.",
    "LTV_EXCESS": "Loan-to-value ratio exceeds 80%.",
    "INSUFFICIENT_RESERVES": "Reserves less than two months of PITI.",
}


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


def _round_money(value: float) -> float:
    return round(value, 2)


def _round_ratio(value: float) -> float:
    return round(value, 4)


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
    return _round_money(total)


def _liquid_assets(facts: LoanFacts) -> float:
    return _round_money(sum(_safe_float(asset.get("avg_balance")) for asset in facts.assets or []))


def _reserves_months(liquid_assets: float, purchase_price: float) -> float:
    piti = max(purchase_price * 0.006, 1.0)
    return _round_ratio(liquid_assets / piti)


def _stability_flag(validation: ValidationResult) -> bool:
    for check in validation.checks:
        if check.code == "REQ-EMPLOYMENT" and not check.pass_:
            return False
    return True


def _flags_from_validation(validation: ValidationResult) -> List[str]:
    flags: List[str] = []
    for check in validation.checks:
        if check.code in FLAG_MAP and not check.pass_:
            flags.append(FLAG_MAP[check.code])
    return flags


def build_payload(facts: LoanFacts, validation: ValidationResult) -> AUSPayload:
    product = facts.product or {}
    property_info = facts.property or {}
    fico = int(_safe_float(product.get("fico")))
    dti = _round_ratio(_safe_float(product.get("dti")))
    ltv = _round_ratio(_safe_float(product.get("ltv")))
    loan_amount = _round_money(_safe_float(product.get("loan_amount")))
    monthly_income = _monthly_income(facts)
    liquid_assets = _liquid_assets(facts)
    purchase_price = _safe_float(property_info.get("purchase_price"))
    reserves = _reserves_months(liquid_assets, purchase_price)

    borrower_summary = {"fico": fico, "dti": dti, "ltv": ltv}
    income_calc = {
        "base": monthly_income,
        "overtime": 0.0,
        "stability_flag": _stability_flag(validation),
    }
    assets_calc = {
        "liquid": liquid_assets,
        "reserves_months": reserves,
    }
    collateral = {
        "state": property_info.get("state", ""),
        "type": "SFR",
    }
    program_raw = product.get("type", "")
    program = PROGRAM_MAP.get(program_raw, program_raw.upper())
    flags = _flags_from_validation(validation)

    payload = AUSPayload(
        loan_id=facts.loan_id,
        borrower_summary=borrower_summary,
        income_calc=income_calc,
        assets_calc=assets_calc,
        collateral=collateral,
        program=program,
        flags=flags,
    )
    return payload


def _determine_reasons(fico: float, dti: float, ltv: float, reserves: float) -> List[str]:
    reasons: List[str] = []
    if fico < 680:
        reasons.append("LOW_FICO")
    if dti > 0.43:
        reasons.append("DTI_EXCESS")
    if ltv > 0.80:
        reasons.append("LTV_EXCESS")
    if reserves < 2.0:
        reasons.append("INSUFFICIENT_RESERVES")
    return reasons


def mock_submit(payload: AUSPayload) -> Dict[str, object]:
    fico = _safe_float(payload.borrower_summary.get("fico"))
    dti = _safe_float(payload.borrower_summary.get("dti"))
    ltv = _safe_float(payload.borrower_summary.get("ltv"))
    reserves = _safe_float(payload.assets_calc.get("reserves_months"))
    reasons = _determine_reasons(fico, dti, ltv, reserves)

    decision = "approve"
    summary = "Loan aligns with AUS heuristics."
    if reasons:
        if reasons == ["LTV_EXCESS"] and 0.80 < ltv <= 0.89 and fico >= 680 and dti <= 0.43 and reserves >= 2.0:
            decision = "counteroffer"
            summary = "Counteroffer: reduce loan amount to meet LTV <= 80%."
        else:
            decision = "deny"
            summary = "Denied due to risk factors: " + ", ".join(reasons)

    return {
        "decision": decision,
        "reasons": reasons,
        "summary": summary,
    }


class BuildRequest(BaseModel):
    facts: LoanFacts
    validation: ValidationResult


@app.post("/aus/build")
async def aus_build(request: BuildRequest) -> Dict[str, object]:
    payload = build_payload(request.facts, request.validation)
    mock = mock_submit(payload)
    logger.info(
        "aus build | loan_id={loan_id} decision={decision} flags={flags}",
        loan_id=payload.loan_id,
        decision=mock["decision"],
        flags=",".join(payload.flags),
    )
    return {
        "payload": json.loads(payload.model_dump_json()),
        "mock": mock,
    }


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _main_cli() -> None:
    parser = argparse.ArgumentParser(description="Build AUS payload from LoanFacts and ValidationResult.")
    parser.add_argument("--facts", required=True, help="Path to LoanFacts JSON.")
    parser.add_argument("--validation", required=True, help="Path to ValidationResult JSON.")
    args = parser.parse_args()

    facts_path = Path(args.facts).expanduser()
    validation_path = Path(args.validation).expanduser()

    facts = LoanFacts.model_validate(_load(facts_path))
    validation = ValidationResult.model_validate(_load(validation_path))

    payload = build_payload(facts, validation)
    mock = mock_submit(payload)

    logger.info(
        "aus summary | loan_id={loan_id} decision={decision} flags={flags}",
        loan_id=payload.loan_id,
        decision=mock["decision"],
        flags=",".join(payload.flags),
    )


if __name__ == "__main__":
    _main_cli()
