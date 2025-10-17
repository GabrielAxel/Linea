"""Validation service applying blocker and warning rules to LoanFacts.

Blocker checks guard for missing or implausible critical fields, while warning
checks highlight cross-document mismatches that downstream teams must cure.
Failed checks translate into underwriting conditions that downstream AUS and
compliance workflows will consume.

Example:
    uvicorn services.validation.main:app --port 8012 --reload
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from fastapi import FastAPI
from loguru import logger

from services.lineage.schemas import LoanFacts, ValidationCheck, ValidationResult

app = FastAPI(title="Validation Service")

BLOCKER = "blocker"
WARNING = "warning"
CHECK_LEVELS = {
    "REQ-BORROWER-NAME": BLOCKER,
    "REQ-BORROWER-DOB": BLOCKER,
    "REQ-EMPLOYMENT": BLOCKER,
    "REQ-PROPERTY-PRICE": BLOCKER,
    "REQ-LOAN-AMOUNT": BLOCKER,
    "REQ-PRODUCT-LTV": BLOCKER,
    "REQ-PRODUCT-DTI": BLOCKER,
    "REQ-PRODUCT-FICO": BLOCKER,
    "RANGE-LTV": BLOCKER,
    "RANGE-DTI": BLOCKER,
    "RANGE-FICO": BLOCKER,
    "XDOC-INCOME-MISMATCH": WARNING,
    "XDOC-ASSETS-MISMATCH": WARNING,
}


def _safe_float(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        cleaned = str(value).strip().replace(",", "")
        if not cleaned:
            return None
        return float(cleaned)
    except (ValueError, TypeError):
        return None


def _borrower_names(facts: LoanFacts) -> Tuple[str, str]:
    borrower = facts.borrower or {}
    first = str(borrower.get("first_name", "")).strip()
    last = str(borrower.get("last_name", "")).strip()
    return first, last


def _required_checks(facts: LoanFacts) -> List[ValidationCheck]:
    first, last = _borrower_names(facts)
    checks = [
        ValidationCheck(
            code="REQ-BORROWER-NAME",
            pass_=bool(first and last),
            detail=f"first='{first}' last='{last}'",
        ),
        ValidationCheck(
            code="REQ-BORROWER-DOB",
            pass_=bool(str(facts.borrower.get('dob', '') if facts.borrower else '').strip()),
            detail=f"dob='{facts.borrower.get('dob', '') if facts.borrower else ''}'",
        ),
        ValidationCheck(
            code="REQ-EMPLOYMENT",
            pass_=bool(facts.incomes),
            detail=f"incomes_count={len(facts.incomes)}",
        ),
    ]

    property_price = _safe_float((facts.property or {}).get("purchase_price"))
    loan_amount = _safe_float((facts.product or {}).get("loan_amount"))
    ltv = _safe_float((facts.product or {}).get("ltv"))
    dti = _safe_float((facts.product or {}).get("dti"))
    fico = _safe_float((facts.product or {}).get("fico"))

    checks.extend(
        [
            ValidationCheck(
                code="REQ-PROPERTY-PRICE",
                pass_=property_price is not None and property_price > 0,
                detail=f"purchase_price={property_price}",
            ),
            ValidationCheck(
                code="REQ-LOAN-AMOUNT",
                pass_=loan_amount is not None and loan_amount > 0,
                detail=f"loan_amount={loan_amount}",
            ),
            ValidationCheck(
                code="REQ-PRODUCT-LTV",
                pass_=ltv is not None,
                detail=f"ltv={ltv}",
            ),
            ValidationCheck(
                code="REQ-PRODUCT-DTI",
                pass_=dti is not None,
                detail=f"dti={dti}",
            ),
            ValidationCheck(
                code="REQ-PRODUCT-FICO",
                pass_=fico is not None and fico > 0,
                detail=f"fico={fico}",
            ),
        ]
    )

    return checks


def _plausibility_checks(facts: LoanFacts) -> List[ValidationCheck]:
    product = facts.product or {}
    ltv = _safe_float(product.get("ltv")) or 0.0
    dti = _safe_float(product.get("dti")) or 0.0
    fico = _safe_float(product.get("fico")) or 0.0

    checks = [
        ValidationCheck(
            code="RANGE-LTV",
            pass_=0.50 <= ltv <= 1.10,
            detail=f"ltv={ltv:.4f}",
        ),
        ValidationCheck(
            code="RANGE-DTI",
            pass_=0.00 <= dti <= 1.00,
            detail=f"dti={dti:.4f}",
        ),
        ValidationCheck(
            code="RANGE-FICO",
            pass_=300 <= fico <= 850,
            detail=f"fico={int(fico)}",
        ),
    ]
    return checks


def _find_ocr_value(
    provenance: Sequence[Dict[str, object]],
    key_patterns: Iterable[str],
    file_patterns: Iterable[str],
) -> Optional[float]:
    key_patterns_lower = [pattern.lower() for pattern in key_patterns]
    file_patterns_lower = [pattern.lower() for pattern in file_patterns]
    for entry in provenance or []:
        key = str(entry.get("key", "")).lower()
        source = str(entry.get("source_file", "")).lower()
        if key_patterns_lower and not any(pattern in key for pattern in key_patterns_lower):
            continue
        if file_patterns_lower and not any(pattern in source for pattern in file_patterns_lower):
            continue
        value = entry.get("value")
        parsed = _safe_float(value)
        if parsed is not None:
            return parsed
    return None


def _monthly_income_from_facts(facts: LoanFacts) -> float:
    total = 0.0
    for item in facts.incomes or []:
        monthly = _safe_float(item.get("monthly_income"))
        if monthly is not None:
            total += monthly
        else:
            annual = _safe_float(item.get("annual_income"))
            if annual is not None:
                total += annual / 12.0
    return round(total, 2)


def _assets_total(facts: LoanFacts) -> float:
    return round(
        sum(_safe_float(asset.get("avg_balance")) or 0.0 for asset in facts.assets or []),
        2,
    )


def _xdoc_checks(facts: LoanFacts) -> List[ValidationCheck]:
    provenance = facts.provenance or []
    checks: List[ValidationCheck] = []

    xml_income = _monthly_income_from_facts(facts)
    paystub_income = _find_ocr_value(
        provenance,
        key_patterns=["paystub_gross_current"],
        file_patterns=["paystub"],
    )
    if paystub_income is None:
        annual_income = _find_ocr_value(
            provenance,
            key_patterns=["annual_income"],
            file_patterns=["w2"],
        )
        if annual_income is not None:
            paystub_income = annual_income / 12.0

    if paystub_income is None:
        checks.append(
            ValidationCheck(
                code="XDOC-INCOME-MISMATCH",
                pass_=True,
                detail="ocr_unavailable",
            )
        )
    else:
        delta = abs(xml_income - paystub_income)
        denom = max(abs(xml_income), 1e-6)
        pct = (delta / denom) * 100
        pass_flag = (delta / denom) <= 0.10
        checks.append(
            ValidationCheck(
                code="XDOC-INCOME-MISMATCH",
                pass_=pass_flag,
                detail=f"xml={xml_income:.2f} ocr={paystub_income:.2f} delta_pct={pct:.1f}",
            )
        )

    xml_assets = _safe_float((facts.assets[0].get("avg_balance") if facts.assets else None)) or _assets_total(facts)
    bank_balance = _find_ocr_value(
        provenance,
        key_patterns=["avg_balance", "ending_balance"],
        file_patterns=["bank"],
    )
    if bank_balance is None:
        checks.append(
            ValidationCheck(
                code="XDOC-ASSETS-MISMATCH",
                pass_=True,
                detail="ocr_unavailable",
            )
        )
    else:
        delta = abs(xml_assets - bank_balance)
        denom = max(abs(xml_assets), 1e-6)
        pct = (delta / denom) * 100
        pass_flag = (delta / denom) <= 0.15
        checks.append(
            ValidationCheck(
                code="XDOC-ASSETS-MISMATCH",
                pass_=pass_flag,
                detail=f"xml={xml_assets:.2f} ocr={bank_balance:.2f} delta_pct={pct:.1f}",
            )
        )

    return checks


def _score(check_tuples: Sequence[Tuple[ValidationCheck, str]]) -> float:
    score = 1.0
    for check, level in check_tuples:
        if check.pass_:
            continue
        if level == BLOCKER:
            score -= 0.25
        else:
            score -= 0.10
    return max(0.0, min(1.0, round(score, 4)))


def _conditions_from_checks(check_tuples: Sequence[Tuple[ValidationCheck, str]], facts: LoanFacts) -> List[Dict[str, str]]:
    failed_codes = {check.code for check, _ in check_tuples if not check.pass_}
    conditions: Dict[str, Dict[str, str]] = {}

    if {"REQ-EMPLOYMENT", "XDOC-INCOME-MISMATCH"} & failed_codes:
        conditions["VOE_30DAYS"] = {
            "code": "VOE_30DAYS",
            "label": "Verification of employment (last 30 days)",
            "severity": "major",
        }

    if "XDOC-ASSETS-MISMATCH" in failed_codes:
        conditions["BANK_STMT_60DAYS"] = {
            "code": "BANK_STMT_60DAYS",
            "label": "Recent 60-day bank statement",
            "severity": "major",
        }

    if _assets_total(facts) < 1000:
        conditions["GIFT_LETTER"] = {
            "code": "GIFT_LETTER",
            "label": "Gift letter to document funds",
            "severity": "minor",
        }

    return list(conditions.values())


def validate_facts(facts: LoanFacts) -> ValidationResult:
    required = _required_checks(facts)
    plausibility = _plausibility_checks(facts)
    xdoc = _xdoc_checks(facts)

    ordered: List[Tuple[ValidationCheck, str]] = []
    for check in required:
        ordered.append((check, CHECK_LEVELS[check.code]))
    for check in plausibility:
        ordered.append((check, CHECK_LEVELS[check.code]))
    for check in xdoc:
        ordered.append((check, CHECK_LEVELS[check.code]))

    score = _score(ordered)
    conditions = _conditions_from_checks(ordered, facts)
    result = ValidationResult(
        loan_id=facts.loan_id,
        checks=[check for check, _ in ordered],
        score=score,
        conditions=conditions,
    )
    return result


@app.post("/validation/run")
async def validation_run(facts: LoanFacts) -> ValidationResult:
    result = validate_facts(facts)
    fails = sum(1 for check in result.checks if not check.pass_)
    logger.info(
        "validation completed | loan_id={loan_id} fails={fails} score={score}",
        loan_id=result.loan_id,
        fails=fails,
        score=result.score,
    )
    return result


def _load_loan_facts(path: Path) -> LoanFacts:
    data = json.loads(path.read_text(encoding="utf-8"))
    return LoanFacts.model_validate(data)


def _write_validation_result(path: Path, result: ValidationResult) -> Path:
    output = path.with_name("validation.json")
    output.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return output


def _main_cli() -> None:
    parser = argparse.ArgumentParser(description="Run validation rules on a LoanFacts JSON file.")
    parser.add_argument("--file", required=True, help="Path to LoanFacts JSON produced by intake.")
    args = parser.parse_args()

    input_path = Path(args.file).expanduser()
    facts = _load_loan_facts(input_path)
    result = validate_facts(facts)
    output_path = _write_validation_result(input_path, result)
    fails = sum(1 for check in result.checks if not check.pass_)
    logger.info(
        "validation summary | loan_id={loan_id} fails={fails} score={score} output={output}",
        loan_id=result.loan_id,
        fails=fails,
        score=result.score,
        output=output_path,
    )


if __name__ == "__main__":
    _main_cli()
