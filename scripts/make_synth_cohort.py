"""Generate synthetic mortgage loan cohorts for the AmeriSave AI demo.

Each invocation produces deterministic loan folders under ``data/synth`` that
later scripts (``scripts/ulad_from_json.py``, ``scripts/render_docs.py``) will
consume to simulate doc-to-decision workflows.

Example:
    python3 scripts/make_synth_cohort.py --out data/synth --n 5 --cohorts A,B --seed 42
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import typer
from loguru import logger

app = typer.Typer(add_completion=False, no_args_is_help=True)

FIRST_NAMES = [
    "Alex",
    "Jordan",
    "Taylor",
    "Morgan",
    "Riley",
    "Casey",
    "Sydney",
    "Rowan",
]

LAST_NAMES = [
    "Walker",
    "Adams",
    "Brooks",
    "Cooper",
    "Dawson",
    "Ellis",
    "Fletcher",
    "Grayson",
]

EMPLOYERS = [
    "Acme Analytics",
    "Northwind Medical",
    "Summit Manufacturing",
    "Lighthouse Consulting",
    "Cobalt Systems",
    "Evergreen Foods",
]

BANKS = [
    "Acme Bank",
    "Granite Credit Union",
    "Blue Ridge Savings",
    "Frontier Trust",
    "Harbor Bank",
]

STATE_BY_COHORT = {
    "A": ["CO", "WA", "OR", "CA"],
    "B": ["TX", "GA", "FL", "NC"],
    "C": ["IL", "OH", "MI", "PA"],
}

REASON_MESSAGES = {
    "LOW_FICO": "FICO score below 680 threshold.",
    "DTI_EXCESS": "Debt-to-income ratio exceeds 43%.",
    "LTV_EXCESS": "Loan-to-value ratio exceeds 80%.",
    "INSUFFICIENT_RESERVES": "Reserves less than two months of PITI.",
    "INSUFFICIENT_INCOME": "Income insufficient for requested loan amount.",
}

CONDITIONS_APPROVED = ["VOE_30DAYS", "BANK_STMT_60DAYS"]
CONDITIONS_RESERVES = ["VOE_30DAYS", "BANK_STMT_60DAYS", "RESERVES_PROOF"]
CONDITIONS_COUNTER = ["VOE_30DAYS", "BANK_STMT_60DAYS", "INCREASE_DOWN_PAYMENT"]


def configure_logging() -> None:
    """Set structured logging for CLI execution."""
    logger.remove()
    logger.add(sys.stderr, format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}", level="INFO")


def seed_everything(seed: int) -> None:
    """Seed random number generators for deterministic outputs.

    Example:
        seed_everything(42)
    """
    random.seed(seed)
    np.random.seed(seed)


def parse_cohorts(cohort_str: str) -> List[str]:
    """Parse a comma-separated cohort string into uppercase identifiers."""
    cohorts = [token.strip().upper() for token in cohort_str.split(",") if token.strip()]
    return cohorts or ["A"]


def cohort_states(cohort: str) -> List[str]:
    """Return states associated with a cohort code."""
    return STATE_BY_COHORT.get(cohort, ["CO", "CA", "WA"])


def random_date_between(start_year: int, end_year: int) -> str:
    """Return a random ISO date string between January 1 of the start and end years."""
    start = date(start_year, 1, 1)
    end = date(end_year, 12, 31)
    delta_days = (end - start).days
    offset = random.randint(0, delta_days)
    return (start + timedelta(days=offset)).isoformat()


def build_case_id(index: int) -> str:
    """Return a zero-padded case identifier."""
    return f"CASE{index:04d}"


def sample_borrower(case_id: str, cohort: str) -> Dict[str, Any]:
    """Generate deterministic borrower attributes for a case."""
    first = random.choice(FIRST_NAMES)
    last = random.choice(LAST_NAMES)
    dob = random_date_between(1970, 1993)
    ssn_seed = f"{cohort}{case_id[-4:-2]}X{case_id[-2:]}"
    return {
        "first_name": first,
        "last_name": last,
        "dob": dob,
        "ssn_seed": ssn_seed,
    }


def sample_employment(annual_income: float) -> List[Dict[str, Any]]:
    """Generate employment history with the provided income."""
    employer = random.choice(EMPLOYERS)
    start_date = random_date_between(2012, 2021)
    return [
        {
            "employer": employer,
            "type": "W2",
            "annual_income": round(annual_income, 2),
            "start_date": start_date,
        }
    ]


def derive_financials(
    case_number: int,
    monthly_income: float,
    purchase_price: float,
    ltv: float,
    fico: int,
) -> Tuple[List[Dict[str, Any]], float, float, float]:
    """Construct liabilities, compute debt metrics, and estimate reserves."""
    # Introduce purposeful stress cases every few loans.
    if case_number % 5 == 0:
        dti_target = random.uniform(0.44, 0.55)
    else:
        dti_target = random.triangular(0.20, 0.35, 0.52)

    monthly_debt = round(monthly_income * dti_target, 2)
    payment = round(monthly_debt, 2)
    balance_multiplier = random.uniform(24, 38)
    balance = round(payment * balance_multiplier, 2)

    liabilities = [
        {
            "type": "revolving",
            "balance": balance,
            "payment": payment,
        }
    ]

    liquid_assets = purchase_price * random.uniform(0.02, 0.12)
    if case_number % 6 == 0 or fico < 660:
        liquid_assets = purchase_price * random.uniform(0.01, 0.04)
    liquid_assets = round(liquid_assets, 2)

    reserves_months = liquid_assets / (0.006 * purchase_price)
    reserves_months = round(reserves_months, 2)

    actual_dti = 0.0 if monthly_income == 0 else monthly_debt / monthly_income
    actual_dti = round(actual_dti, 3)

    return liabilities, monthly_debt, reserves_months, actual_dti


def compute_decision(
    fico: int,
    ltv: float,
    dti: float,
    reserves_months: float,
    monthly_income: float,
) -> Tuple[str, List[str], List[Dict[str, str]]]:
    """Determine eligibility label, conditions, and adverse reasons."""
    conditions = CONDITIONS_APPROVED.copy()
    reasons: List[Dict[str, str]] = []

    fico_ok = fico >= 680
    dti_ok = dti <= 0.43
    ltv_ok = ltv <= 0.80
    reserves_ok = reserves_months >= 2
    income_ok = monthly_income >= 4500

    failing_reasons: List[Tuple[bool, str]] = [
        (fico_ok, "LOW_FICO"),
        (dti_ok, "DTI_EXCESS"),
        (ltv_ok, "LTV_EXCESS"),
        (reserves_ok, "INSUFFICIENT_RESERVES"),
        (income_ok, "INSUFFICIENT_INCOME"),
    ]

    unmet_codes = [code for ok, code in failing_reasons if not ok]

    if not unmet_codes:
        return "approve", conditions, reasons

    non_ltv_failures = [code for code in unmet_codes if code != "LTV_EXCESS"]
    if not non_ltv_failures and 0.80 < ltv <= 0.89:
        reasons.append({"code": "LTV_EXCESS", "text": REASON_MESSAGES["LTV_EXCESS"]})
        return "counteroffer", CONDITIONS_COUNTER.copy(), reasons

    conditions = CONDITIONS_RESERVES.copy()
    for code in unmet_codes:
        reasons.append({"code": code, "text": REASON_MESSAGES[code]})

    return "deny", conditions, reasons


def determine_purchase_price(cohort: str) -> float:
    """Sample a purchase price influenced by cohort geography."""
    base = random.uniform(200_000, 1_200_000)
    if cohort == "A":
        base *= random.uniform(1.05, 1.20)
    elif cohort == "B":
        base *= random.uniform(0.90, 1.05)
    else:
        base *= random.uniform(0.95, 1.10)
    return round(base, 2)


def generate_cohort_case(cohort: str, case_id: str, case_number: int) -> Dict[str, Any]:
    """Generate a single loan case dictionary."""
    borrower = sample_borrower(case_id, cohort)
    fio_base = 580 + int(np.random.beta(2.5, 1.8) * 220)
    fico = max(580, min(800, fio_base))

    state = random.choice(cohort_states(cohort))
    purchase_price = determine_purchase_price(cohort)

    ltv = random.triangular(0.70, 0.83, 0.95)
    if case_number % 4 == 0:
        ltv = random.uniform(0.82, 0.92)
    ltv = round(ltv, 3)
    loan_amount = round(purchase_price * ltv, 2)

    annual_income = random.uniform(60_000, 300_000)
    if state in {"CA", "WA", "NY"}:
        annual_income *= random.uniform(1.05, 1.20)
    monthly_income = annual_income / 12

    employment = sample_employment(annual_income)

    liabilities, _monthly_debt, reserves_months, actual_dti = derive_financials(
        case_number=case_number,
        monthly_income=monthly_income,
        purchase_price=purchase_price,
        ltv=ltv,
        fico=fico,
    )

    asset_record = [
        {
            "type": "checking",
            "institution": random.choice(BANKS),
            "avg_balance": round(reserves_months * 0.006 * purchase_price, 2),
        }
    ]

    eligibility, conditions, adverse_reasons = compute_decision(
        fico=fico,
        ltv=ltv,
        dti=actual_dti,
        reserves_months=reserves_months,
        monthly_income=monthly_income,
    )

    loan_json = {
        "loan_id": case_id,
        "borrower": borrower,
        "employment": employment,
        "assets": asset_record,
        "liabilities": liabilities,
        "property": {
            "state": state,
            "purchase_price": round(purchase_price, 2),
        },
        "product": {
            "type": "30yr_fixed",
            "loan_amount": loan_amount,
            "ltv": round(loan_amount / purchase_price, 3),
            "dti": actual_dti,
            "fico": fico,
        },
        "labels": {
            "eligibility": eligibility,
            "conditions": conditions,
            "adverse_reasons": adverse_reasons,
        },
    }

    return loan_json


def ensure_directory(path: Path) -> None:
    """Ensure the target directory exists."""
    path.mkdir(parents=True, exist_ok=True)


def write_case(path: Path, payload: Dict[str, Any]) -> None:
    """Persist the case payload to JSON."""
    ensure_directory(path.parent)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def generate_loans(out_dir: Path, n: int, cohorts: Iterable[str]) -> Counter:
    """Generate N loans per cohort and return eligibility counts."""
    counts: Counter = Counter()
    for cohort in cohorts:
        for index in range(1, n + 1):
            case_id = build_case_id(index)
            loan_data = generate_cohort_case(cohort, case_id, index)
            cohort_dir = out_dir / cohort / case_id
            write_case(cohort_dir / "loan.json", loan_data)
            label = loan_data["labels"]["eligibility"]
            counts[label] += 1
    return counts


def validate_counts(counts: Counter) -> None:
    """Guard against empty eligibility distributions."""
    if not counts:
        raise RuntimeError("No cases generated.")
    if len(counts) == 1:
        logger.warning("Generated cases fall into a single eligibility bucket: {bucket}", bucket=list(counts.keys())[0])


@app.command()
def main(
    out: Path = typer.Option(..., "--out", help="Root output directory for generated cases."),
    n: int = typer.Option(50, "--n", help="Number of cases per cohort."),
    cohorts: str = typer.Option("A", "--cohorts", help="Comma-separated cohort identifiers."),
    seed: int = typer.Option(7, "--seed", help="Random seed for deterministic generation."),
) -> None:
    """Generate synthetic loan cohorts suitable for downstream demo pipelines."""
    configure_logging()
    seed_everything(seed)

    cohort_list = parse_cohorts(cohorts)
    if not cohort_list:
        logger.error("At least one cohort must be specified.")
        raise typer.Exit(code=1)

    try:
        counts = generate_loans(out_dir=out, n=n, cohorts=cohort_list)
        validate_counts(counts)
    except Exception as exc:  # pragma: no cover - defensive CLI guard
        logger.exception("Failed to generate synthetic cohort: {error}", error=exc)
        raise typer.Exit(code=1) from exc

    total_cases = sum(counts.values())
    logger.info(
        "Generated {total} loans across cohorts {cohorts} | approve={approve} counteroffer={counteroffer} deny={deny}",
        total=total_cases,
        cohorts=",".join(cohort_list),
        approve=counts.get("approve", 0),
        counteroffer=counts.get("counteroffer", 0),
        deny=counts.get("deny", 0),
    )


if __name__ == "__main__":
    app()
