"""Render synthetic supporting documents for AmeriSave AI loan cohorts.

Generated PDFs emulate W-2, paystub, and bank statements consumed later by
intake/OCR services to exercise the doc-to-decision pipeline.

Example:
    python3 scripts/render_docs.py --root data/synth --cohorts A --seed 42 --overwrite
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import typer
from loguru import logger
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

WATERMARK_TEXT = "SYNTHETIC / NOT FOR PRODUCTION"
app = typer.Typer(add_completion=False, no_args_is_help=True)


@dataclass(frozen=True)
class LoanArtifacts:
    """Structured view of loan inputs needed for document rendering."""

    loan_id: str
    borrower: Dict[str, Any]
    employment: Dict[str, Any]
    asset: Dict[str, Any]
    product: Dict[str, Any]


def configure_logging() -> None:
    """Configure structured logging."""
    logger.remove()
    logger.add(sys.stderr, format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}", level="INFO")


def seed_everything(seed: int) -> None:
    """Seed Python's randomness for deterministic generation.

    Example:
        seed_everything(42)
    """
    random.seed(seed)


def parse_cohorts(root: Path, cohort_str: Optional[str]) -> List[str]:
    """Resolve cohort folders to process."""
    if cohort_str:
        cohorts = [token.strip() for token in cohort_str.split(",") if token.strip()]
    else:
        if not root.exists():
            raise FileNotFoundError(f"Root directory {root} not found.")
        cohorts = sorted([path.name for path in root.iterdir() if path.is_dir()])
    return cohorts


def load_loan(case_dir: Path) -> Optional[LoanArtifacts]:
    """Load loan.json and validate required components."""
    json_path = case_dir / "loan.json"
    if not json_path.exists():
        logger.warning("Missing loan.json for case {case}", case=case_dir.name)
        return None

    try:
        with json_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        logger.warning("Invalid loan.json for {case}: {error}", case=case_dir.name, error=exc)
        return None

    borrower = payload.get("borrower")
    employment_list = payload.get("employment") or []
    assets = payload.get("assets") or []
    product = payload.get("product")

    if not borrower or not employment_list or not assets or not product:
        logger.warning("Skipping {case}: missing borrower/employment/assets/product", case=case_dir.name)
        return None

    return LoanArtifacts(
        loan_id=payload.get("loan_id", case_dir.name),
        borrower=borrower,
        employment=employment_list[0],
        asset=assets[0],
        product=product,
    )


def _currency(value: float) -> str:
    """Format currency with two decimals, clamping tiny negatives."""
    corrected = max(value, 0.0)
    return f"{corrected:,.2f}"


def _watermark(pdf: canvas.Canvas, width: float, height: float, text: str = WATERMARK_TEXT) -> None:
    """Draw a diagonal watermark on the current page."""
    pdf.saveState()
    try:
        pdf.setFillAlpha(0.08)
    except AttributeError:
        pass
    pdf.setFont("Helvetica-Bold", 48)
    pdf.setFillColorRGB(0.8, 0.8, 0.8)
    pdf.translate(width / 2, height / 2)
    pdf.rotate(45)
    pdf.drawCentredString(0, 0, text)
    pdf.restoreState()


def _render_w2(target: Path, loan: LoanArtifacts) -> None:
    """Render a synthetic W-2 PDF."""
    c = canvas.Canvas(str(target), pagesize=letter)
    width, height = letter
    _watermark(c, width, height)

    c.setTitle(f"W-2 Synthetic - {loan.loan_id}")
    c.setFont("Helvetica-Bold", 18)
    c.drawString(0.75 * inch, height - 1 * inch, "Form W-2 Wage and Tax Statement (Synthetic)")

    c.setFont("Helvetica", 12)
    employer = loan.employment.get("employer", "N/A")
    c.drawString(0.75 * inch, height - 1.4 * inch, f"Employer: {employer}")
    c.drawString(0.75 * inch, height - 1.7 * inch, "Employer EIN: 12-3456789")
    c.drawString(0.75 * inch, height - 2.2 * inch, "Employee Information:")
    c.drawString(
        0.95 * inch,
        height - 2.5 * inch,
        f"{loan.borrower.get('first_name', '')} {loan.borrower.get('last_name', '')}",
    )
    c.drawString(
        0.95 * inch,
        height - 2.8 * inch,
        f"SSN Seed: {loan.borrower.get('ssn_seed', '***-**-****')}",
    )

    wages = loan.employment.get("annual_income", 0.0)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(
        0.75 * inch,
        height - 3.4 * inch,
        f"Box 1 Wages: ${_currency(float(wages))}",
    )

    c.drawString(0.75 * inch, height - 3.8 * inch, "Box 2 Federal income tax withheld:")
    c.drawString(4.5 * inch, height - 3.8 * inch, f"${_currency(float(wages) * 0.18)}")

    c.drawString(0.75 * inch, height - 4.2 * inch, "Box 4 Social security tax withheld:")
    c.drawString(4.5 * inch, height - 4.2 * inch, f"${_currency(float(wages) * 0.062)}")

    c.drawString(0.75 * inch, height - 4.6 * inch, "Box 6 Medicare tax withheld:")
    c.drawString(4.5 * inch, height - 4.6 * inch, f"${_currency(float(wages) * 0.0145)}")

    c.rect(0.65 * inch, height - 5.2 * inch, 6.4 * inch, 4.2 * inch, stroke=1, fill=0)
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(0.75 * inch, height - 5.4 * inch, "This synthetic W-2 is for demo purposes only.")

    c.showPage()
    c.save()


def _render_paystub(target: Path, loan: LoanArtifacts) -> None:
    """Render a synthetic May paystub PDF."""
    c = canvas.Canvas(str(target), pagesize=letter)
    width, height = letter
    _watermark(c, width, height)
    c.setTitle(f"Paystub Synthetic - {loan.loan_id}")

    c.setFont("Helvetica-Bold", 16)
    c.drawString(0.75 * inch, height - 1 * inch, "Pay Statement - May 2024 (Synthetic)")

    annual_income = float(loan.employment.get("annual_income", 0.0))
    gross_current = annual_income / 12
    gross_ytd = annual_income * (5 / 12)
    fit = gross_current * 0.22
    fica = gross_current * 0.0765
    state_tax = gross_current * 0.05
    taxes_current = fit + fica + state_tax
    net_current = gross_current - taxes_current

    values = [gross_current, gross_ytd, fit, fica, state_tax, net_current]
    if any(value < -1e-6 for value in values):
        raise ValueError("Computed paystub values are negative.")

    c.setFont("Helvetica", 12)
    c.drawString(0.75 * inch, height - 1.5 * inch, f"Employee: {loan.borrower.get('first_name', '')} {loan.borrower.get('last_name', '')}")
    c.drawString(0.75 * inch, height - 1.8 * inch, f"Employer: {loan.employment.get('employer', '')}")
    c.drawString(0.75 * inch, height - 2.1 * inch, "Pay Period Ending: 05/31/2024")

    c.rect(0.65 * inch, height - 5.2 * inch, 7.0 * inch, 2.6 * inch, stroke=1, fill=0)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(0.75 * inch, height - 2.7 * inch, "Earnings Summary")
    c.setFont("Helvetica", 12)
    c.drawString(
        0.75 * inch,
        height - 3.1 * inch,
        f"Gross (Current): ${_currency(gross_current)}",
    )
    c.drawString(
        0.75 * inch,
        height - 3.45 * inch,
        f"Gross (YTD): ${_currency(gross_ytd)}",
    )

    c.setFont("Helvetica-Bold", 12)
    c.drawString(0.75 * inch, height - 3.9 * inch, "Deductions")
    c.setFont("Helvetica", 12)
    c.drawString(0.75 * inch, height - 4.2 * inch, f"Federal Income Tax: ${_currency(fit)}")
    c.drawString(0.75 * inch, height - 4.5 * inch, f"Social Security (OASDI): ${_currency(fica)}")
    c.drawString(0.75 * inch, height - 4.8 * inch, f"State Income Tax: ${_currency(state_tax)}")

    c.setFont("Helvetica-Bold", 12)
    c.drawString(0.75 * inch, height - 5.1 * inch, f"Net Pay (Current): ${_currency(net_current)}")

    c.setFont("Helvetica-Oblique", 9)
    c.drawString(0.75 * inch, height - 5.9 * inch, "Synthetic paystub generated from loan inputs for OCR testing.")

    c.showPage()
    c.save()


def _generate_bank_transactions(rng: random.Random, monthly_income: float, ending_balance: float) -> Tuple[float, List[Dict[str, Any]]]:
    """Generate deterministic bank transactions with plausible totals."""
    transactions: List[Dict[str, Any]] = []
    base_date = date(2024, 4, 1)
    payroll_dates = [date(2024, 4, 30), date(2024, 5, 15)]
    payroll_amount = round(monthly_income / 2, 2)

    for payroll_date in payroll_dates:
        transactions.append(
            {
                "date": payroll_date.strftime("%Y-%m-%d"),
                "description": "Payroll Deposit",
                "amount": payroll_amount,
            }
        )

    for _ in range(16):
        day_offset = rng.randint(0, 59)
        transaction_date = base_date + timedelta(days=day_offset)
        if rng.random() > 0.45:
            amount = round(rng.uniform(20, 250), 2)
            description = "Debit Card Purchase"
            signed_amount = -amount
        else:
            amount = round(rng.uniform(50, 600), 2)
            description = "ACH Deposit"
            signed_amount = amount
        transactions.append(
            {
                "date": transaction_date.strftime("%Y-%m-%d"),
                "description": description,
                "amount": signed_amount,
            }
        )

    transactions.sort(key=lambda tx: tx["date"])
    total_change = sum(tx["amount"] for tx in transactions)
    begin_balance = ending_balance - total_change

    if begin_balance < 0:
        adjustment = abs(begin_balance) + 250
        transactions.insert(
            0,
            {
                "date": "2024-04-01",
                "description": "Opening Adjustment",
                "amount": adjustment,
            },
        )
        begin_balance = ending_balance - sum(tx["amount"] for tx in transactions)

    return round(begin_balance, 2), transactions


def _render_bank(target: Path, loan: LoanArtifacts, seed: int) -> None:
    """Render a two-page synthetic bank statement PDF."""
    rng = random.Random(seed)
    c = canvas.Canvas(str(target), pagesize=letter)
    width, height = letter
    asset_balance = float(loan.asset.get("avg_balance", 0.0))
    monthly_income = float(loan.employment.get("annual_income", 0.0)) / 12
    begin_balance, transactions = _generate_bank_transactions(rng, monthly_income, asset_balance)

    pages = math.ceil(len(transactions) / 10)
    for page_idx in range(pages):
        _watermark(c, width, height)
        c.setTitle(f"Bank Statement Synthetic - {loan.loan_id}")
        c.setFont("Helvetica-Bold", 16)
        c.drawString(0.75 * inch, height - 1 * inch, "Bank Statement - April/May 2024 (Synthetic)")
        c.setFont("Helvetica", 12)
        c.drawString(
            0.75 * inch,
            height - 1.4 * inch,
            f"Account Holder: {loan.borrower.get('first_name', '')} {loan.borrower.get('last_name', '')}",
        )
        c.drawString(0.75 * inch, height - 1.7 * inch, f"Statement Period: 2024-04-01 to 2024-05-31")
        c.drawString(0.75 * inch, height - 2.0 * inch, f"Beginning Balance: ${_currency(begin_balance)}")
        c.drawString(0.75 * inch, height - 2.3 * inch, f"Ending Balance: ${_currency(asset_balance)}")

        c.rect(0.65 * inch, height - 9.5 * inch, 7.0 * inch, 6.8 * inch, stroke=1, fill=0)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(0.75 * inch, height - 2.8 * inch, "Transactions")
        c.setFont("Helvetica", 11)
        c.drawString(0.75 * inch, height - 3.2 * inch, "Date")
        c.drawString(2.2 * inch, height - 3.2 * inch, "Description")
        c.drawRightString(7.3 * inch, height - 3.2 * inch, "Amount (USD)")
        c.line(0.75 * inch, height - 3.25 * inch, 7.55 * inch, height - 3.25 * inch)

        start = page_idx * 10
        end = start + 10
        page_transactions = transactions[start:end]
        y = height - 3.6 * inch
        c.setFont("Helvetica", 10)
        for tx in page_transactions:
            amount_text = f"${_currency(abs(tx['amount']))}"
            if tx["amount"] < 0:
                amount_text = f"-{amount_text}"
            c.drawString(0.75 * inch, y, tx["date"])
            c.drawString(2.2 * inch, y, tx["description"][:32])
            c.drawRightString(7.3 * inch, y, amount_text)
            c.line(0.75 * inch, y - 4, 7.55 * inch, y - 4)
            y -= 0.35 * inch

        c.setFont("Helvetica-Oblique", 9)
        c.drawString(0.75 * inch, 0.9 * inch, "Synthetic bank statement derived from loan inputs.")
        c.drawRightString(7.55 * inch, 0.9 * inch, f"Page {page_idx + 1} of {pages}")
        if page_idx == pages - 1:
            c.setFont("Helvetica-Bold", 12)
            c.drawRightString(
                7.55 * inch,
                1.2 * inch,
                f"Ending Balance: ${_currency(asset_balance)}",
            )
        c.showPage()

    c.save()


def target_paths(case_dir: Path) -> List[Path]:
    """Return desired output paths for the case."""
    return [
        case_dir / "w2_2024.pdf",
        case_dir / "paystub_may.pdf",
        case_dir / "bank_apr_may.pdf",
    ]


def render_case(case_dir: Path, loan: LoanArtifacts, base_seed: int, overwrite: bool) -> bool:
    """Render all documents for a specific loan case."""
    targets = target_paths(case_dir)
    existing = [path for path in targets if path.exists()]
    if existing and not overwrite:
        logger.info("Skipping {case}: documents already exist", case=case_dir.name)
        return False

    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)

    try:
        _render_w2(targets[0], loan)
        _render_paystub(targets[1], loan)
        digits = "".join(ch for ch in loan.loan_id if ch.isdigit()) or "0"
        case_seed = base_seed + int(digits)
        _render_bank(targets[2], loan, seed=case_seed)
    except Exception as exc:  # pragma: no cover - defensive CLI guard
        logger.exception("Rendering failed for {case}: {error}", case=case_dir.name, error=exc)
        return False

    return True


def process_cohort(root: Path, cohort: str, base_seed: int, overwrite: bool) -> Counter:
    """Render documents for every case in a cohort directory."""
    counts: Counter = Counter()
    cohort_dir = root / cohort
    if not cohort_dir.exists():
        logger.warning("Cohort directory missing: {dir}", dir=cohort_dir)
        return counts

    for case_dir in sorted(cohort_dir.iterdir()):
        if not case_dir.is_dir() or not case_dir.name.startswith("CASE"):
            continue

        loan = load_loan(case_dir)
        if loan is None:
            counts["files_skipped"] += 3
            continue

        rendered = render_case(case_dir, loan, base_seed=base_seed, overwrite=overwrite)
        if rendered:
            counts["files_written"] += 3
        else:
            counts["files_skipped"] += 3

    return counts


@app.command()
def main(
    root: Path = typer.Option(
        ...,
        "--root",
        exists=True,
        file_okay=False,
        dir_okay=True,
        help="Root directory containing cohort folders.",
    ),
    cohorts: Optional[str] = typer.Option(
        None, "--cohorts", help="Comma-separated list of cohort folders to process."
    ),
    seed: int = typer.Option(7, "--seed", help="Random seed for deterministic rendering."),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Overwrite existing PDFs (default: skip existing files)."
    ),
) -> None:
    """Render synthetic W-2, paystub, and bank statement PDFs for each loan case."""
    configure_logging()
    seed_everything(seed)

    try:
        cohort_list = parse_cohorts(root, cohorts)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        raise typer.Exit(code=1) from exc

    if not cohort_list:
        logger.error("No cohort folders found under {root}", root=root)
        raise typer.Exit(code=1)

    overall: Counter = Counter()
    for idx, cohort in enumerate(cohort_list):
        cohort_seed = seed + idx * 1000
        counts = process_cohort(root, cohort, base_seed=cohort_seed, overwrite=overwrite)
        overall.update(counts)
        logger.info(
            "Cohort {cohort}: files_written={written} files_skipped={skipped}",
            cohort=cohort,
            written=counts.get("files_written", 0),
            skipped=counts.get("files_skipped", 0),
        )

    logger.info(
        "Rendering complete: files_written={written} files_skipped={skipped}",
        written=overall.get("files_written", 0),
        skipped=overall.get("files_skipped", 0),
    )


if __name__ == "__main__":
    app()
