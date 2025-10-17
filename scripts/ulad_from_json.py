"""Create ULAD-like XML documents from synthetic loan JSON files.

This script translates ``loan.json`` artifacts produced by ``make_synth_cohort.py``
into deterministic ULAD-shaped XML (non-production) for downstream demo services.

Example:
    python3 scripts/ulad_from_json.py --root data/synth --cohorts A,B --overwrite
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer
from loguru import logger
from lxml import etree

NAMESPACE = "urn:synthetic:ulad"
NSMAP = {None: NAMESPACE}

REQUIRED_KEYS = ["borrower", "product", "property"]
PROGRAM_MAP = {
    "30yr_fixed": "CONF_30YR_FIXED",
}

app = typer.Typer(add_completion=False, no_args_is_help=True)


def configure_logging() -> None:
    """Configure structured logging."""
    logger.remove()
    logger.add(sys.stderr, format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}", level="INFO")


def parse_cohorts(root: Path, cohort_str: Optional[str]) -> List[str]:
    """Resolve cohorts from CLI input or directory contents."""
    if cohort_str:
        cohorts = [token.strip() for token in cohort_str.split(",") if token.strip()]
        return cohorts

    if not root.exists():
        raise FileNotFoundError(f"Root directory {root} not found.")

    return sorted([p.name for p in root.iterdir() if p.is_dir()])


def load_json(path: Path) -> Dict[str, Any]:
    """Load JSON data from disk."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_payload(payload: Dict[str, Any]) -> bool:
    """Validate presence of required top-level keys."""
    missing = [key for key in REQUIRED_KEYS if key not in payload]
    if missing:
        logger.warning("Skipping loan {loan_id}: missing keys {missing}", loan_id=payload.get("loan_id"), missing=missing)
        return False
    return True


def format_money(value: Any) -> str:
    """Format currency values to two decimals."""
    return f"{float(value):.2f}"


def format_ratio(value: Any) -> str:
    """Format ratio fields with up to four decimals."""
    decimal_value = Decimal(str(value)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    text = format(decimal_value, "f")
    if "." not in text:
        return f"{text}.00"
    head, tail = text.split(".")
    tail = tail.rstrip("0")
    if len(tail) < 2:
        tail = tail.ljust(2, "0")
    return f"{head}.{tail}" if tail else f"{head}.00"


def ensure_overwrite(path: Path, overwrite: bool) -> bool:
    """Return True if writing is allowed for the path."""
    if path.exists() and not overwrite:
        logger.info("Skipping existing XML (use --overwrite): {path}", path=path)
        return False
    return True


def map_program(product: Dict[str, Any]) -> str:
    """Map product type to synthetic ULAD program code."""
    product_type = product.get("type", "")
    return PROGRAM_MAP.get(product_type, product_type.upper())


def append_borrower(root: etree.Element, borrower: Dict[str, Any]) -> None:
    """Append borrower section."""
    borrower_el = etree.SubElement(root, "Borrower")
    name_el = etree.SubElement(borrower_el, "Name")
    name_el.set("first", borrower.get("first_name", ""))
    name_el.set("last", borrower.get("last_name", ""))

    dob_el = etree.SubElement(borrower_el, "DOB")
    dob_el.text = borrower.get("dob", "")

    ssn_el = etree.SubElement(borrower_el, "SSNSeed")
    ssn_el.text = borrower.get("ssn_seed", "")


def append_loan(root: etree.Element, product: Dict[str, Any]) -> None:
    """Append loan details."""
    loan_el = etree.SubElement(root, "Loan")

    program_el = etree.SubElement(loan_el, "Program")
    program_el.text = map_program(product)

    fico_el = etree.SubElement(loan_el, "FICO")
    fico_el.text = str(product.get("fico", ""))

    ltv_el = etree.SubElement(loan_el, "LTV")
    ltv_el.text = format_ratio(product.get("ltv", 0))

    dti_el = etree.SubElement(loan_el, "DTI")
    dti_el.text = format_ratio(product.get("dti", 0))

    amount_el = etree.SubElement(loan_el, "LoanAmount")
    amount_el.set("currency", "USD")
    amount_el.text = format_money(product.get("loan_amount", 0))


def append_income(root: etree.Element, employment: List[Dict[str, Any]]) -> None:
    """Append income/employment entries."""
    if not employment:
        return

    income_el = etree.SubElement(root, "Income")
    for job in employment:
        emp_el = etree.SubElement(income_el, "Employment")
        emp_el.set("type", job.get("type", ""))

        employer_el = etree.SubElement(emp_el, "Employer")
        employer_el.text = job.get("employer", "")

        annual_el = etree.SubElement(emp_el, "AnnualIncome")
        annual_el.set("currency", "USD")
        annual_el.text = format_money(job.get("annual_income", 0))

        start_el = etree.SubElement(emp_el, "StartDate")
        start_el.text = job.get("start_date", "")


def append_assets(root: etree.Element, assets: List[Dict[str, Any]]) -> None:
    """Append asset entries."""
    if not assets:
        return

    assets_el = etree.SubElement(root, "Assets")
    for asset in assets:
        asset_el = etree.SubElement(assets_el, "Asset")
        asset_el.set("type", asset.get("type", ""))

        institution_el = etree.SubElement(asset_el, "Institution")
        institution_el.text = asset.get("institution", "")

        balance_el = etree.SubElement(asset_el, "AvgBalance")
        balance_el.set("currency", "USD")
        balance_el.text = format_money(asset.get("avg_balance", 0))


def append_liabilities(root: etree.Element, liabilities: List[Dict[str, Any]]) -> None:
    """Append liability entries."""
    if not liabilities:
        return

    liabilities_el = etree.SubElement(root, "Liabilities")
    for liability in liabilities:
        liability_el = etree.SubElement(liabilities_el, "Liability")
        liability_el.set("type", liability.get("type", ""))

        balance_el = etree.SubElement(liability_el, "Balance")
        balance_el.set("currency", "USD")
        balance_el.text = format_money(liability.get("balance", 0))

        payment_el = etree.SubElement(liability_el, "Payment")
        payment_el.set("currency", "USD")
        payment_el.text = format_money(liability.get("payment", 0))


def append_property(root: etree.Element, property_data: Dict[str, Any]) -> None:
    """Append property details."""
    property_el = etree.SubElement(root, "Property")

    state_el = etree.SubElement(property_el, "State")
    state_el.text = property_data.get("state", "")

    price_el = etree.SubElement(property_el, "PurchasePrice")
    price_el.set("currency", "USD")
    price_el.text = format_money(property_data.get("purchase_price", 0))


def append_labels(root: etree.Element, labels: Dict[str, Any]) -> None:
    """Append eligibility labels, conditions, and adverse reasons."""
    labels_el = etree.SubElement(root, "Labels")

    eligibility_el = etree.SubElement(labels_el, "Eligibility")
    eligibility_el.text = labels.get("eligibility", "")

    conditions = labels.get("conditions", [])
    if conditions:
        conditions_el = etree.SubElement(labels_el, "Conditions")
        for code in conditions:
            condition_el = etree.SubElement(conditions_el, "Condition")
            condition_el.set("code", str(code))

    adverse_reasons = labels.get("adverse_reasons", [])
    if adverse_reasons:
        adverse_el = etree.SubElement(labels_el, "AdverseReasons")
        for reason in adverse_reasons:
            code = reason["code"] if isinstance(reason, dict) else str(reason)
            reason_el = etree.SubElement(adverse_el, "Reason")
            reason_el.set("code", code)


def build_xml_tree(payload: Dict[str, Any]) -> etree.ElementTree:
    """Convert JSON payload to ULAD-like XML tree."""
    root = etree.Element("ULAD", nsmap=NSMAP)
    loan_id_el = etree.SubElement(root, "LoanID")
    loan_id_el.text = str(payload.get("loan_id", ""))
    append_borrower(root, payload["borrower"])
    append_loan(root, payload["product"])
    append_income(root, payload.get("employment", []))
    append_assets(root, payload.get("assets", []))
    append_liabilities(root, payload.get("liabilities", []))
    append_property(root, payload["property"])
    append_labels(root, payload.get("labels", {}))
    return etree.ElementTree(root)


def write_xml(tree: etree.ElementTree, output_path: Path) -> None:
    """Persist XML tree to disk with pretty printing."""
    xml_bytes = etree.tostring(tree, encoding="UTF-8", xml_declaration=False, pretty_print=True)
    comment = b"<!-- SYNTHETIC ULAD-LIKE; NOT FOR PRODUCTION -->"
    content = b"\n".join([comment, xml_bytes])
    output_path.write_bytes(content)


def process_case(case_path: Path, overwrite: bool) -> bool:
    """Process a single case and write ULAD XML."""
    json_path = case_path / "loan.json"
    xml_path = case_path / "urla_ulad.xml"

    if not json_path.exists():
        logger.warning("Missing loan.json for case {case}", case=case_path.name)
        return False

    if not ensure_overwrite(xml_path, overwrite):
        return False

    try:
        payload = load_json(json_path)
    except json.JSONDecodeError as exc:
        logger.warning("Invalid JSON for case {case}: {error}", case=case_path.name, error=exc)
        return False
    if not validate_payload(payload):
        return False

    try:
        xml_tree = build_xml_tree(payload)
        write_xml(xml_tree, xml_path)
    except etree.LxmlError as exc:
        logger.warning("XML build failed for case {case}: {error}", case=case_path.name, error=exc)
        return False

    return True


def process_cohort(root: Path, cohort: str, overwrite: bool) -> Counter:
    """Process all cases within a cohort directory."""
    counts: Counter = Counter()
    cohort_dir = root / cohort
    if not cohort_dir.exists():
        logger.warning("Cohort directory missing: {dir}", dir=cohort_dir)
        return counts

    for case_dir in sorted(cohort_dir.iterdir()):
        if not case_dir.is_dir() or not case_dir.name.startswith("CASE"):
            continue

        success = process_case(case_dir, overwrite)
        if success:
            counts["success"] += 1
        else:
            counts["skipped"] += 1
    return counts


@app.command()
def main(
    root: Path = typer.Option(..., "--root", exists=True, file_okay=False, dir_okay=True, help="Root directory containing cohort folders."),
    cohorts: Optional[str] = typer.Option(None, "--cohorts", help="Comma-separated list of cohort folders to process."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing XML files."),
) -> None:
    """Generate ULAD-like XML from synthetic loan JSON payloads."""
    configure_logging()
    try:
        cohort_list = parse_cohorts(root, cohorts)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        raise typer.Exit(code=1) from exc

    if not cohort_list:
        logger.error("No cohort folders found under {root}", root=root)
        raise typer.Exit(code=1)

    overall_counts: Counter = Counter()
    for cohort in cohort_list:
        counts = process_cohort(root, cohort, overwrite)
        overall_counts += counts
        logger.info(
            "Cohort {cohort}: success={success} skipped={skipped}",
            cohort=cohort,
            success=counts.get("success", 0),
            skipped=counts.get("skipped", 0),
        )

    logger.info(
        "ULAD generation complete: total_success={success} total_skipped={skipped}",
        success=overall_counts.get("success", 0),
        skipped=overall_counts.get("skipped", 0),
    )


if __name__ == "__main__":
    app()
