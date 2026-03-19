"""Intake fusion service that prioritizes ULAD XML and cross-checks OCR evidence.

Structured values are sourced from ``urla_ulad.xml`` (primary) while supporting
documents (W-2, paystub, bank statement) are OCR-processed to enrich
provenance. The resulting :class:`LoanFacts` payload feeds downstream validation
and AUS adapters in the AmeriSave AI demo.

Example:
    uvicorn services.intake.main:app --reload
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import fitz  # PyMuPDF
from fastapi import FastAPI, HTTPException
from loguru import logger
from lxml import etree
from PIL import Image
from pydantic import BaseModel
import pytesseract
from pytesseract import Output, TesseractNotFoundError

from services.lineage.schemas import LoanFacts


def _num_from_xml(text: Optional[str]) -> float:
    """Parse XML numeric strings like '307957.16' or '249,137.34' to float. No scaling."""
    if text is None:
        return 0.0
    s = str(text).strip().replace(",", "")
    if s.startswith("$"):
        s = s[1:]
    try:
        return float(s)
    except Exception:
        return 0.0


NAMESPACE = "urn:synthetic:ulad"
NSMAP = {"u": NAMESPACE}
MONEY_PATTERN = re.compile(r"\$?\s?([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})?)")
OCR_DPI = 220
DISAGREE_THRESHOLD = 0.15  # 15%
INTAKE_OCR = os.getenv("INTAKE_OCR", "on").lower() in {"on", "true", "1"}

PROVENANCE_SOURCE_XML = "urla_ulad.xml"
PROVENANCE_SOURCE_JSON = "loan.json"
PDF_HINTS = {
    "w2": ["wages", "box 1", "w-2"],
    "paystub_current": ["gross", "regular pay", "current"],
    "paystub_ytd": ["ytd", "year-to-date"],
    "bank": ["ending balance", "balance"],
}
PDF_FILENAMES = {
    "w2": "w2_2024.pdf",
    "paystub": "paystub_may.pdf",
    "bank": "bank_apr_may.pdf",
}

app = FastAPI(title="Intake Service")


class IntakeRequest(BaseModel):
    """Request body for intake runs."""

    folder: str


def _preferred_pdf(case_dir: Path, base_filename: str) -> Optional[Path]:
    """Return preferred PDF path (noisy variant if present)."""
    noisy_path = case_dir / base_filename.replace(".pdf", "_noisy.pdf")
    if noisy_path.exists():
        return noisy_path
    doc_path = case_dir / base_filename
    return doc_path if doc_path.exists() else None


def _to_money(value: str | float | None) -> Optional[float]:
    """Normalize various money formats to float.

    Example:
        _to_money("$12,345.67") -> 12345.67
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    match = MONEY_PATTERN.search(value)
    if not match:
        return None
    clean = match.group(1).replace(",", "")
    try:
        return round(float(clean), 2)
    except ValueError:
        return None


def _fmt_ratio(value: float | str | None) -> Optional[float]:
    """Round ratios to four decimals."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def _ul(root: etree._Element, xpath: str) -> List[etree._Element]:
    """Shortcut for ULAD namespace queries."""
    return root.xpath(xpath, namespaces=NSMAP)


def _parse_xml(case_dir: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Parse ULAD XML into structured facts and provenance."""
    xml_path = case_dir / PROVENANCE_SOURCE_XML
    if not xml_path.exists():
        raise FileNotFoundError(f"ULAD XML not found at {xml_path}")

    tree = etree.parse(str(xml_path))
    root = tree.getroot()
    provenance: List[Dict[str, Any]] = []

    def xp(expr: str) -> str:
        return root.xpath(expr, namespaces=NSMAP)

    def add_prov(key: str, value: Any) -> None:
        provenance.append(
            {
                "key": key,
                "value": value,
                "source_file": PROVENANCE_SOURCE_XML,
                "page": 1,
                "confidence": 1.0,
            }
        )

    borrower_el = _ul(root, "u:Borrower")[0]
    name_el = _ul(borrower_el, "u:Name")[0]
    borrower = {
        "first_name": name_el.get("first", ""),
        "last_name": name_el.get("last", ""),
        "dob": (_ul(borrower_el, "u:DOB")[0].text or "").strip(),
    }
    add_prov("borrower.first_name", borrower["first_name"])
    add_prov("borrower.last_name", borrower["last_name"])
    add_prov("borrower.dob", borrower["dob"])

    loan_el = _ul(root, "u:Loan")[0]
    fico_value = int(_num_from_xml(xp("string(//u:Loan/u:FICO)")))
    ltv_value = round(_num_from_xml(xp("string(//u:Loan/u:LTV)")), 4)
    dti_value = round(_num_from_xml(xp("string(//u:Loan/u:DTI)")), 4)
    loan_amount_value = round(_num_from_xml(xp("string(//u:Loan/u:LoanAmount)")), 2)
    product = {
        "program": (_ul(loan_el, "u:Program")[0].text or "").strip(),
        "fico": fico_value,
        "ltv": ltv_value,
        "dti": dti_value,
        "loan_amount": loan_amount_value,
    }
    add_prov("product.program", product["program"])
    add_prov("product.fico", product["fico"])
    add_prov("product.ltv", product["ltv"])
    add_prov("product.dti", product["dti"])
    add_prov("product.loan_amount", product["loan_amount"])

    incomes: List[Dict[str, Any]] = []
    for idx, employment_el in enumerate(_ul(root, "u:Income/u:Employment")):
        employment_type = employment_el.get("type", "unknown")
        annual_income = round(
            _num_from_xml(employment_el.xpath("string(u:AnnualIncome)", namespaces=NSMAP)), 2
        )
        monthly_income = round(annual_income / 12, 2)
        entry = {
            "type": employment_type,
            "annual_income": annual_income,
            "monthly_income": monthly_income,
            "employer": (_ul(employment_el, "u:Employer")[0].text or "").strip(),
            "source": PROVENANCE_SOURCE_XML,
        }
        incomes.append(entry)
        add_prov(f"incomes[{idx}].annual_income", annual_income)
        add_prov(f"incomes[{idx}].monthly_income", monthly_income)

    assets: List[Dict[str, Any]] = []
    for idx, asset_el in enumerate(_ul(root, "u:Assets/u:Asset")):
        balance = round(
            _num_from_xml(asset_el.xpath("string(u:AvgBalance)", namespaces=NSMAP)), 2
        )
        asset_entry = {
            "type": asset_el.get("type", "unknown"),
            "institution": (_ul(asset_el, "u:Institution")[0].text or "").strip(),
            "avg_balance": balance,
            "source": PROVENANCE_SOURCE_XML,
        }
        assets.append(asset_entry)
        add_prov(f"assets[{idx}].avg_balance", balance)

    liabilities: List[Dict[str, Any]] = []
    for idx, liability_el in enumerate(_ul(root, "u:Liabilities/u:Liability")):
        payment = round(
            _num_from_xml(liability_el.xpath("string(u:Payment)", namespaces=NSMAP)), 2
        )
        liability_entry = {
            "type": liability_el.get("type", "unknown"),
            "balance": round(
                _num_from_xml(liability_el.xpath("string(u:Balance)", namespaces=NSMAP)), 2
            ),
            "payment": payment,
            "source": PROVENANCE_SOURCE_XML,
        }
        liabilities.append(liability_entry)
        add_prov(f"liabilities[{idx}].payment", payment)

    property_el = _ul(root, "u:Property")[0]
    purchase_price_value = round(_num_from_xml(xp("string(//u:Property/u:PurchasePrice)")), 2)
    property_info = {
        "state": (_ul(property_el, "u:State")[0].text or "").strip(),
        "purchase_price": purchase_price_value,
        "source": PROVENANCE_SOURCE_XML,
    }
    add_prov("property.state", property_info["state"])
    add_prov("property.purchase_price", property_info["purchase_price"])

    borrower["state"] = property_info["state"]
    add_prov("borrower.state", borrower["state"])

    loan_id_xml = xp("string(//u:LoanID)").strip()
    if loan_id_xml:
        add_prov("loan_id.xml", loan_id_xml)
    ssn_seed = (_ul(root, "u:Borrower/u:SSNSeed")[0].text or "").strip()
    loan_id = loan_id_xml or ssn_seed or case_dir.name
    add_prov("loan_id", loan_id)

    parsed = {
        "loan_id": loan_id,
        "borrower": borrower,
        "incomes": incomes,
        "assets": assets,
        "liabilities": liabilities,
        "property": property_info,
        "product": {
            "fico": product["fico"],
            "ltv": product["ltv"],
            "dti": product["dti"],
            "loan_amount": product["loan_amount"],
            "program": product["program"],
        },
    }

    return parsed, provenance


def _ocr_pdf_all_text(pdf_path: Path) -> List[Dict[str, Any]]:
    """Extract lines of text with confidence values from a PDF."""
    lines: List[Dict[str, Any]] = []
    if not INTAKE_OCR:
        return lines
    with fitz.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc):
            pix = page.get_pixmap(dpi=OCR_DPI, alpha=False)
            mode = "RGB" if pix.n >= 3 else "L"
            image = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
            try:
                data = pytesseract.image_to_data(image, output_type=Output.DICT)
            except TesseractNotFoundError as exc:
                raise
            line_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
            for i in range(len(data["text"])):
                text = data["text"][i].strip()
                if not text:
                    continue
                conf = float(data["conf"][i]) if data["conf"][i] not in {"-1", ""} else 0.0
                line_id = (data["block_num"][i], data["line_num"][i])
                entry = line_map.setdefault(
                    line_id,
                    {"words": [], "conf": [], "page": page_idx + 1},
                )
                entry["words"].append(text)
                entry["conf"].append(conf)
            for entry in line_map.values():
                text = " ".join(entry["words"])
                avg_conf = sum(entry["conf"]) / len(entry["conf"]) if entry["conf"] else 0.0
                lines.append({"text": text, "confidence": avg_conf, "page": entry["page"]})
    return lines


def _extract_bank_ending_balance_text(pdf_path: Path) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
    """Extract ending balance via native text to avoid OCR noise."""
    last_value: Optional[float] = None
    last_provenance: Optional[Dict[str, Any]] = None
    with fitz.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if not text:
                continue
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if "ending balance" not in stripped.lower():
                    continue
                for match in MONEY_PATTERN.finditer(stripped):
                    raw_value = match.group(1).replace(",", "")
                    try:
                        amount = round(float(raw_value), 2)
                    except ValueError:
                        continue
                    last_value = amount
                    last_provenance = {
                        "value": amount,
                        "source_file": pdf_path.name,
                        "page": page_number,
                        "confidence": 0.99,
                        "detail": "ending_balance_text",
                    }
    return last_value, last_provenance


def _ocr_pdf_first_money(
    pdf_path: Path, hints: Iterable[str]
) -> Tuple[Optional[float], Optional[Dict[str, Any]], bool]:
    """Extract the first money amount from lines containing provided hints."""
    if not INTAKE_OCR:
        return None, {"source_file": "OCR", "error": "ocr_disabled_or_unavailable", "confidence": 0.0}, False
    hints_lower = [hint.lower() for hint in hints]
    is_bank_context = pdf_path.name.lower().startswith("bank_") or any("ending balance" in hint for hint in hints_lower)
    if is_bank_context:
        bank_value, bank_provenance = _extract_bank_ending_balance_text(pdf_path)
        if bank_value is not None and bank_provenance is not None:
            return bank_value, bank_provenance, True
    try:
        lines = _ocr_pdf_all_text(pdf_path)
    except TesseractNotFoundError:
        return None, {"source_file": "OCR", "error": "ocr_disabled_or_unavailable", "confidence": 0.0}, False
    if not lines:
        return None, None, False
    page_lines: Dict[int, List[Dict[str, Any]]] = {}
    for entry in lines:
        page_lines.setdefault(entry["page"], []).append(entry)

    global_fallback: Optional[Tuple[float, Dict[str, Any]]] = None
    for page in sorted(page_lines):
        entries = page_lines[page]
        page_text = " ".join(e["text"] for e in entries)
        page_confidence = max((e["confidence"] for e in entries), default=0.0)
        page_conf_score = page_confidence / 100.0 if page_confidence else 0.6
        page_values: List[float] = []
        small_value_note: Optional[Dict[str, Any]] = None
        page_had_hint = False

        for idx, entry in enumerate(entries):
            lower = entry["text"].lower()
            if not any(hint in lower for hint in hints_lower):
                continue
            page_had_hint = True
            window = entries[idx : min(idx + 3, len(entries))]
            for lookahead in window:
                match = MONEY_PATTERN.search(lookahead["text"])
                if not match:
                    continue
                value = _to_money(match.group(0))
                if value is None:
                    continue
                provenance = {
                    "value": value,
                    "source_file": pdf_path.name,
                    "page": page,
                    "confidence": max(lookahead["confidence"], 0.0) / 100.0,
                }
                if value < 300.0:
                    provenance["detail"] = "ocr_unreliable_small_value"
                    provenance["confidence"] = 0.2
                    if small_value_note is None:
                        small_value_note = provenance
                    continue
                return value, provenance, True

        if page_text:
            for match in MONEY_PATTERN.finditer(page_text):
                raw_value = match.group(1).replace(",", "")
                try:
                    amount = round(float(raw_value), 2)
                except ValueError:
                    continue
                if amount >= 300.0:
                    page_values.append(amount)

        if page_had_hint:
            if page_values:
                page_max = max(page_values)
                provenance = {
                    "value": page_max,
                    "source_file": pdf_path.name,
                    "page": page,
                    "confidence": page_conf_score,
                    "detail": "fallback_max_currency_on_page",
                }
                return page_max, provenance, True
            if small_value_note:
                return None, small_value_note, False

        if page_values:
            page_max = max(page_values)
            if global_fallback is None or page_max > global_fallback[0]:
                provenance = {
                    "value": page_max,
                    "source_file": pdf_path.name,
                    "page": page,
                    "confidence": page_conf_score,
                    "detail": "fallback_max_currency_on_page",
                }
                global_fallback = (page_max, provenance)

    if global_fallback:
        value, provenance = global_fallback
        return value, provenance, True
    return None, None, False


def _compare_and_flag(xml_value: float, ocr_value: Optional[float]) -> bool:
    """Return True if values differ more than the defined threshold."""
    if ocr_value is None:
        return False
    denominator = max(abs(xml_value), 1e-6)
    delta = abs(xml_value - ocr_value) / denominator
    return delta > DISAGREE_THRESHOLD


def _gather_ocr_provenance(
    case_dir: Path,
) -> Tuple[Dict[str, float], List[Dict[str, Any]], Dict[str, str]]:
    """Extract numeric hints from supporting PDFs."""
    ocr_values: Dict[str, float] = {}
    provenance: List[Dict[str, Any]] = []
    status: Dict[str, str] = {"income": "unavailable", "assets": "unavailable"}
    disabled_logged = False

    def append_note(note: Dict[str, Any]) -> None:
        provenance.append(note)

    def note_disabled() -> None:
        nonlocal disabled_logged
        if not disabled_logged:
            append_note({"source_file": "OCR", "error": "ocr_disabled_or_unavailable", "confidence": 0.0})
            disabled_logged = True

    w2_path = _preferred_pdf(case_dir, PDF_FILENAMES["w2"])
    if w2_path:
        wages, prov, reliable = _ocr_pdf_first_money(w2_path, PDF_HINTS["w2"])
        if prov:
            if prov.get("error"):
                note_disabled()
                status["income"] = "disabled"
            else:
                prov_entry = {
                    "key": "incomes[0].annual_income.ocr",
                    "value": prov.get("value"),
                    "source_file": prov.get("source_file"),
                    "page": prov.get("page"),
                    "confidence": prov.get("confidence", 0.0),
                }
                if prov.get("detail"):
                    prov_entry["detail"] = prov["detail"]
                append_note(prov_entry)
                if reliable and wages is not None:
                    ocr_values["w2_annual_income"] = wages
                    status["income"] = "ok"
                elif prov.get("detail") == "ocr_unreliable_small_value":
                    status["income"] = "ocr_unreliable_small_value"
        elif wages is None and status["income"] == "unavailable":
            status["income"] = "ocr_unavailable"
    else:
        logger.warning("W-2 PDF missing for case {case}", case=case_dir.name)

    paystub_path = _preferred_pdf(case_dir, PDF_FILENAMES["paystub"])
    if paystub_path:
        gross_current, prov_current, reliable_current = _ocr_pdf_first_money(paystub_path, PDF_HINTS["paystub_current"])
        if prov_current:
            if prov_current.get("error"):
                note_disabled()
                status["income"] = "disabled"
            else:
                append_note(
                    {
                        "key": "incomes[0].paystub_gross_current",
                        "value": prov_current.get("value"),
                        "source_file": prov_current.get("source_file"),
                        "page": prov_current.get("page"),
                        "confidence": prov_current.get("confidence", 0.0),
                        **({"detail": prov_current["detail"]} if prov_current.get("detail") else {}),
                    }
                )
                if reliable_current and gross_current is not None and "w2_annual_income" not in ocr_values:
                    # use paystub as fallback income evidence
                    ocr_values["paystub_gross_current"] = gross_current
                    if status["income"] != "ok":
                        status["income"] = "ok"
                elif prov_current.get("detail") == "ocr_unreliable_small_value" and status["income"] != "ok":
                    status["income"] = "ocr_unreliable_small_value"
        gross_ytd, prov_ytd, reliable_ytd = _ocr_pdf_first_money(paystub_path, PDF_HINTS["paystub_ytd"])
        if prov_ytd:
            if prov_ytd.get("error"):
                note_disabled()
                status["income"] = "disabled"
            else:
                append_note(
                    {
                        "key": "incomes[0].paystub_gross_ytd",
                        "value": prov_ytd.get("value"),
                        "source_file": prov_ytd.get("source_file"),
                        "page": prov_ytd.get("page"),
                        "confidence": prov_ytd.get("confidence", 0.0),
                        **({"detail": prov_ytd["detail"]} if prov_ytd.get("detail") else {}),
                    }
                )
                if reliable_ytd and gross_ytd is not None:
                    ocr_values["paystub_gross_ytd"] = gross_ytd
    else:
        logger.warning("Paystub PDF missing for case {case}", case=case_dir.name)

    bank_path = _preferred_pdf(case_dir, PDF_FILENAMES["bank"])
    if bank_path:
        ending_balance, prov_bank, reliable_bank = _ocr_pdf_first_money(bank_path, PDF_HINTS["bank"])
        if prov_bank:
            if prov_bank.get("error"):
                note_disabled()
                status["assets"] = "disabled"
            else:
                append_note(
                    {
                        "key": "assets[0].avg_balance.ocr",
                        "value": prov_bank.get("value"),
                        "source_file": prov_bank.get("source_file"),
                        "page": prov_bank.get("page"),
                        "confidence": prov_bank.get("confidence", 0.0),
                        **({"detail": prov_bank["detail"]} if prov_bank.get("detail") else {}),
                    }
                )
                if reliable_bank and ending_balance is not None:
                    ocr_values["bank_ending_balance"] = ending_balance
                    status["assets"] = "ok"
                elif prov_bank.get("detail") == "ocr_unreliable_small_value":
                    status["assets"] = "ocr_unreliable_small_value"
        elif ending_balance is None and status["assets"] == "unavailable":
            status["assets"] = "ocr_unavailable"
    else:
        logger.warning("Bank PDF missing for case {case}", case=case_dir.name)

    return ocr_values, provenance, status


def parse_case(folder: Path) -> LoanFacts:
    """Convert a case folder into LoanFacts."""
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Case folder not found: {folder}")

    canonical_path = folder / PROVENANCE_SOURCE_JSON
    if not canonical_path.exists():
        raise FileNotFoundError(f"Canonical loan.json not found at {canonical_path}")
    with canonical_path.open("r", encoding="utf-8") as handle:
        canonical_data = json.load(handle)

    xml_data, xml_provenance = _parse_xml(folder)
    ocr_values, ocr_provenance, ocr_status = _gather_ocr_provenance(folder)

    xml_loan_id = xml_data["loan_id"]
    canonical_loan_id = canonical_data.get("loan_id", xml_loan_id)
    provenance = xml_provenance + ocr_provenance
    if canonical_loan_id != xml_loan_id:
        logger.info(
            "Loan ID mismatch between XML and JSON | xml={xml_id} json={json_id}",
            xml_id=xml_loan_id,
            json_id=canonical_loan_id,
        )
        provenance.append(
            {
                "key": "loan_id.discrepancy",
                "value": {"xml": xml_loan_id, "json": canonical_loan_id},
                "source_file": PROVENANCE_SOURCE_JSON,
                "page": 1,
                "confidence": 1.0,
            }
        )
    xml_data["loan_id"] = canonical_loan_id

    provenance.append(
        {
            "key": "loan_id.canonical",
            "value": canonical_loan_id,
            "source_file": PROVENANCE_SOURCE_JSON,
            "page": 1,
            "confidence": 1.0,
        }
    )

    # Evaluate disagreements for logging visibility.
    income_status = ocr_status.get("income")
    if income_status == "ok" and xml_data["incomes"] and "w2_annual_income" in ocr_values:
        xml_annual = xml_data["incomes"][0]["annual_income"]
        if _compare_and_flag(xml_annual, ocr_values["w2_annual_income"]):
            logger.warning(
                "W-2 OCR mismatch for {loan}: xml={xml} ocr={ocr}",
                loan=xml_data["loan_id"],
                xml=xml_annual,
                ocr=ocr_values["w2_annual_income"],
            )
    elif income_status and income_status != "ok":
        logger.info(
            "Income OCR unavailable or unreliable for {loan}: status={status}",
            loan=xml_data["loan_id"],
            status=income_status,
        )

    assets_status = ocr_status.get("assets")
    if assets_status == "ok" and xml_data["assets"] and "bank_ending_balance" in ocr_values:
        xml_assets = xml_data["assets"][0]["avg_balance"]
        if _compare_and_flag(xml_assets, ocr_values["bank_ending_balance"]):
            logger.warning(
                "Bank OCR mismatch for {loan}: xml={xml} ocr={ocr}",
                loan=xml_data["loan_id"],
                xml=xml_assets,
                ocr=ocr_values["bank_ending_balance"],
            )
    elif assets_status and assets_status != "ok":
        logger.info(
            "Asset OCR unavailable or unreliable for {loan}: status={status}",
            loan=xml_data["loan_id"],
            status=assets_status,
        )

    loan_facts = LoanFacts(
        loan_id=xml_data["loan_id"],
        borrower=xml_data["borrower"],
        incomes=xml_data["incomes"],
        assets=xml_data["assets"],
        liabilities=xml_data["liabilities"],
        property=xml_data["property"],
        product=xml_data["product"],
        provenance=provenance,
    )

    return loan_facts


@app.post("/intake/run")
async def intake_run(request: IntakeRequest) -> Any:
    """Run intake for a case folder and return LoanFacts."""
    folder = Path(request.folder).expanduser()
    try:
        loan_facts = parse_case(folder)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Intake processing failed for {folder}", folder=folder)
        raise HTTPException(status_code=500, detail="Intake processing failed.") from exc
    return json.loads(loan_facts.model_dump_json())


def _main_cli() -> None:
    """Local CLI entrypoint for quick verification."""
    parser = argparse.ArgumentParser(description="Parse a single case folder into LoanFacts.")
    parser.add_argument("--folder", required=True, help="Path to the case folder (e.g., data/synth/A/CASE0001).")
    args = parser.parse_args()

    folder = Path(args.folder).expanduser()
    try:
        loan_facts = parse_case(folder)
    except Exception as exc:  # pragma: no cover - CLI convenience
        logger.error("Failed to parse case {folder}: {error}", folder=folder, error=exc)
        raise SystemExit(1) from exc

    logger.info(
        "Parsed loan {loan_id} | provenance entries={count}",
        loan_id=loan_facts.loan_id,
        count=len(loan_facts.provenance),
    )


if __name__ == "__main__":
    _main_cli()
