"""Core lineage schemas shared across the AmeriSave AI demo services.

These Pydantic models capture the artifacts emitted by the doc-to-decision
pipeline: extracted facts, validation outcomes, AUS-shaped payloads, final
decisions, and the underwriter brief. Downstream services (API, UI, lineage DB)
will import these definitions for consistent serialization.
"""
from __future__ import annotations

from typing import Any, Literal, Dict, List

from pydantic import BaseModel, ConfigDict, Field


class Model(BaseModel):
    """Shared base model ensuring alias-aware population."""

    model_config = ConfigDict(populate_by_name=True)


class LoanFacts(Model):
    """Structured facts extracted from a synthetic loan folder.

    Example:
        LoanFacts(
            loan_id="LN123",
            borrower={"name": "Jane Doe"},
            incomes=[{"type": "w2", "amount": 8500}],
            assets=[{"type": "checking", "balance": 12000}],
            liabilities=[{"type": "student_loan", "balance": 4000}],
            property={"address": "123 Main St"},
            product={"type": "conventional"},
            provenance=[{"source_file": "1003.xml", "page": 1, "confidence": 0.98}],
        )
    """

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    loan_id: str
    borrower: Dict[str, Any]
    incomes: List[Dict[str, Any]]
    assets: List[Dict[str, Any]]
    liabilities: List[Dict[str, Any]]
    property: Dict[str, Any]
    product: Dict[str, Any]
    provenance: List[Dict[str, Any]]


class ValidationCheck(Model):
    """Single validation check outcome from the rule engine."""

    code: str
    pass_: bool = Field(
        alias="pass",
        serialization_alias="pass",
        description="Whether the validation passed.",
    )
    detail: str | None = None


class ValidationResult(Model):
    """Collection of validation checks and resulting conditions for a loan."""

    loan_id: str
    checks: List[ValidationCheck]
    score: float
    conditions: List[Dict[str, Any]]


class AUSPayload(Model):
    """DU/LPA-shaped payload ready for submission to an automated underwriting system."""

    loan_id: str
    borrower_summary: Dict[str, Any]
    income_calc: Dict[str, Any]
    assets_calc: Dict[str, Any]
    collateral: Dict[str, Any]
    program: str
    flags: List[str]


class Decision(Model):
    """Final decision summary with adverse-action traceability."""

    loan_id: str
    decision: Literal["approve", "deny", "counteroffer"]
    reasons: List[Dict[str, str]]
    trace: List[Dict[str, str]]


class Brief(Model):
    """Markdown brief handed to the underwriter."""

    loan_id: str
    markdown: str


def _demo_instances() -> List[BaseModel]:
    """Seed deterministic instances for the __main__ demo block."""
    loan_facts = LoanFacts(
        loan_id="LN-0001",
        borrower={"name": "Alex Borrower", "fico": 742},
        incomes=[{"type": "base", "amount": 8200.0, "source": "w2.pdf"}],
        assets=[{"type": "checking", "balance": 25000.0}],
        liabilities=[{"type": "auto_loan", "balance": 8000.0, "payment": 320.0}],
        property={"state": "CA", "value": 540000.0},
        product={"program": "30yr_fixed", "rate": 6.25},
        provenance=[
            {"source_file": "1003.xml", "page": 1, "confidence": 0.99},
            {"source_file": "w2.pdf", "page": 2, "confidence": 0.97},
        ],
    )

    validation_result = ValidationResult(
        loan_id="LN-0001",
        checks=[
            ValidationCheck(code="DTI_UNDER_50", pass_=True, detail="Back-end DTI 38.5%"),
            ValidationCheck(code="LTV_UNDER_80", pass_=False, detail="Computed LTV 81.2%"),
        ],
        score=0.72,
        conditions=[
            {"code": "COND-RESERVES", "label": "Document 2 months reserves", "severity": "medium"},
            {"code": "COND-APPRAISAL", "label": "Review appraisal adjustments", "severity": "high"},
        ],
    )

    aus_payload = AUSPayload(
        loan_id="LN-0001",
        borrower_summary={"fico": 742, "dti": 0.385, "ltv": 0.812},
        income_calc={"base": 8200.0, "overtime": 0.0, "stability_flag": True},
        assets_calc={"liquid": 25000.0, "reserves_months": 4.1},
        collateral={"state": "CA", "type": "single_family"},
        program="DU-30YR-FXD",
        flags=["LTV_HIGH"],
    )

    decision = Decision(
        loan_id="LN-0001",
        decision="counteroffer",
        reasons=[
            {"code": "LTV_HIGH", "text": "Loan-to-value exceeds 80% threshold."},
            {"code": "RESERVES_LOW", "text": "Liquid reserves under guideline: needs >5 months."},
        ],
        trace=[
            {"step": "validation", "evidence": "LTV_UNDER_80 failed"},
            {"step": "policy", "evidence": "Counteroffer with reserves condition"},
        ],
    )

    brief = Brief(
        loan_id="LN-0001",
        markdown=(
            "# AmeriSave AI Underwriter Brief\n\n"
            "- Borrower FICO: 742\n"
            "- DTI: 38.5%\n"
            "- Conditions: Appraisal review, reserves verification\n"
        ),
    )

    return [loan_facts, validation_result, aus_payload, decision, brief]


if __name__ == "__main__":
    instances = _demo_instances()
    for model in instances:
        dump = model.model_dump_json(indent=2)
        print(f"{model.__class__.__name__} sample:")
        print(dump)
        print("-" * 40)

    schema_default_keys = ValidationCheck.model_json_schema()["properties"].keys()
    schema_alias_keys = ValidationCheck.model_json_schema(by_alias=True)["properties"].keys()
    print("ValidationCheck schema keys (default):", list(schema_default_keys))
    print("ValidationCheck schema keys (alias):", list(schema_alias_keys))

    alias_dump = ValidationCheck(code="DOCS_OK", pass_=False).model_dump_json(by_alias=True, indent=2)
    print("ValidationCheck alias dump:")
    print(alias_dump)

    loan_facts_model = instances[0]
    print("LoanFacts schema title:", loan_facts_model.model_json_schema()["title"])
