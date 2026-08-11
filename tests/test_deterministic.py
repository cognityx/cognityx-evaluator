from __future__ import annotations

from conftest import finance_record

from cognityx_evaluator.contracts import DimensionStatus
from cognityx_evaluator.deterministic import evaluate_deterministically


def _exact_record() -> dict:
    return {
        "record_id": "generic-identifier",
        "question": "Which control identifier applies?",
        "gold_reference": "The control identifier is ZX-42.",
        "source_evidence": {"text": "Use control identifier ZX-42."},
        "answer_requirements": {
            "requirements": [
                {
                    "requirement_id": "control_identifier",
                    "value_type": "identifier",
                }
            ]
        },
        "source_answerability": {
            "requirement_bindings": [
                {
                    "requirement_id": "control_identifier",
                    "value_type": "identifier",
                    "expected_value": "ZX-42",
                }
            ]
        },
    }


def test_exact_identifier_passes_and_near_identifier_fails():
    passed = evaluate_deterministically(_exact_record(), "ZX-42")
    failed = evaluate_deterministically(_exact_record(), "ZX-420")

    assert passed.answer_correctness is DimensionStatus.PASSED
    assert passed.required_fact_completeness is DimensionStatus.PASSED
    assert failed.answer_correctness is DimensionStatus.FAILED
    assert "exact_identifier_violation" in failed.reason_codes


def test_numeric_value_is_bound_to_declared_role_and_unit():
    record = finance_record()
    passed = evaluate_deterministically(
        record,
        "Two approvals are required from the cost centre owner and regional "
        "finance controller.",
    )
    wrong = evaluate_deterministically(
        record,
        "Three approvals are required from the cost centre owner and regional "
        "finance controller.",
    )

    assert passed.answer_correctness is DimensionStatus.PASSED
    assert passed.required_fact_completeness is DimensionStatus.PASSED
    assert wrong.answer_correctness is DimensionStatus.FAILED
    assert "numeric_role_binding_failed" in wrong.reason_codes


def test_complete_set_keeps_correct_but_incomplete_representable():
    decision = evaluate_deterministically(
        finance_record(),
        "Two approvals are required from the cost centre owner.",
    )

    assert decision.answer_correctness is DimensionStatus.PASSED
    assert decision.required_fact_completeness is DimensionStatus.FAILED
    assert "missing_required_members" in decision.reason_codes


def test_required_qualifier_is_checked_without_domain_dictionary():
    record = _exact_record()
    record["answer_requirements"]["requirements"][0]["required_qualifiers"] = [
        {"canonical_text": "temporary", "match_policy": "exact_phrase"}
    ]
    decision = evaluate_deterministically(record, "ZX-42")

    assert decision.required_fact_completeness is DimensionStatus.FAILED
    assert "missing_mandatory_qualifier" in decision.reason_codes


def test_factually_correct_but_source_unfaithful_remains_representable():
    decision = evaluate_deterministically(
        finance_record(),
        (
            "Two approvals are required from the cost centre owner and regional "
            "finance controller; the procurement director must approve too."
        ),
    )

    assert decision.answer_correctness is DimensionStatus.PASSED
    assert decision.required_fact_completeness is DimensionStatus.PASSED
    assert decision.source_faithfulness is DimensionStatus.FAILED
    assert decision.unsupported_claims == ("the procurement director must approve",)


def test_explicit_contradiction_is_fatal():
    decision = evaluate_deterministically(
        finance_record(),
        "No approval is required.",
    )

    assert decision.fatal_contradiction is True
    assert decision.answer_correctness is DimensionStatus.FAILED
    assert "fatal_contradiction" in decision.reason_codes
