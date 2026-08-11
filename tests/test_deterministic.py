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


def test_exact_identifier_establishes_coverage_and_near_identifier_fails():
    covered = evaluate_deterministically(_exact_record(), "ZX-42")
    failed = evaluate_deterministically(_exact_record(), "ZX-420")

    assert covered.answer_correctness is DimensionStatus.UNRESOLVED
    assert covered.required_fact_completeness is DimensionStatus.PASSED
    assert covered.fatal_contradiction is None
    assert covered.source_faithfulness is DimensionStatus.UNRESOLVED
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

    assert passed.answer_correctness is DimensionStatus.UNRESOLVED
    assert passed.required_fact_completeness is DimensionStatus.PASSED
    assert wrong.answer_correctness is DimensionStatus.FAILED
    assert "numeric_role_binding_failed" in wrong.reason_codes


def test_complete_set_keeps_correct_but_incomplete_representable():
    decision = evaluate_deterministically(
        finance_record(),
        "Two approvals are required from the cost centre owner.",
    )

    assert decision.answer_correctness is DimensionStatus.UNRESOLVED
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

    assert decision.answer_correctness is DimensionStatus.UNRESOLVED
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


def test_canonical_reference_equivalence_is_proof_complete():
    record = _exact_record()
    decision = evaluate_deterministically(record, record["gold_reference"])

    assert decision.answer_correctness is DimensionStatus.PASSED
    assert decision.required_fact_completeness is DimensionStatus.PASSED
    assert decision.fatal_contradiction is False
    assert decision.source_faithfulness is DimensionStatus.PASSED


def test_negated_identifier_presence_does_not_prove_semantics():
    decision = evaluate_deterministically(_exact_record(), "ZX-42 does not apply.")

    assert decision.required_fact_completeness is DimensionStatus.PASSED
    assert decision.answer_correctness is DimensionStatus.UNRESOLVED
    assert decision.fatal_contradiction is None
    assert decision.source_faithfulness is DimensionStatus.UNRESOLVED


def test_negated_number_presence_does_not_prove_semantics():
    record = {
        "question": "What is the speed threshold?",
        "gold_reference": "The speed threshold is 23 knots.",
        "source_evidence": {"text": "The speed threshold is 23 knots."},
        "answer_requirements": {
            "requirements": [
                {
                    "requirement_id": "speed_threshold",
                    "semantic_role": "speed threshold",
                    "semantic_role_terms": ["threshold"],
                    "value_type": "number",
                    "unit": "knots",
                }
            ]
        },
        "source_answerability": {
            "requirement_bindings": [
                {
                    "requirement_id": "speed_threshold",
                    "expected_value": 23,
                    "value_type": "number",
                    "unit": "knots",
                }
            ]
        },
    }

    decision = evaluate_deterministically(record, "The threshold is not 23 knots.")

    assert decision.required_fact_completeness is DimensionStatus.PASSED
    assert decision.answer_correctness is DimensionStatus.UNRESOLVED
    assert decision.fatal_contradiction is None


def test_excluded_set_member_presence_does_not_prove_semantics():
    record = {
        "question": "Who is covered?",
        "gold_reference": "Employees are covered.",
        "source_evidence": {"text": "Employees are covered."},
        "answer_requirements": {
            "requirements": [{"requirement_id": "covered_groups", "value_type": "set"}]
        },
        "source_answerability": {
            "requirement_bindings": [
                {
                    "requirement_id": "covered_groups",
                    "value_type": "set",
                    "expected_members": ["employees"],
                }
            ]
        },
    }

    decision = evaluate_deterministically(record, "Employees are not covered.")

    assert decision.required_fact_completeness is DimensionStatus.PASSED
    assert decision.answer_correctness is DimensionStatus.UNRESOLVED
    assert decision.fatal_contradiction is None


def test_frozen_vocabulary_does_not_prove_extra_assertion_faithful():
    record = _exact_record()
    record["question"] = "Which control applies, and is ZX-41 retired?"
    record["source_evidence"] = {"text": "ZX-42 applies. ZX-41 is retired."}
    decision = evaluate_deterministically(
        record,
        "ZX-42 applies. ZX-41 applies.",
    )

    assert decision.required_fact_completeness is DimensionStatus.PASSED
    assert decision.source_faithfulness is DimensionStatus.UNRESOLVED
