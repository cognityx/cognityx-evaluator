from __future__ import annotations

from typing import Any

import pytest
from conftest import finance_record

from cognityx_evaluator.contracts import (
    CandidateScore,
    DimensionStatus,
    EvaluationStatus,
    GenerationStatus,
    PairOutcome,
)
from cognityx_evaluator.judge import JudgeResult
from cognityx_evaluator.scoring import (
    derive_pair_outcome,
    generation_status,
    score_candidate,
)
from cognityx_evaluator.summary import summarize_scores


def _prediction(answer: Any, finish_reason: str = "stop") -> dict:
    return {
        "prediction_id": "prediction",
        "generated_answer": answer,
        "finish_reason": finish_reason,
    }


def _reference() -> dict:
    return {"prediction_id": "prediction", "predictions_checksum": "sha"}


class NeverJudge:
    def public_identity(self):
        return {"prompt_version": "fixture/v1"}

    def evaluate(self, payload):
        raise AssertionError("deterministic answer must not invoke semantic judge")


class CaptureJudge:
    def __init__(self, *, malformed: bool = False) -> None:
        self.payloads: list[dict] = []
        self.malformed = malformed

    def public_identity(self):
        return {"prompt_version": "fixture/v1", "model": "judge"}

    def evaluate(self, payload):
        self.payloads.append(dict(payload))
        attempt = {
            "payload": dict(payload),
            "status": "rejected" if self.malformed else "accepted",
        }
        if self.malformed:
            return JudgeResult(None, (attempt,))
        return JudgeResult(
            {
                "answer_correctness": "passed",
                "required_fact_completeness": "passed",
                "fatal_contradiction": False,
                "source_faithfulness": "passed",
                "supported_claims": ["frozen fact"],
                "unsupported_claims": [],
                "missing_required_facts": [],
                "reason_codes": [],
            },
            (attempt,),
        )


def test_generation_status_preserves_truncated_and_empty_evidence():
    assert (
        generation_status(_prediction("plausible partial", "length"))
        is GenerationStatus.TRUNCATED
    )
    assert generation_status(_prediction("", "stop")) is GenerationStatus.EMPTY
    assert generation_status(_prediction(None, "stop")) is GenerationStatus.MALFORMED
    assert (
        generation_status(_prediction("partial", "timeout"))
        is GenerationStatus.INFRASTRUCTURE_FAILURE
    )


def test_truncated_candidate_is_unscorable_even_when_text_is_plausible():
    score, attempts = score_candidate(
        finance_record(),
        _prediction("Two approvals are required.", "length"),
        prediction_reference=_reference(),
        judge=NeverJudge(),
    )

    assert score.evaluation_status is EvaluationStatus.UNSCORABLE
    assert score.grounded_correct is None
    assert attempts == ()


def test_complete_deterministic_answer_avoids_judge():
    score, attempts = score_candidate(
        finance_record(),
        _prediction(finance_record()["gold_reference"]),
        prediction_reference=_reference(),
        judge=NeverJudge(),
    )

    assert score.evaluation_status is EvaluationStatus.SCORED
    assert score.grounded_correct is True
    assert attempts == ()


def test_ambiguous_answer_invokes_candidate_blind_judge():
    record = {
        "record_id": "ambiguous",
        "question": "What happened?",
        "gold_reference": "The event completed.",
        "source_evidence": {"text": "The event completed."},
    }
    judge = CaptureJudge()
    score, attempts = score_candidate(
        record,
        _prediction("It completed."),
        prediction_reference=_reference(),
        judge=judge,
    )

    assert score.evaluation_status is EvaluationStatus.SCORED
    assert score.grounded_correct is True
    assert len(attempts) == 1
    payload = judge.payloads[0]
    assert set(payload) == {
        "prompt_version",
        "question",
        "answer_requirements",
        "source_answerability",
        "reference_answer",
        "source_evidence",
        "record_provenance",
        "candidate",
        "unresolved_dimensions",
    }
    assert not {"base", "adapter", "treatment", "winner"}.intersection(payload)


def test_typed_presence_routes_unresolved_semantics_to_blind_judge():
    judge = CaptureJudge()
    score, attempts = score_candidate(
        finance_record(),
        _prediction(
            "Two approvals are not required from the cost centre owner and "
            "regional finance controller."
        ),
        prediction_reference=_reference(),
        judge=judge,
    )

    assert score.evaluation_status is EvaluationStatus.SCORED
    assert len(attempts) == 1
    assert judge.payloads[0]["unresolved_dimensions"] == [
        "answer_correctness",
        "fatal_contradiction",
        "source_faithfulness",
    ]
    assert not {"base", "adapter", "treatment", "winner"}.intersection(
        judge.payloads[0]
    )


def test_typed_presence_without_judge_remains_needs_review():
    score, attempts = score_candidate(
        finance_record(),
        _prediction(
            "Two approvals are not required from the cost centre owner and "
            "regional finance controller."
        ),
        prediction_reference=_reference(),
    )

    assert score.evaluation_status is EvaluationStatus.NEEDS_REVIEW
    assert score.grounded_correct is None
    assert attempts == ()


def test_malformed_judge_response_becomes_evaluation_error():
    record = {
        "record_id": "ambiguous",
        "question": "Why?",
        "gold_reference": "Because.",
    }
    score, attempts = score_candidate(
        record,
        _prediction("Possibly because."),
        prediction_reference=_reference(),
        judge=CaptureJudge(malformed=True),
    )

    assert score.evaluation_status is EvaluationStatus.EVALUATION_ERROR
    assert score.grounded_correct is None
    assert attempts[0]["status"] == "rejected"


def test_pair_winner_is_derived_after_independent_scores():
    exact = {
        "record_id": "identifier",
        "question": "Identifier?",
        "gold_reference": "ZX-42",
        "source_evidence": {"text": "ZX-42"},
        "answer_requirements": {
            "requirements": [{"requirement_id": "id", "value_type": "identifier"}],
            "contradictions": ["ZX-41"],
        },
        "source_answerability": {
            "requirement_bindings": [
                {
                    "requirement_id": "id",
                    "value_type": "identifier",
                    "expected_value": "ZX-42",
                }
            ]
        },
    }
    base, _ = score_candidate(
        exact,
        _prediction("ZX-41"),
        prediction_reference=_reference(),
    )
    adapter, _ = score_candidate(
        exact,
        _prediction("ZX-42"),
        prediction_reference=_reference(),
    )

    assert derive_pair_outcome(base, adapter) is PairOutcome.ADAPTER_WIN


def _candidate_score(
    grounded_correct: bool | None,
    *,
    generation_status: GenerationStatus = GenerationStatus.COMPLETE,
    evaluation_status: EvaluationStatus = EvaluationStatus.SCORED,
) -> CandidateScore:
    if grounded_correct is True:
        correctness = DimensionStatus.PASSED
        completeness = DimensionStatus.PASSED
        contradiction = False
        faithfulness = DimensionStatus.PASSED
    elif grounded_correct is False:
        correctness = DimensionStatus.FAILED
        completeness = DimensionStatus.PASSED
        contradiction = False
        faithfulness = DimensionStatus.PASSED
    else:
        correctness = DimensionStatus.UNRESOLVED
        completeness = DimensionStatus.UNRESOLVED
        contradiction = None
        faithfulness = DimensionStatus.UNRESOLVED
    return CandidateScore(
        score_id="score",
        generation_status=generation_status,
        answer_correctness=correctness,
        required_fact_completeness=completeness,
        fatal_contradiction=contradiction,
        source_faithfulness=faithfulness,
        evaluation_status=evaluation_status,
        grounded_correct=grounded_correct,
        generated_answer="answer",
        prediction_reference=_reference(),
    )


@pytest.mark.parametrize(
    ("base", "adapter", "expected"),
    [
        (
            _candidate_score(None, generation_status=GenerationStatus.TRUNCATED),
            _candidate_score(False),
            PairOutcome.COMPARISON_UNRESOLVED,
        ),
        (
            _candidate_score(False),
            _candidate_score(None, generation_status=GenerationStatus.TRUNCATED),
            PairOutcome.COMPARISON_UNRESOLVED,
        ),
        (
            _candidate_score(None, evaluation_status=EvaluationStatus.NEEDS_REVIEW),
            _candidate_score(False),
            PairOutcome.COMPARISON_UNRESOLVED,
        ),
        (
            _candidate_score(None, evaluation_status=EvaluationStatus.EVALUATION_ERROR),
            _candidate_score(True),
            PairOutcome.COMPARISON_UNRESOLVED,
        ),
        (
            _candidate_score(None, evaluation_status=EvaluationStatus.NEEDS_REVIEW),
            _candidate_score(None, evaluation_status=EvaluationStatus.EVALUATION_ERROR),
            PairOutcome.COMPARISON_UNRESOLVED,
        ),
        (_candidate_score(True), _candidate_score(True), PairOutcome.TIE),
        (_candidate_score(False), _candidate_score(False), PairOutcome.TIE),
        (_candidate_score(True), _candidate_score(False), PairOutcome.BASE_WIN),
        (_candidate_score(False), _candidate_score(True), PairOutcome.ADAPTER_WIN),
    ],
)
def test_pair_outcome_requires_two_final_primary_endpoints(
    base: CandidateScore,
    adapter: CandidateScore,
    expected: PairOutcome,
):
    assert derive_pair_outcome(base, adapter) is expected


def test_summary_excludes_unresolved_comparisons_from_denominator():
    correct = _candidate_score(True).to_dict()
    incorrect = _candidate_score(False).to_dict()
    truncated = _candidate_score(
        None,
        generation_status=GenerationStatus.TRUNCATED,
        evaluation_status=EvaluationStatus.UNSCORABLE,
    ).to_dict()
    needs_review = _candidate_score(
        None,
        evaluation_status=EvaluationStatus.NEEDS_REVIEW,
    ).to_dict()
    summary = summarize_scores(
        [
            {
                "research_role": "exact_recall",
                "base": correct,
                "adapter": incorrect,
                "pair_outcome": "base_win",
            },
            {
                "research_role": "exact_recall",
                "base": truncated,
                "adapter": incorrect,
                "pair_outcome": "comparison_unresolved",
            },
            {
                "research_role": "exact_recall",
                "base": needs_review,
                "adapter": correct,
                "pair_outcome": "comparison_unresolved",
            },
        ]
    )["by_research_role"]["exact_recall"]

    assert summary["record_count"] == 3
    assert summary["comparable_pair_count"] == 1
    assert summary["base_wins"] == 1
    assert summary["adapter_wins"] == 0
    assert summary["ties"] == 0
    assert summary["comparison_unresolved"] == 2
    assert summary["scorable_count"] == 5
    assert summary["generation_status_counts"] == {
        "complete": 5,
        "truncated": 1,
        "empty": 0,
        "malformed": 0,
        "infrastructure_failure": 0,
    }
    assert summary["base"]["finalized_primary_endpoint_count"] == 1
    assert summary["base"]["unresolved_primary_endpoint_count"] == 2


def test_exact_recall_and_paraphrase_summaries_are_separate():
    candidate = {
        "generation_status": "complete",
        "grounded_correct": True,
        "answer_correctness": "passed",
        "required_fact_completeness": "passed",
        "fatal_contradiction": False,
        "source_faithfulness": "passed",
        "evaluation_status": "scored",
        "semantic_judge_result": None,
    }
    summary = summarize_scores(
        [
            {
                "research_role": "exact_recall",
                "base": candidate,
                "adapter": candidate,
                "pair_outcome": "tie",
            },
            {
                "research_role": "paraphrase_evaluation",
                "base": candidate,
                "adapter": candidate,
                "pair_outcome": "tie",
            },
        ]
    )

    assert set(summary["by_research_role"]) == {
        "exact_recall",
        "paraphrase_evaluation",
    }
    assert summary["by_research_role"]["exact_recall"]["record_count"] == 1
