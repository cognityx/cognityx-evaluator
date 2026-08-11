from __future__ import annotations

from typing import Any

from conftest import finance_record

from cognityx_evaluator.contracts import (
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
            "requirements": [{"requirement_id": "id", "value_type": "identifier"}]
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
