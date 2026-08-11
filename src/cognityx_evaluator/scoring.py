"""Independent candidate scoring followed by deterministic pair comparison."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any

from cognityx_evaluator.contracts import (
    CandidateScore,
    DimensionStatus,
    EvaluationStatus,
    GenerationStatus,
    PairOutcome,
)
from cognityx_evaluator.deterministic import (
    evaluate_deterministically,
)
from cognityx_evaluator.judge import SemanticJudge, build_blind_payload
from cognityx_evaluator.loader import PairBundle

_INFRASTRUCTURE_REASONS = frozenset({"cancelled", "content_filter", "error", "timeout"})
SCORE_SCHEMA = "cognityx.evaluator.score/v1"


def generation_status(prediction: Mapping[str, Any]) -> GenerationStatus:
    """Convert normalized Inference termination evidence into scoring validity."""
    finish_reason = prediction.get("finish_reason")
    candidate = prediction.get("generated_answer")
    if finish_reason == "length":
        return GenerationStatus.TRUNCATED
    if finish_reason in _INFRASTRUCTURE_REASONS:
        return GenerationStatus.INFRASTRUCTURE_FAILURE
    if not isinstance(candidate, str):
        return GenerationStatus.MALFORMED
    if not candidate.strip():
        return GenerationStatus.EMPTY
    if finish_reason == "stop":
        return GenerationStatus.COMPLETE
    return GenerationStatus.MALFORMED


def score_candidate(
    record: Mapping[str, Any],
    prediction: Mapping[str, Any],
    *,
    prediction_reference: Mapping[str, Any],
    judge: SemanticJudge | None = None,
) -> tuple[CandidateScore, tuple[dict[str, Any], ...]]:
    """Score one candidate without receiving another candidate or treatment label."""
    score_id = str(uuid.uuid4())
    status = generation_status(prediction)
    candidate = prediction.get("generated_answer")
    generated_answer = candidate if isinstance(candidate, str) else None
    if status is not GenerationStatus.COMPLETE:
        reason = f"generation_{status.value}"
        return (
            CandidateScore(
                score_id=score_id,
                generation_status=status,
                answer_correctness=DimensionStatus.UNRESOLVED,
                required_fact_completeness=DimensionStatus.UNRESOLVED,
                fatal_contradiction=None,
                source_faithfulness=DimensionStatus.UNRESOLVED,
                evaluation_status=EvaluationStatus.UNSCORABLE,
                grounded_correct=None,
                generated_answer=generated_answer,
                prediction_reference=dict(prediction_reference),
                reason_codes=(reason,),
            ),
            (),
        )

    assert generated_answer is not None
    deterministic = evaluate_deterministically(record, generated_answer)
    correctness = deterministic.answer_correctness
    completeness = deterministic.required_fact_completeness
    contradiction = deterministic.fatal_contradiction
    faithfulness = deterministic.source_faithfulness
    supported = list(deterministic.supported_claims)
    unsupported = list(deterministic.unsupported_claims)
    missing = list(deterministic.missing_required_facts)
    reasons = list(deterministic.reason_codes)
    semantic: dict[str, Any] | None = None
    attempts: tuple[dict[str, Any], ...] = ()
    judge_failed = False

    if deterministic.unresolved_dimensions and judge is not None:
        identity = dict(judge.public_identity())
        prompt_version = str(identity.get("prompt_version") or "semantic-judge/v1")
        payload = build_blind_payload(
            record,
            generated_answer,
            deterministic.unresolved_dimensions,
            prompt_version=prompt_version,
        )
        result = judge.evaluate(payload)
        attempts = tuple(
            {
                **dict(attempt),
                "score_id": score_id,
                "evaluation_record_id": record.get("record_id"),
            }
            for attempt in result.attempts
        )
        if result.decision is None:
            judge_failed = True
            semantic = {"status": "evaluation_error"}
            reasons.append("semantic_judge_failed")
        else:
            semantic = {"status": "accepted", **result.decision}
            if correctness is DimensionStatus.UNRESOLVED:
                correctness = DimensionStatus(result.decision["answer_correctness"])
            if completeness is DimensionStatus.UNRESOLVED:
                completeness = DimensionStatus(
                    result.decision["required_fact_completeness"]
                )
            if contradiction is None:
                contradiction = result.decision["fatal_contradiction"]
            if faithfulness is DimensionStatus.UNRESOLVED:
                faithfulness = DimensionStatus(result.decision["source_faithfulness"])
            supported.extend(result.decision["supported_claims"])
            unsupported.extend(result.decision["unsupported_claims"])
            missing.extend(result.decision["missing_required_facts"])
            reasons.extend(result.decision["reason_codes"])

    unresolved = (
        correctness is DimensionStatus.UNRESOLVED
        or completeness is DimensionStatus.UNRESOLVED
        or contradiction is None
        or faithfulness is DimensionStatus.UNRESOLVED
    )
    if judge_failed:
        evaluation_status = EvaluationStatus.EVALUATION_ERROR
    elif unresolved:
        evaluation_status = EvaluationStatus.NEEDS_REVIEW
    else:
        evaluation_status = EvaluationStatus.SCORED
    grounded_correct = (
        None
        if correctness is DimensionStatus.UNRESOLVED
        or completeness is DimensionStatus.UNRESOLVED
        or contradiction is None
        else (
            correctness is DimensionStatus.PASSED
            and completeness is DimensionStatus.PASSED
            and contradiction is False
        )
    )
    return (
        CandidateScore(
            score_id=score_id,
            generation_status=status,
            answer_correctness=correctness,
            required_fact_completeness=completeness,
            fatal_contradiction=contradiction,
            source_faithfulness=faithfulness,
            evaluation_status=evaluation_status,
            grounded_correct=grounded_correct,
            generated_answer=generated_answer,
            prediction_reference=dict(prediction_reference),
            deterministic_gate_results=deterministic.to_dict(),
            semantic_judge_result=semantic,
            supported_claims=tuple(dict.fromkeys(supported)),
            unsupported_claims=tuple(dict.fromkeys(unsupported)),
            missing_required_facts=tuple(dict.fromkeys(missing)),
            reason_codes=tuple(dict.fromkeys(reasons)),
        ),
        attempts,
    )


def derive_pair_outcome(
    base: CandidateScore,
    adapter: CandidateScore,
) -> PairOutcome:
    """Compare frozen independent scores without asking a language model."""
    if not (_has_final_primary_endpoint(base) and _has_final_primary_endpoint(adapter)):
        return PairOutcome.COMPARISON_UNRESOLVED
    if base.grounded_correct is adapter.grounded_correct:
        return PairOutcome.TIE
    if base.grounded_correct is True:
        return PairOutcome.BASE_WIN
    return PairOutcome.ADAPTER_WIN


def _has_final_primary_endpoint(score: CandidateScore) -> bool:
    return (
        score.generation_status is GenerationStatus.COMPLETE
        and score.evaluation_status is EvaluationStatus.SCORED
        and (score.grounded_correct is True or score.grounded_correct is False)
    )


def score_pair_rows(
    bundle: PairBundle,
    *,
    judge: SemanticJudge | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Score each arm independently, then derive one outcome per frozen record."""
    rows: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    role = str(bundle.evaluation_manifest["research_role"])
    for record, base_prediction, adapter_prediction in zip(
        bundle.evaluation_records,
        bundle.base.predictions,
        bundle.adapter.predictions,
        strict=True,
    ):
        base_score, base_attempts = score_candidate(
            record,
            base_prediction,
            prediction_reference=_prediction_reference(
                bundle,
                base_prediction,
                bundle.base.manifest,
            ),
            judge=judge,
        )
        adapter_score, adapter_attempts = score_candidate(
            record,
            adapter_prediction,
            prediction_reference=_prediction_reference(
                bundle,
                adapter_prediction,
                bundle.adapter.manifest,
            ),
            judge=judge,
        )
        attempts.extend((*base_attempts, *adapter_attempts))
        rows.append(
            {
                "schema": SCORE_SCHEMA,
                "evaluation_record_id": record["record_id"],
                "document_id": record.get("document_id"),
                "source_record_id": record.get("source_record_id"),
                "fact_group_id": record.get("fact_group_id"),
                "knowledge_unit_id": record.get("knowledge_unit_id"),
                "research_role": role,
                "base": base_score.to_dict(),
                "adapter": adapter_score.to_dict(),
                "pair_outcome": derive_pair_outcome(
                    base_score,
                    adapter_score,
                ),
            }
        )
    return rows, attempts


def _prediction_reference(
    bundle: PairBundle,
    prediction: Mapping[str, Any],
    run: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "prediction_id": prediction.get("prediction_id"),
        "inference_pair_id": bundle.pair.get("inference_pair_id"),
        "inference_run_id": run.get("inference_run_id"),
        "run_manifest_checksum": run.get("manifest_checksum"),
        "predictions_uri": run.get("predictions_uri"),
        "predictions_checksum": run.get("predictions_checksum"),
    }
