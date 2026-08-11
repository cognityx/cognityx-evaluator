"""Provider-neutral public values for candidate scoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class GenerationStatus(StrEnum):
    """Whether a saved generation can be scored as a complete answer."""

    COMPLETE = "complete"
    TRUNCATED = "truncated"
    EMPTY = "empty"
    MALFORMED = "malformed"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"


class DimensionStatus(StrEnum):
    """A correctness dimension that may remain unknown."""

    PASSED = "passed"
    FAILED = "failed"
    UNRESOLVED = "unresolved"


class EvaluationStatus(StrEnum):
    """How evaluation of one candidate concluded."""

    SCORED = "scored"
    NEEDS_REVIEW = "needs_review"
    EVALUATION_ERROR = "evaluation_error"
    UNSCORABLE = "unscorable"


class PairOutcome(StrEnum):
    """A deterministic comparison derived after independent scoring."""

    BASE_WIN = "base_win"
    ADAPTER_WIN = "adapter_win"
    TIE = "tie"
    COMPARISON_UNRESOLVED = "comparison_unresolved"


@dataclass(frozen=True, slots=True)
class CandidateScore:
    """Frozen score for exactly one candidate answer."""

    score_id: str
    generation_status: GenerationStatus
    answer_correctness: DimensionStatus
    required_fact_completeness: DimensionStatus
    fatal_contradiction: bool | None
    source_faithfulness: DimensionStatus
    evaluation_status: EvaluationStatus
    grounded_correct: bool | None
    generated_answer: str | None
    prediction_reference: dict[str, Any]
    deterministic_gate_results: dict[str, Any] = field(default_factory=dict)
    semantic_judge_result: dict[str, Any] | None = None
    supported_claims: tuple[str, ...] = ()
    unsupported_claims: tuple[str, ...] = ()
    missing_required_facts: tuple[str, ...] = ()
    reason_codes: tuple[str, ...] = ()

    @property
    def scorable(self) -> bool:
        """Return whether the saved generation is complete enough to assess."""
        return self.generation_status is GenerationStatus.COMPLETE

    def to_dict(self) -> dict[str, Any]:
        """Return the public score-row representation."""
        return asdict(self)
