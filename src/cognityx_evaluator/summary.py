"""Role-separated Paper-A summary metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


def summarize_scores(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Group diagnostics by research role without blending evaluation suites."""
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["research_role"])].append(row)
    return {
        "schema": "cognityx.evaluator.summary/v1",
        "by_research_role": {
            role: _summarize_role(values) for role, values in sorted(groups.items())
        },
    }


def _summarize_role(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    candidates = [row[arm] for row in rows for arm in ("base", "adapter")]
    base = [row["base"] for row in rows]
    adapter = [row["adapter"] for row in rows]
    base_metrics = _arm_metrics(base)
    adapter_metrics = _arm_metrics(adapter)
    outcomes = {
        name: sum(row["pair_outcome"] == name for row in rows)
        for name in ("base_win", "adapter_win", "tie", "neither_scorable")
    }
    semantic_invocations = sum(
        item.get("semantic_judge_result") is not None for item in candidates
    )
    deterministic_only = sum(
        item.get("evaluation_status") == "scored"
        and item.get("semantic_judge_result") is None
        for item in candidates
    )
    return {
        "record_count": len(rows),
        "candidate_count": len(candidates),
        "scorable_count": sum(
            item.get("generation_status") == "complete" for item in candidates
        ),
        "truncated_count": sum(
            item.get("generation_status") == "truncated" for item in candidates
        ),
        "unscorable_count": sum(
            item.get("generation_status") != "complete" for item in candidates
        ),
        "base": base_metrics,
        "adapter": adapter_metrics,
        "absolute_percentage_point_delta": _percentage_point_delta(
            base_metrics["grounded_correct_rate"],
            adapter_metrics["grounded_correct_rate"],
        ),
        "base_wins": outcomes["base_win"],
        "adapter_wins": outcomes["adapter_win"],
        "ties": outcomes["tie"],
        "neither_scorable": outcomes["neither_scorable"],
        "correctness_failures": sum(
            item.get("answer_correctness") == "failed" for item in candidates
        ),
        "completeness_failures": sum(
            item.get("required_fact_completeness") == "failed" for item in candidates
        ),
        "fatal_contradictions": sum(
            item.get("fatal_contradiction") is True for item in candidates
        ),
        "source_faithfulness_failures": sum(
            item.get("source_faithfulness") == "failed" for item in candidates
        ),
        "deterministic_only_decisions": deterministic_only,
        "semantic_judge_invocation_count": semantic_invocations,
        "needs_review_or_evaluation_error_count": sum(
            item.get("evaluation_status") in {"needs_review", "evaluation_error"}
            for item in candidates
        ),
    }


def _arm_metrics(scores: list[Mapping[str, Any]]) -> dict[str, Any]:
    scorable = [item for item in scores if item.get("generation_status") == "complete"]
    grounded = sum(item.get("grounded_correct") is True for item in scorable)
    return {
        "scorable_count": len(scorable),
        "grounded_correct_count": grounded,
        "grounded_correct_rate": grounded / len(scorable) if scorable else None,
    }


def _percentage_point_delta(base: Any, adapter: Any) -> float | None:
    if not isinstance(base, (int, float)) or not isinstance(adapter, (int, float)):
        return None
    return (adapter - base) * 100.0
