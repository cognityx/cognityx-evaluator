"""High-level API joining verification, independent scoring, and publication."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from cognityx_evaluator.configuration import EvaluatorConfig
from cognityx_evaluator.errors import EvaluatorError
from cognityx_evaluator.judge import InferenceSemanticJudge, SemanticJudge
from cognityx_evaluator.loader import PairLoader
from cognityx_evaluator.publication import EvaluatorPublisher
from cognityx_evaluator.scoring import score_pair_rows
from cognityx_evaluator.summary import summarize_scores
from cognityx_evaluator.tracking import SafeTracker, TrackingResult, create_tracker

_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True, slots=True)
class EvaluatorRunResult:
    """Completed Storage manifest plus non-authoritative tracking status."""

    manifest: dict[str, Any]
    manifest_uri: str
    tracking: TrackingResult


class Evaluator:
    """Score one verified pair without executing either candidate model."""

    def __init__(
        self,
        storage_runtime: Any,
        *,
        config: EvaluatorConfig | None = None,
        judge: SemanticJudge | None = None,
        tracker: SafeTracker | None = None,
    ) -> None:
        self.storage_runtime = storage_runtime
        self.config = config or EvaluatorConfig()
        self.loader = PairLoader(storage_runtime)
        self.publisher = EvaluatorPublisher(storage_runtime.for_role("artifact"))
        self.judge = judge or (
            InferenceSemanticJudge(self.config.judge) if self.config.judge else None
        )
        self.tracker = tracker or create_tracker(self.config.tracking)

    def evaluate_pair(
        self,
        pair_manifest_uri: str,
        *,
        experiment_id: str | None = None,
        evaluator_run_id: str | None = None,
    ) -> EvaluatorRunResult:
        """Verify, score, summarize, publish, then optionally index one pair."""
        started_at = _utc_now()
        bundle = self.loader.load(pair_manifest_uri)
        pair_experiment = str(bundle.pair.get("experiment_id") or "")
        if experiment_id and pair_experiment and experiment_id != pair_experiment:
            raise EvaluatorError(
                "experiment_identity_mismatch",
                "Requested experiment ID differs from the inference pair",
            )
        selected_experiment = experiment_id or pair_experiment
        if not selected_experiment:
            raise EvaluatorError(
                "experiment_identity_missing",
                "Evaluator publication requires an experiment ID",
            )
        run_id = evaluator_run_id or str(uuid.uuid4())
        if _SAFE_RUN_ID.fullmatch(run_id) is None:
            raise EvaluatorError(
                "evaluator_run_id_invalid",
                "Evaluator run ID must be a safe logical identifier",
            )
        scores, attempts = score_pair_rows(bundle, judge=self.judge)
        summary = summarize_scores(scores)
        judge_identity = (
            dict(self.judge.public_identity()) if self.judge is not None else None
        )
        plan = {
            "plan_version": self.config.plan_version,
            "deterministic_rule_version": self.config.deterministic_rule_version,
            "candidate_blind": True,
            "comparison_policy": "grounded-correct-after-independent-scoring/v2",
        }
        publication = self.publisher.publish(
            evaluator_run_id=run_id,
            bundle=bundle,
            scores=scores,
            summary=summary,
            judge_attempts=attempts,
            evaluator_plan=plan,
            judge_identity=judge_identity,
            experiment_id=selected_experiment,
            comparison_id=bundle.pair.get("comparison_id"),
            started_at=started_at,
            completed_at=_utc_now(),
        )
        tracking = self.tracker.track(
            {
                "identity": {
                    "experiment_id": selected_experiment,
                    "comparison_id": bundle.pair.get("comparison_id"),
                    "inference_pair_id": bundle.pair["inference_pair_id"],
                    "evaluator_run_id": run_id,
                    "research_role": bundle.evaluation_manifest["research_role"],
                    "evaluation_set_id": bundle.evaluation_manifest[
                        "evaluation_set_id"
                    ],
                },
                "summary": summary,
                "references": {
                    "evaluator_manifest_uri": publication.manifest_uri,
                    "pair_manifest_uri": pair_manifest_uri,
                    "scores_uri": publication.manifest["scores_uri"],
                    "summary_uri": publication.manifest["summary_uri"],
                    "judge_attempts_uri": publication.manifest["judge_attempts_uri"],
                },
                "checksums": {
                    "evaluator_manifest": publication.manifest["manifest_checksum"],
                    "pair_manifest": bundle.pair["manifest_checksum"],
                    "scores": publication.manifest["scores_checksum"],
                    "summary": publication.manifest["summary_checksum"],
                    "judge_attempts": publication.manifest["judge_attempts_checksum"],
                },
            }
        )
        return EvaluatorRunResult(
            manifest=publication.manifest,
            manifest_uri=publication.manifest_uri,
            tracking=tracking,
        )


def evaluate_pair(
    pair_manifest_uri: str,
    *,
    storage_runtime: Any,
    config: EvaluatorConfig | None = None,
    experiment_id: str | None = None,
    evaluator_run_id: str | None = None,
) -> EvaluatorRunResult:
    """Convenience API for one completed evaluator run."""
    return Evaluator(storage_runtime, config=config).evaluate_pair(
        pair_manifest_uri,
        experiment_id=experiment_id,
        evaluator_run_id=evaluator_run_id,
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
