"""Optional tracker-neutral MLflow index with Storage remaining authoritative."""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from cognityx_evaluator.configuration import TrackingConfig


@dataclass(frozen=True, slots=True)
class TrackingResult:
    """Non-authoritative tracking diagnostic returned to the caller."""

    status: str
    backend: str
    external_run_id: str | None = None


class RunTracker(Protocol):
    """Small completed-run contract implemented by optional indexes."""

    def track(self, payload: Mapping[str, Any]) -> TrackingResult: ...


class NoOpTracker:
    """Default tracker that performs no writes."""

    def track(self, payload: Mapping[str, Any]) -> TrackingResult:
        return TrackingResult(status="disabled", backend="none")


class MLflowTracker:
    """Log compact metrics and Storage references without copying blobs."""

    def __init__(
        self,
        config: TrackingConfig,
        *,
        mlflow_module: Any | None = None,
    ) -> None:
        if mlflow_module is None:
            try:
                import mlflow as selected_module
            except ImportError as exc:
                raise RuntimeError(
                    "MLflow tracking requires cognityx-evaluator[tracking]"
                ) from exc
        else:
            selected_module = mlflow_module
        self.config = config
        self.mlflow: Any = selected_module

    def track(self, payload: Mapping[str, Any]) -> TrackingResult:
        if self.config.tracking_uri:
            self.mlflow.set_tracking_uri(self.config.tracking_uri)
        self.mlflow.set_experiment(self.config.experiment_name)
        identity = dict(payload["identity"])
        tags = {
            "cognityx.component": "evaluator",
            "cognityx.experiment_id": identity.get("experiment_id"),
            "cognityx.comparison_id": identity.get("comparison_id"),
            "cognityx.inference_pair_id": identity.get("inference_pair_id"),
            "cognityx.evaluator_run_id": identity.get("evaluator_run_id"),
            "cognityx.research_role": identity.get("research_role"),
            "cognityx.evaluation_set_id": identity.get("evaluation_set_id"),
        }
        tags = {key: str(value) for key, value in tags.items() if value is not None}
        if self.config.parent_run_id:
            tags["mlflow.parentRunId"] = self.config.parent_run_id
        active = self.mlflow.start_run(
            run_name=f"evaluator-{identity.get('evaluator_run_id')}",
            tags=tags,
        )
        run_id = getattr(getattr(active, "info", None), "run_id", None)
        try:
            self.mlflow.log_metrics(_summary_metrics(payload["summary"]))
            reference_tags = {
                f"storage.reference.{key}": str(value)[:5000]
                for key, value in dict(payload["references"]).items()
                if value is not None
            }
            checksum_tags = {
                f"storage.checksum.{key}": str(value)
                for key, value in dict(payload["checksums"]).items()
                if value is not None
            }
            self.mlflow.set_tags({**reference_tags, **checksum_tags})
            self.mlflow.end_run(status="FINISHED")
        except Exception:
            self.mlflow.end_run(status="FAILED")
            raise
        return TrackingResult(
            status="completed", backend="mlflow", external_run_id=run_id
        )


class SafeTracker:
    """Apply warn/error policy after authoritative Storage publication."""

    def __init__(self, tracker: RunTracker, *, failure_policy: str) -> None:
        self.tracker = tracker
        self.failure_policy = failure_policy

    def track(self, payload: Mapping[str, Any]) -> TrackingResult:
        try:
            return self.tracker.track(payload)
        except Exception as exc:
            if self.failure_policy == "error":
                raise
            warnings.warn(
                f"Evaluator tracking failed after Storage publication: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return TrackingResult(
                status="failed_warning", backend=type(self.tracker).__name__
            )


def create_tracker(
    config: TrackingConfig,
    *,
    mlflow_module: Any | None = None,
) -> SafeTracker:
    """Create the configured optional tracker under its failure policy."""
    tracker: RunTracker
    if config.backend == "none":
        tracker = NoOpTracker()
    else:
        tracker = MLflowTracker(config, mlflow_module=mlflow_module)
    return SafeTracker(tracker, failure_policy=config.failure_policy)


def _summary_metrics(summary: Any) -> dict[str, float]:
    if not isinstance(summary, Mapping):
        return {}
    metrics: dict[str, float] = {}
    for role, values in dict(summary.get("by_research_role") or {}).items():
        role_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(role))
        for name, value in _flatten(values).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[f"{role_name}.{name}"] = float(value)
    return metrics


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten(item, name))
        return result
    if isinstance(value, (list, tuple, set)):
        return {prefix: json.dumps(list(value), sort_keys=True)}
    return {prefix: value}
