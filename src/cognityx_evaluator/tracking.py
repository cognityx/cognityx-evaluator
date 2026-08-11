"""Optional tracker-neutral MLflow index with Storage remaining authoritative."""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from cognityx_observability import (
    ArtifactReference,
    MLflowExporter,
    ObservationContext,
    ObservationSession,
)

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
    """Compatibility tracker delegating backend mechanics to Observability."""

    def __init__(
        self,
        config: TrackingConfig,
        *,
        mlflow_module: Any | None = None,
    ) -> None:
        self.config = config
        self.mlflow_module = mlflow_module

    def track(self, payload: Mapping[str, Any]) -> TrackingResult:
        identity = dict(payload["identity"])
        references = dict(payload["references"])
        checksums = dict(payload["checksums"])
        run_id = identity.get("evaluator_run_id")
        experiment_name = self.config.experiment_name
        if not experiment_name:
            raise ValueError("MLflow tracking requires experiment_name")
        session = ObservationSession(
            ObservationContext(
                component="evaluator",
                operation="evaluate_pair",
                run_id=str(run_id) if run_id else None,
                parent_run_id=self.config.parent_run_id,
                idempotency_key=(
                    str(references["evaluator_manifest_uri"])
                    if references.get("evaluator_manifest_uri")
                    else None
                ),
                attributes=identity,
            ),
            MLflowExporter(
                tracking_uri=self.config.tracking_uri,
                experiment_name=experiment_name,
                run_name=f"evaluator-{run_id}",
                mlflow_module=self.mlflow_module,
            ),
            failure_policy="error",
        )
        started = session.start()
        session.metrics(_summary_metrics(payload["summary"]))
        session.artifacts(
            ArtifactReference(
                name=str(name),
                uri=str(uri),
                checksum=(
                    str(checksums.get(str(name).removesuffix("_uri")))
                    if checksums.get(str(name).removesuffix("_uri"))
                    else None
                ),
            )
            for name, uri in references.items()
            if uri is not None
        )
        result = session.finish(attributes={"storage_publication_authoritative": True})
        return TrackingResult(
            status=result.status,
            backend=result.backend,
            external_run_id=result.external_run_id or started.external_run_id,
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
