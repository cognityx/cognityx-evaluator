from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from conftest import make_pair

from cognityx_evaluator.configuration import TrackingConfig
from cognityx_evaluator.errors import EvaluatorError
from cognityx_evaluator.evaluator import Evaluator
from cognityx_evaluator.loader import PairBundle, PairLoader
from cognityx_evaluator.publication import EvaluatorPublisher
from cognityx_evaluator.scoring import score_pair_rows
from cognityx_evaluator.summary import summarize_scores
from cognityx_evaluator.tracking import (
    MLflowTracker,
    NoOpTracker,
    SafeTracker,
)


def _publish(
    publisher: EvaluatorPublisher,
    bundle: PairBundle,
    *,
    scores: list[dict[str, Any]] | None = None,
    run_id: str = "evaluator-fixture",
):
    selected_scores, attempts = score_pair_rows(bundle)
    selected_scores = scores or selected_scores
    return publisher.publish(
        evaluator_run_id=run_id,
        bundle=bundle,
        scores=selected_scores,
        summary=summarize_scores(selected_scores),
        judge_attempts=attempts,
        evaluator_plan={
            "plan_version": "fixture/v1",
            "deterministic_rule_version": "fixture-rules/v1",
        },
        judge_identity=None,
        experiment_id="exp-fixture",
        comparison_id="comparison-fixture",
        started_at="2026-08-11T00:00:00+00:00",
        completed_at="2026-08-11T00:01:00+00:00",
    )


class RecordingStore:
    def __init__(self, wrapped) -> None:
        self.wrapped = wrapped
        self.writes: list[str] = []

    def put_bytes(self, key, content, *, media_type):
        self.writes.append(key)
        return self.wrapped.put_bytes(key, content, media_type=media_type)

    def __getattr__(self, name):
        return getattr(self.wrapped, name)


def test_manifest_is_written_last_and_contains_authoritative_references(tmp_path):
    fixture = make_pair(tmp_path)
    bundle = PairLoader(fixture.runtime).load(fixture.pair_uri)
    store = RecordingStore(fixture.runtime.for_role("artifact"))
    result = _publish(EvaluatorPublisher(store), bundle)

    assert store.writes[-1].endswith("/manifest.json")
    assert result.manifest["schema"] == "cognityx.evaluator.run/v1"
    assert result.manifest["status"] == "completed"
    assert result.manifest["pair_manifest_uri"] == fixture.pair_uri
    assert result.manifest["scores_uri"].endswith("/scores.jsonl")
    assert result.manifest["summary_uri"].endswith("/summary.json")
    assert result.manifest["judge_attempts_uri"] is None
    assert result.manifest["manifest_checksum"]
    with fixture.runtime.resolve_uri(
        result.manifest["scores_uri"], role_name="artifact"
    ).open() as source:
        score = source.readline()
        assert b'"schema":"cognityx.evaluator.score/v1"' in score
        assert b'"document_id":"finance-policy-document"' in score
        assert b'"source_record_id":"source-finance-policy-7.4"' in score


def test_immutable_conflict_is_rejected(tmp_path):
    fixture = make_pair(tmp_path)
    bundle = PairLoader(fixture.runtime).load(fixture.pair_uri)
    publisher = EvaluatorPublisher(fixture.runtime.for_role("artifact"))
    first = _publish(publisher, bundle)
    changed = score_pair_rows(bundle)[0]
    changed[0] = {**changed[0], "pair_outcome": "base_win"}

    with pytest.raises(EvaluatorError) as captured:
        _publish(publisher, bundle, scores=changed)
    assert first.manifest_uri.endswith("/manifest.json")
    assert captured.value.code == "storage_publication_conflict"


def test_noop_tracker_is_default_safe_behavior():
    result = NoOpTracker().track({})
    assert result.status == "disabled"
    assert result.backend == "none"


class FakeMLflow:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def set_tracking_uri(self, value):
        self.calls.append(("uri", value))

    def set_experiment(self, value):
        self.calls.append(("experiment", value))

    def start_run(self, **kwargs):
        self.calls.append(("start", kwargs))
        return SimpleNamespace(info=SimpleNamespace(run_id="mlflow-run"))

    def log_metric(self, name, value, **kwargs):
        self.calls.append(("metric", (name, value, kwargs.get("step"))))

    def set_tag(self, name, value):
        self.calls.append(("tag", (name, value)))

    def set_tags(self, values):
        self.calls.append(("tags", values))

    def end_run(self, **kwargs):
        self.calls.append(("end", kwargs))


def _tracking_payload():
    return {
        "identity": {
            "experiment_id": "exp",
            "comparison_id": "comparison",
            "inference_pair_id": "pair",
            "evaluator_run_id": "eval-run",
            "research_role": "exact_recall",
            "evaluation_set_id": "eval-set",
        },
        "summary": {
            "by_research_role": {
                "exact_recall": {"record_count": 1, "grounded_rate": 1.0}
            }
        },
        "references": {"evaluator_manifest_uri": "storage://manifest"},
        "checksums": {"evaluator_manifest": "sha"},
    }


def test_mlflow_logs_compact_metrics_and_storage_references_only():
    fake = FakeMLflow()
    tracker = MLflowTracker(
        TrackingConfig(
            backend="mlflow",
            tracking_uri="sqlite:///fixture.db",
            experiment_name="Evaluator",
            parent_run_id="pair-parent",
        ),
        mlflow_module=fake,
    )
    result = tracker.track(_tracking_payload())

    assert result.external_run_id == "mlflow-run"
    start = next(value for name, value in fake.calls if name == "start")
    assert start["tags"]["cognityx.component"] == "evaluator"
    assert start["tags"]["mlflow.parentRunId"] == "pair-parent"
    tags = {}
    for name, value in fake.calls:
        if name == "tags":
            tags.update(value)
    assert tags["cognityx.storage.evaluator_manifest_uri.uri"] == "storage://manifest"
    assert any(name == "metric" for name, _ in fake.calls)
    assert all(name != "artifact" for name, _ in fake.calls)


def test_real_mlflow_sqlite_tracker(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    tracker = MLflowTracker(
        TrackingConfig(
            backend="mlflow",
            tracking_uri=uri,
            experiment_name="Evaluator SQLite",
        ),
        mlflow_module=mlflow,
    )
    result = tracker.track(_tracking_payload())

    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    run = client.get_run(result.external_run_id)
    assert run.data.tags["cognityx.component"] == "evaluator"
    assert (
        run.data.tags["cognityx.storage.evaluator_manifest_uri.uri"]
        == "storage://manifest"
    )


class FailingTracker:
    def track(self, payload):
        raise RuntimeError("tracker unavailable")


def test_warn_tracking_failure_does_not_invalidate_storage_publication(tmp_path):
    fixture = make_pair(tmp_path)
    evaluator = Evaluator(
        fixture.runtime,
        tracker=SafeTracker(FailingTracker(), failure_policy="warn"),
    )

    with pytest.warns(RuntimeWarning, match="after Storage publication"):
        result = evaluator.evaluate_pair(fixture.pair_uri)

    assert result.tracking.status == "failed_warning"
    resolved = fixture.runtime.resolve_uri(result.manifest_uri, role_name="artifact")
    assert resolved.exists()


def test_evaluator_run_id_cannot_escape_storage_root(tmp_path):
    fixture = make_pair(tmp_path)
    evaluator = Evaluator(fixture.runtime)

    with pytest.raises(EvaluatorError) as captured:
        evaluator.evaluate_pair(fixture.pair_uri, evaluator_run_id="../outside")
    assert captured.value.code == "evaluator_run_id_invalid"
