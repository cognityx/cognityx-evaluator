"""Immutable evaluator artifacts with the terminal manifest written last."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from cognityx_evaluator.checksums import (
    json_document,
    jsonl_document,
    manifest_checksum,
    sha256_bytes,
)
from cognityx_evaluator.errors import EvaluatorError
from cognityx_evaluator.loader import PairBundle

EVALUATOR_RUN_SCHEMA = "cognityx.evaluator.run/v1"


@dataclass(frozen=True, slots=True)
class EvaluatorPublication:
    """Authoritative Storage references for one completed evaluator run."""

    manifest: dict[str, Any]
    manifest_uri: str


class EvaluatorPublisher:
    """Publish score artifacts immutably and commit success with manifest last."""

    def __init__(self, artifact_store: Any) -> None:
        self.store = artifact_store

    def publish(
        self,
        *,
        evaluator_run_id: str,
        bundle: PairBundle,
        scores: Sequence[Mapping[str, Any]],
        summary: Mapping[str, Any],
        judge_attempts: Sequence[Mapping[str, Any]],
        evaluator_plan: Mapping[str, Any],
        judge_identity: Mapping[str, Any] | None,
        experiment_id: str,
        comparison_id: str | None,
        started_at: str,
        completed_at: str,
    ) -> EvaluatorPublication:
        """Write blobs first and the completed manifest only after all succeed."""
        root = f"evaluator/runs/{evaluator_run_id}"
        scores_content = jsonl_document(list(scores))
        summary_content = json_document(summary)
        scores_key = f"{root}/scores.jsonl"
        summary_key = f"{root}/summary.json"
        self._put_bytes(
            scores_key,
            scores_content,
            media_type="application/x-ndjson",
        )
        self._put_bytes(summary_key, summary_content, media_type="application/json")

        attempts_uri: str | None = None
        attempts_checksum: str | None = None
        if judge_attempts:
            attempts_content = jsonl_document(list(judge_attempts))
            attempts_key = f"{root}/judge-attempts.jsonl"
            self._put_bytes(
                attempts_key,
                attempts_content,
                media_type="application/x-ndjson",
            )
            attempts_uri = self.store.uri(attempts_key)
            attempts_checksum = sha256_bytes(attempts_content)

        pair = bundle.pair
        evaluation = bundle.evaluation_manifest
        manifest: dict[str, Any] = {
            "schema": EVALUATOR_RUN_SCHEMA,
            "evaluator_run_id": evaluator_run_id,
            "status": "completed",
            "experiment_id": experiment_id,
            "comparison_id": comparison_id,
            "inference_pair_id": pair["inference_pair_id"],
            "pair_manifest_uri": bundle.pair_manifest_uri,
            "pair_manifest_checksum": pair["manifest_checksum"],
            "base_run": dict(pair["base_run"]),
            "adapter_run": dict(pair["adapter_run"]),
            "evaluation_set": {
                **dict(pair["evaluation_set"]),
                "record_count": evaluation["record_count"],
                "freeze_checksum": evaluation["freeze_checksum"],
            },
            "evaluator_plan": dict(evaluator_plan),
            "semantic_judge": dict(judge_identity) if judge_identity else None,
            "scores_uri": self.store.uri(scores_key),
            "scores_checksum": sha256_bytes(scores_content),
            "summary_uri": self.store.uri(summary_key),
            "summary_checksum": sha256_bytes(summary_content),
            "judge_attempts_uri": attempts_uri,
            "judge_attempts_checksum": attempts_checksum,
            "started_at": started_at,
            "completed_at": completed_at,
            "evaluator_package": _package_identity(),
        }
        manifest["manifest_checksum"] = manifest_checksum(manifest)
        manifest_key = f"{root}/manifest.json"
        self._put_bytes(
            manifest_key,
            json_document(manifest),
            media_type="application/json",
        )
        return EvaluatorPublication(manifest, self.store.uri(manifest_key))

    def _put_bytes(self, key: str, content: bytes, *, media_type: str) -> None:
        if self.store.exists(key):
            with self.store.open(key) as source:
                existing = source.read()
            if existing != content:
                raise EvaluatorError(
                    "storage_publication_conflict",
                    f"Immutable evaluator artifact conflicts: {key}",
                )
            return
        self.store.put_bytes(key, content, media_type=media_type)


def _package_identity() -> dict[str, Any]:
    try:
        version = metadata.version("cognityx-evaluator")
    except metadata.PackageNotFoundError:
        version = "0+unknown"
    revision = os.environ.get("COGNITYX_EVALUATOR_GIT_REVISION") or _git_revision()
    return {"name": "cognityx-evaluator", "version": version, "git_revision": revision}


def _git_revision() -> str | None:
    root = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None
