"""Strict Storage loader for current Cognityx Inference pair publications."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from cognityx_evaluator.checksums import (
    dataforge_checksum,
    manifest_checksum,
    sha256_bytes,
)
from cognityx_evaluator.errors import EvaluatorError

PAIR_SCHEMA = "cognityx.inference.pair/v1"
RUN_SCHEMA = "cognityx.inference.run/v1"
EVALUATION_SCHEMA = "cognityx.dataforge.evaluation-set/v1"


@dataclass(frozen=True, slots=True)
class LoadedRun:
    """One verified Inference run and its ordered prediction rows."""

    manifest: dict[str, Any]
    predictions: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class PairBundle:
    """Every frozen input required for scoring without rerunning a model."""

    pair_manifest_uri: str
    pair: dict[str, Any]
    evaluation_manifest: dict[str, Any]
    evaluation_records: tuple[dict[str, Any], ...]
    base: LoadedRun
    adapter: LoadedRun


class PairLoader:
    """Verify a pair, both arms, and the frozen evaluation set through Storage."""

    def __init__(self, storage_runtime: Any) -> None:
        self.storage_runtime = storage_runtime

    def load(self, pair_manifest_uri: str) -> PairBundle:
        """Load a completed reproducible pair or fail before any scoring."""
        pair = self._read_json(pair_manifest_uri, role_name="artifact")
        self._verify_manifest(pair, PAIR_SCHEMA, "pair")
        if pair.get("status") != "completed":
            self._fail("pair_not_completed", "Inference pair is not completed")
        if pair.get("pair_validation") != "passed":
            self._fail(
                "pair_validation_failed", "Inference pair validation did not pass"
            )
        if pair.get("mismatch_reasons") not in (None, []):
            self._fail(
                "pair_validation_failed",
                "Inference pair reports reproducibility mismatches",
            )

        evaluation_identity = self._mapping(
            pair.get("evaluation_set"), "evaluation_set"
        )
        base_ref = self._mapping(pair.get("base_run"), "base_run")
        adapter_ref = self._mapping(pair.get("adapter_run"), "adapter_run")
        base = self._load_run(base_ref, pair, evaluation_identity, mode="base")
        adapter = self._load_run(
            adapter_ref,
            pair,
            evaluation_identity,
            mode="adapter",
        )
        if (
            base.manifest["runtime_fingerprint"]["sha256"]
            != adapter.manifest["runtime_fingerprint"]["sha256"]
        ):
            self._fail(
                "runtime_fingerprint_mismatch",
                "Base and adapter runtime fingerprints differ",
            )

        evaluation_manifest, records = self._load_evaluation(evaluation_identity)
        expected_order = [str(row["record_id"]) for row in records]
        base_order = [str(row.get("evaluation_record_id")) for row in base.predictions]
        adapter_order = [
            str(row.get("evaluation_record_id")) for row in adapter.predictions
        ]
        if base_order != expected_order or adapter_order != expected_order:
            self._fail(
                "record_order_mismatch",
                "Prediction order does not match the frozen evaluation records",
                details={
                    "expected": expected_order,
                    "base": base_order,
                    "adapter": adapter_order,
                },
            )
        return PairBundle(
            pair_manifest_uri=pair_manifest_uri,
            pair=pair,
            evaluation_manifest=evaluation_manifest,
            evaluation_records=records,
            base=base,
            adapter=adapter,
        )

    def _load_run(
        self,
        reference: Mapping[str, Any],
        pair: Mapping[str, Any],
        evaluation_identity: Mapping[str, Any],
        *,
        mode: str,
    ) -> LoadedRun:
        manifest_uri = str(reference.get("manifest_uri") or "")
        if not manifest_uri:
            self._fail("run_reference_invalid", f"{mode} run has no manifest URI")
        run = self._read_json(manifest_uri, role_name="artifact")
        self._verify_manifest(run, RUN_SCHEMA, f"{mode} run")
        if run.get("status") != "completed" or run.get("mode") != mode:
            self._fail("run_reference_invalid", f"{mode} run identity is invalid")
        required_matches = {
            "inference_run_id": reference.get("inference_run_id"),
            "manifest_checksum": reference.get("manifest_checksum"),
            "predictions_uri": reference.get("predictions_uri"),
            "predictions_checksum": reference.get("predictions_checksum"),
        }
        for name, expected in required_matches.items():
            if run.get(name) != expected:
                self._fail(
                    "run_reference_mismatch",
                    f"{mode} run reference does not match {name}",
                )
        if run.get("inference_pair_id") != pair.get("inference_pair_id"):
            self._fail("run_reference_mismatch", f"{mode} run belongs to another pair")
        if run.get("evaluation_set") != evaluation_identity:
            self._fail(
                "evaluation_identity_mismatch",
                f"{mode} run uses another evaluation set",
            )
        fingerprint = self._mapping(
            run.get("runtime_fingerprint"), "runtime_fingerprint"
        )
        if fingerprint.get("sha256") != reference.get("runtime_fingerprint_sha256"):
            self._fail(
                "runtime_fingerprint_mismatch",
                f"{mode} run fingerprint does not match its pair reference",
            )
        predictions = self._load_predictions(str(run["predictions_uri"]), run, mode)
        if len(predictions) != run.get("record_count"):
            self._fail(
                "record_count_mismatch",
                f"{mode} prediction count does not match its run manifest",
            )
        seen: set[str] = set()
        for row in predictions:
            record_id = str(row.get("evaluation_record_id") or "")
            if not record_id or record_id in seen:
                self._fail(
                    "prediction_identity_invalid",
                    f"{mode} predictions contain a missing or duplicate record ID",
                )
            seen.add(record_id)
            expected = {
                "inference_run_id": run.get("inference_run_id"),
                "inference_pair_id": pair.get("inference_pair_id"),
                "mode": mode,
                "evaluation_set_id": evaluation_identity.get("evaluation_set_id"),
                "evaluation_set_version": evaluation_identity.get(
                    "evaluation_set_version"
                ),
                "research_role": evaluation_identity.get("research_role"),
                "runtime_fingerprint_sha256": fingerprint.get("sha256"),
            }
            if any(row.get(name) != value for name, value in expected.items()):
                self._fail(
                    "prediction_identity_invalid",
                    f"{mode} prediction lineage does not match its run",
                    details={"evaluation_record_id": record_id},
                )
        return LoadedRun(run, predictions)

    def _load_predictions(
        self,
        uri: str,
        run: Mapping[str, Any],
        mode: str,
    ) -> tuple[dict[str, Any], ...]:
        raw = self._read_bytes(uri, role_name="artifact")
        if sha256_bytes(raw) != run.get("predictions_checksum"):
            self._fail(
                "prediction_checksum_mismatch",
                f"{mode} prediction checksum does not match",
            )
        try:
            rows = tuple(
                json.loads(line)
                for line in raw.decode("utf-8").splitlines()
                if line.strip()
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EvaluatorError(
                "prediction_malformed",
                f"{mode} predictions are not valid UTF-8 JSONL",
            ) from exc
        if any(not isinstance(row, dict) for row in rows):
            self._fail("prediction_malformed", f"{mode} predictions must be objects")
        return rows

    def _load_evaluation(
        self,
        identity: Mapping[str, Any],
    ) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
        uri = str(identity.get("manifest_uri") or "")
        manifest = self._read_json(uri, role_name="dataset")
        self._verify_manifest(
            manifest,
            EVALUATION_SCHEMA,
            "evaluation set",
            key="schema",
        )
        if manifest.get("training_eligible") is not False:
            self._fail(
                "evaluation_manifest_invalid",
                "Frozen evaluation manifest must set training_eligible=false",
            )
        for name in (
            "manifest_checksum",
            "evaluation_set_id",
            "evaluation_set_version",
            "research_role",
            "records_uri",
            "records_checksum",
        ):
            if manifest.get(name) != identity.get(name):
                self._fail(
                    "evaluation_identity_mismatch",
                    f"Pair evaluation identity does not match {name}",
                )
        freeze_identity = {
            "evaluation_set_id": manifest.get("evaluation_set_id"),
            "evaluation_set_version": manifest.get("evaluation_set_version"),
            "research_role": manifest.get("research_role"),
            "training_eligible": False,
            "records_checksum": manifest.get("records_checksum"),
            "record_count": manifest.get("record_count"),
            "source_refs": manifest.get("source_refs", []),
            "freeze_policy": "evaluation-only-v1",
        }
        if manifest.get("freeze_policy") != "evaluation-only-v1" or manifest.get(
            "freeze_checksum"
        ) != dataforge_checksum(freeze_identity):
            self._fail(
                "evaluation_checksum_mismatch",
                "Evaluation freeze checksum does not match",
            )
        raw = self._read_bytes(str(manifest["records_uri"]), role_name="dataset")
        try:
            text = raw.decode("utf-8")
            records = tuple(
                json.loads(line) for line in text.splitlines() if line.strip()
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EvaluatorError(
                "evaluation_records_malformed",
                "Frozen evaluation records are not valid UTF-8 JSONL",
            ) from exc
        if dataforge_checksum(text) != manifest.get("records_checksum"):
            self._fail(
                "evaluation_checksum_mismatch",
                "Evaluation records checksum does not match",
            )
        if len(records) != manifest.get("record_count"):
            self._fail(
                "record_count_mismatch",
                "Evaluation record count does not match",
            )
        seen: set[str] = set()
        for record in records:
            if not isinstance(record, dict) or not record.get("record_id"):
                self._fail(
                    "evaluation_records_malformed",
                    "Every evaluation record requires record_id",
                )
            record_id = str(record["record_id"])
            if record_id in seen:
                self._fail(
                    "evaluation_records_malformed",
                    f"Duplicate evaluation record ID: {record_id}",
                )
            seen.add(record_id)
            metadata = record.get("metadata")
            record_metadata = metadata if isinstance(metadata, Mapping) else {}
            training_eligible = record.get(
                "training_eligible",
                record_metadata.get("training_eligible", False),
            )
            record_role = record.get("research_role") or record_metadata.get(
                "research_role"
            )
            if training_eligible is not False or record_role != manifest.get(
                "research_role"
            ):
                self._fail(
                    "evaluation_records_malformed",
                    f"Evaluation record invariants do not match: {record_id}",
                )
        return manifest, records

    def _read_json(self, uri: str, *, role_name: str) -> dict[str, Any]:
        raw = self._read_bytes(uri, role_name=role_name)
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EvaluatorError(
                "manifest_malformed",
                f"Stored manifest is not valid JSON: {uri}",
            ) from exc
        if not isinstance(value, dict):
            self._fail("manifest_malformed", f"Stored manifest is not an object: {uri}")
        return value

    def _read_bytes(self, uri: str, *, role_name: str) -> bytes:
        try:
            resolved = self.storage_runtime.resolve_uri(uri, role_name=role_name)
            with resolved.open() as source:
                return source.read()
        except EvaluatorError:
            raise
        except Exception as exc:
            raise EvaluatorError(
                "storage_read_failed",
                f"Storage object cannot be read: {uri}",
            ) from exc

    def _verify_manifest(
        self,
        value: Mapping[str, Any],
        schema: str,
        label: str,
        *,
        key: str = "schema",
    ) -> None:
        if value.get(key) != schema:
            self._fail("schema_unsupported", f"Unsupported {label} schema")
        if value.get("manifest_checksum") != manifest_checksum(value):
            self._fail("manifest_checksum_mismatch", f"{label} checksum does not match")

    def _mapping(self, value: Any, label: str) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            self._fail("manifest_malformed", f"{label} must be an object")
        return value

    @staticmethod
    def _fail(
        code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        raise EvaluatorError(code, message, details=details)
