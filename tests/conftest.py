from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cognityx_storage import StorageConfig, StorageRuntime

from cognityx_evaluator.checksums import (
    dataforge_checksum,
    jsonl_document,
    manifest_checksum,
    sha256_bytes,
)


@dataclass(frozen=True)
class PairFixture:
    runtime: StorageRuntime
    pair_uri: str
    pair_key: str
    base_predictions_key: str
    adapter_predictions_key: str


def finance_record(record_id: str = "record-1") -> dict[str, Any]:
    return {
        "record_id": record_id,
        "question": (
            "For an expense above 2,750 euros, how many approvals are required "
            "and which roles must approve it?"
        ),
        "gold_reference": (
            "It requires two approvals from the cost centre owner and the regional "
            "finance controller."
        ),
        "research_role": "paraphrase_evaluation",
        "training_eligible": False,
        "document_id": "finance-policy-document",
        "source_record_id": "source-finance-policy-7.4",
        "fact_group_id": "finance-policy-7.4",
        "source_evidence": {
            "text": (
                "An expense above 2,750 euros requires two approvals: the cost "
                "centre owner and regional finance controller."
            )
        },
        "answer_requirements": {
            "allowed_inference_policy": "source_explicit_only",
            "requirements": [
                {
                    "requirement_id": "approval_count",
                    "semantic_role": "approval count",
                    "semantic_role_terms": ["approval", "approvals"],
                    "value_type": "number",
                    "unit": "approvals",
                },
                {
                    "requirement_id": "approver_roles",
                    "semantic_role": "approver roles",
                    "value_type": "set",
                },
            ],
            "forbidden_claims": ["the procurement director must approve"],
            "contradictions": ["no approval is required"],
        },
        "source_answerability": {
            "allowed_inference_policy": "source_explicit_only",
            "requirement_bindings": [
                {
                    "requirement_id": "approval_count",
                    "supported": True,
                    "expected_value": 2,
                    "value_type": "number",
                    "unit": "approvals",
                },
                {
                    "requirement_id": "approver_roles",
                    "supported": True,
                    "value_type": "set",
                    "expected_members": [
                        "cost centre owner",
                        "regional finance controller",
                    ],
                },
            ],
            "supported_claims": [
                "two approvals",
                "cost centre owner",
                "regional finance controller",
            ],
        },
    }


def make_pair(
    tmp_path: Path,
    *,
    records: list[dict[str, Any]] | None = None,
    base_answers: list[str | None] | None = None,
    adapter_answers: list[str | None] | None = None,
    base_finish: list[str] | None = None,
    adapter_finish: list[str] | None = None,
    adapter_order: list[int] | None = None,
    adapter_fingerprint: str = "runtime-sha",
) -> PairFixture:
    runtime = StorageRuntime.from_config(
        StorageConfig.built_in(root=tmp_path / "storage")
    )
    rows = records or [finance_record()]
    role = str(rows[0].get("research_role") or "paraphrase_evaluation")
    dataset_store = runtime.for_role("dataset")
    evaluation_root = "dataforge/evaluation-sets/fixture/v1"
    evaluation_records_key = f"{evaluation_root}/records.jsonl"
    evaluation_raw = jsonl_document(rows)
    evaluation_records_uri = dataset_store.put_bytes(
        evaluation_records_key,
        evaluation_raw,
        media_type="application/x-ndjson",
    ).uri
    evaluation_manifest: dict[str, Any] = {
        "schema": "cognityx.dataforge.evaluation-set/v1",
        "evaluation_set_id": "eval-fixture",
        "evaluation_set_version": "v1",
        "evaluation_set_name": "Fixture",
        "research_role": role,
        "training_eligible": False,
        "record_count": len(rows),
        "records_uri": evaluation_records_uri,
        "records_checksum": dataforge_checksum(evaluation_raw.decode("utf-8")),
        "source_refs": [],
        "freeze_policy": "evaluation-only-v1",
        "created_at": "2026-08-11T00:00:00+00:00",
    }
    freeze_identity = {
        "evaluation_set_id": evaluation_manifest["evaluation_set_id"],
        "evaluation_set_version": evaluation_manifest["evaluation_set_version"],
        "research_role": role,
        "training_eligible": False,
        "records_checksum": evaluation_manifest["records_checksum"],
        "record_count": len(rows),
        "source_refs": [],
        "freeze_policy": "evaluation-only-v1",
    }
    evaluation_manifest["freeze_checksum"] = dataforge_checksum(freeze_identity)
    evaluation_manifest["manifest_checksum"] = manifest_checksum(evaluation_manifest)
    evaluation_manifest_key = f"{evaluation_root}/manifest.json"
    evaluation_uri = dataset_store.put_json(
        evaluation_manifest_key,
        evaluation_manifest,
    ).uri
    evaluation_identity = {
        "manifest_uri": evaluation_uri,
        "manifest_checksum": evaluation_manifest["manifest_checksum"],
        "evaluation_set_id": "eval-fixture",
        "evaluation_set_version": "v1",
        "research_role": role,
        "records_uri": evaluation_records_uri,
        "records_checksum": evaluation_manifest["records_checksum"],
    }

    artifact_store = runtime.for_role("artifact")
    pair_id = "pair-fixture"
    base_values = base_answers or [str(row.get("gold_reference") or "") for row in rows]
    adapter_values = adapter_answers or list(base_values)
    base_reasons = base_finish or ["stop"] * len(rows)
    adapter_reasons = adapter_finish or ["stop"] * len(rows)
    base_run, base_ref, base_key = _publish_run(
        artifact_store,
        pair_id=pair_id,
        mode="base",
        records=rows,
        answers=base_values,
        finish_reasons=base_reasons,
        evaluation_identity=evaluation_identity,
        fingerprint="runtime-sha",
    )
    order = adapter_order or list(range(len(rows)))
    ordered_records = [rows[index] for index in order]
    ordered_answers = [adapter_values[index] for index in order]
    ordered_reasons = [adapter_reasons[index] for index in order]
    _, adapter_ref, adapter_key = _publish_run(
        artifact_store,
        pair_id=pair_id,
        mode="adapter",
        records=ordered_records,
        answers=ordered_answers,
        finish_reasons=ordered_reasons,
        evaluation_identity=evaluation_identity,
        fingerprint=adapter_fingerprint,
    )
    pair: dict[str, Any] = {
        "schema": "cognityx.inference.pair/v1",
        "status": "completed",
        "inference_pair_id": pair_id,
        "experiment_id": "exp-fixture",
        "comparison_id": "comparison-fixture",
        "pair_validation": "passed",
        "mismatch_reasons": [],
        "started_at": "2026-08-11T00:00:00+00:00",
        "completed_at": "2026-08-11T00:01:00+00:00",
        "evaluation_set": evaluation_identity,
        "base_run": base_ref,
        "adapter_run": adapter_ref,
        "adapter_manifest_uri": "storage://local-main/models/adapters/a/1/manifest.json",
        "research_context": {"experiment_id": "exp-fixture"},
    }
    pair["manifest_checksum"] = manifest_checksum(pair)
    pair_key = f"inference/research/pairs/{pair_id}/manifest.json"
    pair_uri = artifact_store.put_json(pair_key, pair).uri
    assert base_run["record_count"] == len(rows)
    return PairFixture(runtime, pair_uri, pair_key, base_key, adapter_key)


def _publish_run(
    store: Any,
    *,
    pair_id: str,
    mode: str,
    records: list[dict[str, Any]],
    answers: list[str | None],
    finish_reasons: list[str],
    evaluation_identity: dict[str, Any],
    fingerprint: str,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    run_id = f"run-{mode}"
    predictions = []
    for index, (record, answer, finish_reason) in enumerate(
        zip(records, answers, finish_reasons, strict=True),
        start=1,
    ):
        predictions.append(
            {
                "prediction_id": f"prediction-{mode}-{index}",
                "inference_run_id": run_id,
                "inference_pair_id": pair_id,
                "mode": mode,
                "evaluation_record_id": record["record_id"],
                "evaluation_set_id": evaluation_identity["evaluation_set_id"],
                "evaluation_set_version": evaluation_identity["evaluation_set_version"],
                "research_role": evaluation_identity["research_role"],
                "source_record_id": record.get("source_record_id"),
                "source_reference_id": record.get("source_reference_id"),
                "fact_group_id": record.get("fact_group_id"),
                "knowledge_unit_id": record.get("knowledge_unit_id"),
                "question": record.get("question"),
                "generated_answer": answer,
                "reference_answer": record.get("gold_reference"),
                "record_provenance": record.get("record_provenance"),
                "source_evidence": record.get("source_evidence"),
                "input_tokens": 10,
                "output_tokens": 10,
                "finish_reason": finish_reason,
                "thinking": {
                    "requested": "disabled",
                    "effective": "disabled",
                    "mechanism": "fixture",
                },
                "runtime_fingerprint_sha256": fingerprint,
                "adapter": {"adapter_id": "adapter-fixture"}
                if mode == "adapter"
                else None,
            }
        )
    content = jsonl_document(predictions)
    root = f"inference/research/runs/{run_id}"
    predictions_key = f"{root}/predictions.jsonl"
    predictions_uri = store.put_bytes(
        predictions_key,
        content,
        media_type="application/x-ndjson",
    ).uri
    run: dict[str, Any] = {
        "schema": "cognityx.inference.run/v1",
        "status": "completed",
        "inference_run_id": run_id,
        "inference_pair_id": pair_id,
        "experiment_id": "exp-fixture",
        "comparison_id": "comparison-fixture",
        "arm_id": None,
        "mode": mode,
        "started_at": "2026-08-11T00:00:00+00:00",
        "completed_at": "2026-08-11T00:00:30+00:00",
        "base_model": {"name": "Qwen/Qwen3-8B"},
        "runtime_fingerprint": {"sha256": fingerprint},
        "adapter": {"adapter_id": "adapter-fixture"} if mode == "adapter" else None,
        "training_lineage": None,
        "evaluation_set": evaluation_identity,
        "record_count": len(predictions),
        "aggregate_metrics": {},
        "research_context": {"experiment_id": "exp-fixture"},
        "predictions_uri": predictions_uri,
        "predictions_checksum": sha256_bytes(content),
    }
    run["manifest_checksum"] = manifest_checksum(run)
    manifest_key = f"{root}/manifest.json"
    manifest_uri = store.put_json(manifest_key, run).uri
    reference = {
        "inference_run_id": run_id,
        "manifest_uri": manifest_uri,
        "manifest_checksum": run["manifest_checksum"],
        "predictions_uri": predictions_uri,
        "predictions_checksum": run["predictions_checksum"],
        "runtime_fingerprint_sha256": fingerprint,
    }
    return run, reference, predictions_key
