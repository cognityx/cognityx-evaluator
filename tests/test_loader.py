from __future__ import annotations

import json

import pytest
from conftest import finance_record, make_pair

from cognityx_evaluator.errors import EvaluatorError
from cognityx_evaluator.loader import PairLoader


def test_loads_current_inference_pair_and_missing_optional_training_lineage(tmp_path):
    fixture = make_pair(tmp_path)
    bundle = PairLoader(fixture.runtime).load(fixture.pair_uri)

    assert bundle.pair["pair_validation"] == "passed"
    assert bundle.base.manifest["training_lineage"] is None
    assert bundle.adapter.manifest["training_lineage"] is None
    assert [row["record_id"] for row in bundle.evaluation_records] == ["record-1"]
    assert bundle.base.predictions[0]["finish_reason"] == "stop"


def test_rejects_pair_checksum_change(tmp_path):
    fixture = make_pair(tmp_path)
    store = fixture.runtime.for_role("artifact")
    path = store.native_path(fixture.pair_key)
    pair = json.loads(path.read_text(encoding="utf-8"))
    pair["comparison_id"] = "tampered"
    path.write_text(json.dumps(pair), encoding="utf-8")

    with pytest.raises(EvaluatorError, match="pair checksum") as captured:
        PairLoader(fixture.runtime).load(fixture.pair_uri)
    assert captured.value.code == "manifest_checksum_mismatch"


def test_rejects_prediction_checksum_change(tmp_path):
    fixture = make_pair(tmp_path)
    store = fixture.runtime.for_role("artifact")
    path = store.native_path(fixture.base_predictions_key)
    path.write_bytes(path.read_bytes() + b"{}\n")

    with pytest.raises(EvaluatorError) as captured:
        PairLoader(fixture.runtime).load(fixture.pair_uri)
    assert captured.value.code == "prediction_checksum_mismatch"


def test_rejects_record_order_change_even_when_checksums_are_valid(tmp_path):
    records = [finance_record("record-1"), finance_record("record-2")]
    fixture = make_pair(tmp_path, records=records, adapter_order=[1, 0])

    with pytest.raises(EvaluatorError) as captured:
        PairLoader(fixture.runtime).load(fixture.pair_uri)
    assert captured.value.code == "record_order_mismatch"


def test_rejects_runtime_fingerprint_change(tmp_path):
    fixture = make_pair(tmp_path, adapter_fingerprint="different-runtime")

    with pytest.raises(EvaluatorError) as captured:
        PairLoader(fixture.runtime).load(fixture.pair_uri)
    assert captured.value.code == "runtime_fingerprint_mismatch"
