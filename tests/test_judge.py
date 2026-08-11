from __future__ import annotations

import json

from cognityx_evaluator.configuration import JudgeConfig
from cognityx_evaluator.judge import InferenceSemanticJudge, build_blind_payload


class FakeHTTPResponse:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps(self.value).encode("utf-8")


def _decision():
    return {
        "answer_correctness": "passed",
        "required_fact_completeness": "passed",
        "fatal_contradiction": False,
        "source_faithfulness": "passed",
        "supported_claims": ["fact"],
        "unsupported_claims": [],
        "missing_required_facts": [],
        "reason_codes": [],
    }


def test_inference_judge_uses_cognityx_boundary_and_disabled_thinking(monkeypatch):
    captured = {}

    def urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeHTTPResponse(
            {
                "choices": [{"message": {"content": json.dumps(_decision())}}],
                "cognityx": {"provider": "local", "runtime_fingerprint": "sha"},
            }
        )

    monkeypatch.setattr("cognityx_evaluator.judge.urllib_request.urlopen", urlopen)
    judge = InferenceSemanticJudge(
        JudgeConfig(
            base_url="http://127.0.0.1:8013",
            model="judge-model",
            backend="vllm",
            retries=0,
        )
    )
    payload = build_blind_payload(
        {"question": "Question", "gold_reference": "Answer"},
        "Candidate",
        ("answer_correctness",),
        prompt_version="fixture/v1",
    )
    result = judge.evaluate(payload)

    assert result.decision == _decision()
    assert captured["url"].endswith("/v1/chat/completions")
    assert captured["body"]["cognityx"]["thinking"] == "disabled"
    assert captured["body"]["cognityx"]["backend"] == "vllm"
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert not {"base", "adapter", "treatment", "winner"}.intersection(payload)


def test_malformed_inference_judge_output_is_retained_but_not_scored(monkeypatch):
    monkeypatch.setattr(
        "cognityx_evaluator.judge.urllib_request.urlopen",
        lambda request, timeout: FakeHTTPResponse(
            {"choices": [{"message": {"content": '{"winner":"first"}'}}]}
        ),
    )
    judge = InferenceSemanticJudge(
        JudgeConfig(
            base_url="http://127.0.0.1:8013",
            model="judge-model",
            retries=0,
        )
    )
    result = judge.evaluate(
        {
            "question": "Question",
            "candidate": "Candidate",
            "unresolved_dimensions": ["answer_correctness"],
        }
    )

    assert result.decision is None
    assert result.attempts[0]["status"] == "rejected"
    assert "comparison fields" in result.attempts[0]["error"]
