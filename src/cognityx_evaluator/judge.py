"""Candidate-blind semantic adjudication through Cognityx Inference only."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from urllib import request as urllib_request

from cognityx_evaluator.checksums import canonical_json, sha256_bytes
from cognityx_evaluator.configuration import JudgeConfig

_DIMENSION_VALUES = frozenset({"passed", "failed", "unresolved"})
_FORBIDDEN_OUTPUT_KEYS = frozenset(
    {"winner", "pair_outcome", "preferred_candidate", "treatment"}
)
_SYSTEM_PROMPT = (
    "Evaluate exactly one saved candidate answer against only the frozen material "
    "supplied below. Do not compare it with another answer or infer any experimental "
    "treatment. Return one JSON object with answer_correctness, "
    "required_fact_completeness, fatal_contradiction, source_faithfulness, "
    "supported_claims, unsupported_claims, missing_required_facts, and reason_codes. "
    "Dimension values must be passed, failed, or unresolved. fatal_contradiction must "
    "be true, false, or null. List fields must contain strings. Do not rewrite the "
    "reference answer and do not add outside knowledge."
)


@dataclass(frozen=True, slots=True)
class JudgeResult:
    """Validated semantic decision plus every raw attempt."""

    decision: dict[str, Any] | None
    attempts: tuple[dict[str, Any], ...]


class SemanticJudge(Protocol):
    """Small injectable boundary used by the scoring engine."""

    def evaluate(self, payload: Mapping[str, Any]) -> JudgeResult: ...

    def public_identity(self) -> Mapping[str, Any]: ...


def build_blind_payload(
    record: Mapping[str, Any],
    candidate: str,
    unresolved_dimensions: tuple[str, ...],
    *,
    prompt_version: str,
) -> dict[str, Any]:
    """Build the complete judge input without treatment or comparison labels."""
    return {
        "prompt_version": prompt_version,
        "question": record.get("question", record.get("input")),
        "answer_requirements": record.get("answer_requirements"),
        "source_answerability": record.get("source_answerability"),
        "reference_answer": record.get(
            "gold_reference", record.get("reference_answer")
        ),
        "source_evidence": record.get("source_evidence"),
        "record_provenance": record.get("record_provenance"),
        "candidate": candidate,
        "unresolved_dimensions": list(unresolved_dimensions),
    }


class InferenceSemanticJudge:
    """Call the Cognityx Inference HTTP boundary with strict JSON output."""

    def __init__(self, config: JudgeConfig) -> None:
        self.config = config

    def public_identity(self) -> Mapping[str, Any]:
        """Return secret-free judge runtime and generation settings."""
        return self.config.public_identity()

    def evaluate(self, payload: Mapping[str, Any]) -> JudgeResult:
        """Retry malformed or unavailable responses without inventing a score."""
        attempts: list[dict[str, Any]] = []
        for attempt_number in range(1, self.config.retries + 2):
            attempt: dict[str, Any] = {
                "attempt": attempt_number,
                "payload": dict(payload),
                "payload_sha256": sha256_bytes(canonical_json(payload)),
                "judge": self.config.public_identity(),
            }
            try:
                response = self._request(payload)
                attempt["raw_response"] = response
                content = self._response_content(response)
                decision = _validate_decision(json.loads(_json_text(content)))
                attempt["status"] = "accepted"
                attempt["decision"] = decision
                attempt["judge_runtime"] = response.get("cognityx")
                attempts.append(attempt)
                return JudgeResult(decision, tuple(attempts))
            except Exception as exc:
                attempt["status"] = "rejected"
                attempt["error_type"] = type(exc).__name__
                attempt["error"] = str(exc)
                attempts.append(attempt)
        return JudgeResult(None, tuple(attempts))

    def _request(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        body = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": canonical_json(payload).decode("utf-8"),
                },
            ],
            "response_format": {"type": "json_object"},
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "max_tokens": self.config.max_output_tokens,
            "cognityx": {
                "provider": self.config.provider,
                "backend": self.config.backend,
                "profile": self.config.profile,
                "model_revision": self.config.model_revision,
                "max_output_tokens": self.config.max_output_tokens,
                "thinking": "disabled",
                "load_policy": "require_loaded",
                "timeouts": {"request": self.config.timeout_seconds},
                "request_metadata": {
                    "purpose": "evaluator_semantic_judge",
                    "prompt_version": self.config.prompt_version,
                },
            },
        }
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.config.api_key_env)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        outgoing = urllib_request.Request(
            f"{self.config.base_url.rstrip('/')}/v1/chat/completions",
            data=canonical_json(body),
            headers=headers,
            method="POST",
        )
        with urllib_request.urlopen(
            outgoing,
            timeout=self.config.timeout_seconds,
        ) as response:
            value = json.loads(response.read())
        if not isinstance(value, dict):
            raise ValueError("Cognityx Inference judge response must be an object")
        return value

    @staticmethod
    def _response_content(response: Mapping[str, Any]) -> str:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Judge response has no choices")
        first = choices[0]
        if not isinstance(first, Mapping):
            raise ValueError("Judge response choice is malformed")
        message = first.get("message")
        if not isinstance(message, Mapping) or not isinstance(
            message.get("content"), str
        ):
            raise ValueError("Judge response has no text content")
        return str(message["content"])


def _json_text(value: str) -> str:
    text = value.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _validate_decision(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Judge output must be one JSON object")
    forbidden = sorted(_FORBIDDEN_OUTPUT_KEYS.intersection(value))
    if forbidden:
        raise ValueError(f"Judge output contains comparison fields: {forbidden}")
    for name in (
        "answer_correctness",
        "required_fact_completeness",
        "source_faithfulness",
    ):
        if value.get(name) not in _DIMENSION_VALUES:
            raise ValueError(f"Judge field {name} has an invalid value")
    fatal_contradiction = value.get("fatal_contradiction")
    if (
        fatal_contradiction is not True
        and fatal_contradiction is not False
        and fatal_contradiction is not None
    ):
        raise ValueError("Judge field fatal_contradiction must be boolean or null")
    for name in (
        "supported_claims",
        "unsupported_claims",
        "missing_required_facts",
        "reason_codes",
    ):
        values = value.get(name)
        if not isinstance(values, list) or any(
            not isinstance(item, str) for item in values
        ):
            raise ValueError(f"Judge field {name} must be a list of strings")
    return {
        "answer_correctness": value["answer_correctness"],
        "required_fact_completeness": value["required_fact_completeness"],
        "fatal_contradiction": value["fatal_contradiction"],
        "source_faithfulness": value["source_faithfulness"],
        "supported_claims": list(value["supported_claims"]),
        "unsupported_claims": list(value["unsupported_claims"]),
        "missing_required_facts": list(value["missing_required_facts"]),
        "reason_codes": list(value["reason_codes"]),
    }
