"""Validated evaluator, semantic-judge, and tracking configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class JudgeConfig:
    """Exact Cognityx Inference settings for optional semantic adjudication."""

    base_url: str
    model: str
    provider: str = "local"
    backend: str = "vllm"
    profile: str = "bf16"
    model_revision: str | None = None
    prompt_version: str = "candidate-blind-semantic-judge/v1"
    temperature: float = 0.0
    seed: int | None = 0
    timeout_seconds: float = 120.0
    retries: int = 2
    max_output_tokens: int = 512
    api_key_env: str = "COGNITYX_INFERENCE_API_KEY"

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("Judge base_url must be an absolute HTTP(S) URL")
        if not self.model.strip():
            raise ValueError("Judge model cannot be empty")
        if self.temperature < 0:
            raise ValueError("Judge temperature cannot be negative")
        if self.timeout_seconds <= 0:
            raise ValueError("Judge timeout_seconds must be positive")
        if self.retries < 0:
            raise ValueError("Judge retries cannot be negative")
        if self.max_output_tokens <= 0:
            raise ValueError("Judge max_output_tokens must be positive")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "JudgeConfig":
        """Build a validated judge configuration from JSON/TOML data."""
        return cls(**value)

    def public_identity(self) -> dict[str, Any]:
        """Return reproducibility settings without reading or exposing secrets."""
        return {
            "boundary": "cognityx-inference",
            "base_url": self.base_url.rstrip("/"),
            "model": self.model,
            "provider": self.provider,
            "backend": self.backend,
            "profile": self.profile,
            "model_revision": self.model_revision,
            "prompt_version": self.prompt_version,
            "temperature": self.temperature,
            "seed": self.seed,
            "timeout_seconds": self.timeout_seconds,
            "retries": self.retries,
            "max_output_tokens": self.max_output_tokens,
            "thinking": "disabled",
        }


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    """Optional secondary run-index configuration."""

    backend: str = "none"
    tracking_uri: str | None = None
    experiment_name: str | None = None
    parent_run_id: str | None = None
    failure_policy: str = "warn"

    def __post_init__(self) -> None:
        if self.backend not in {"none", "mlflow"}:
            raise ValueError("Tracking backend must be none or mlflow")
        if self.failure_policy not in {"warn", "error"}:
            raise ValueError("Tracking failure_policy must be warn or error")
        if self.backend == "mlflow" and not self.experiment_name:
            raise ValueError("MLflow tracking requires experiment_name")


@dataclass(frozen=True, slots=True)
class EvaluatorConfig:
    """Stable rule and plan versions used by one evaluator run."""

    plan_version: str = "grounded-correct-evaluation/v1"
    deterministic_rule_version: str = "typed-deterministic-gates/v2"
    judge: JudgeConfig | None = None
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    @property
    def deterministic_only(self) -> bool:
        """Return whether unresolved meaning must remain for human review."""
        return self.judge is None
