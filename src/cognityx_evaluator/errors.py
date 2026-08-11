"""Public evaluator failures with stable machine-readable codes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class EvaluatorError(RuntimeError):
    """A validation, scoring, or immutable-publication failure."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        """Return a safe API/CLI representation."""
        return {
            "error": self.code,
            "message": str(self),
            "details": self.details,
        }
