"""Stable checksum helpers shared by input verification and publication."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any


def canonical_json(value: Any) -> bytes:
    """Serialize scientific identity without provider- or path-specific details."""
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    """Return a lowercase SHA-256 digest."""
    return hashlib.sha256(value).hexdigest()


def manifest_checksum(value: Mapping[str, Any]) -> str:
    """Reproduce Cognityx manifest checksums without self-reference."""
    return sha256_bytes(
        canonical_json(
            {key: item for key, item in value.items() if key != "manifest_checksum"}
        )
    )


def dataforge_checksum(value: Any) -> str:
    """Reproduce the checksum rule used by frozen DataForge records."""
    return sha256_bytes(canonical_json(value))


def json_document(value: Mapping[str, Any]) -> bytes:
    """Serialize a human-readable immutable JSON artifact."""
    return (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def jsonl_document(rows: Sequence[Mapping[str, Any]]) -> bytes:
    """Serialize immutable JSONL with one canonical object per line."""
    return b"".join(canonical_json(dict(row)) + b"\n" for row in rows)
