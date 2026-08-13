"""Command-line entry point for immutable pair evaluation."""

from __future__ import annotations

import argparse
import json
import tomllib
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from cognityx_storage import StorageConfig, StorageRuntime

from cognityx_evaluator.configuration import (
    EvaluatorConfig,
    JudgeConfig,
    TrackingConfig,
)
from cognityx_evaluator.errors import EvaluatorError
from cognityx_evaluator.evaluator import evaluate_pair
from cognityx_evaluator.human import render_human


def build_parser() -> argparse.ArgumentParser:
    """Build the public `cognityx-evaluator evaluate pair` command tree."""
    parser = argparse.ArgumentParser(prog="cognityx-evaluator")
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config", help="Inspect semantic judge settings")
    config_commands = config.add_subparsers(dest="config_action", required=True)
    for name in ("show", "validate"):
        selected = config_commands.add_parser(name)
        selected.add_argument("--judge-config", type=Path)
        selected.add_argument("--human", action="store_true")
    evaluate = commands.add_parser("evaluate", help="Score saved Inference output")
    targets = evaluate.add_subparsers(dest="target", required=True)
    pair = targets.add_parser("pair", help="Score one verified base/adapter pair")
    pair.add_argument("--pair-manifest", required=True)
    storage = pair.add_mutually_exclusive_group()
    storage.add_argument("--storage-config")
    storage.add_argument("--storage-root")
    pair.add_argument("--experiment-id")
    pair.add_argument("--evaluator-run-id")
    pair.add_argument("--judge-config")
    pair.add_argument("--deterministic-only", action="store_true")
    pair.add_argument("--tracking-backend", choices=("none", "mlflow"), default="none")
    pair.add_argument("--tracking-uri")
    pair.add_argument("--tracking-experiment")
    pair.add_argument("--parent-run-id")
    pair.add_argument(
        "--tracking-failure-policy",
        choices=("warn", "error"),
        default="warn",
    )
    pair.add_argument("--human", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Evaluate a pair and print its authoritative manifest reference."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "config":
        try:
            report = resolve_judge_configuration(args.judge_config).to_dict()
        except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
            report = _config_error(args.judge_config, exc)
            _write(report, human=args.human)
            return 2
        _write(report, human=args.human)
        return 0
    try:
        runtime = _storage_runtime(args.storage_config, args.storage_root)
        judge = None
        if args.judge_config and not args.deterministic_only:
            judge = resolve_judge_configuration(Path(args.judge_config)).judge
        tracking = TrackingConfig(
            backend=args.tracking_backend,
            tracking_uri=args.tracking_uri,
            experiment_name=args.tracking_experiment,
            parent_run_id=args.parent_run_id,
            failure_policy=args.tracking_failure_policy,
        )
        result = evaluate_pair(
            args.pair_manifest,
            storage_runtime=runtime,
            config=EvaluatorConfig(judge=judge, tracking=tracking),
            experiment_id=args.experiment_id,
            evaluator_run_id=args.evaluator_run_id,
        )
    except (EvaluatorError, ValueError) as exc:
        payload = (
            exc.to_dict()
            if isinstance(exc, EvaluatorError)
            else {
                "error": "configuration_invalid",
                "message": str(exc),
            }
        )
        message = (
            render_human(payload) if args.human else json.dumps(payload, sort_keys=True)
        )
        parser.exit(2, message + "\n")
    payload = {
        "status": "completed",
        "evaluator_run_id": result.manifest["evaluator_run_id"],
        "manifest_uri": result.manifest_uri,
        "manifest_checksum": result.manifest["manifest_checksum"],
        "tracking": {
            "status": result.tracking.status,
            "backend": result.tracking.backend,
            "external_run_id": result.tracking.external_run_id,
        },
    }
    _write(payload, human=args.human)
    return 0


def _write(value: Any, *, human: bool) -> None:
    if human:
        print(render_human(value))
    else:
        print(json.dumps(value, indent=2, sort_keys=True))


def _storage_runtime(
    config_file: str | None,
    storage_root: str | None,
) -> StorageRuntime:
    if storage_root:
        return StorageRuntime.from_config(
            StorageConfig.built_in(root=Path(storage_root))
        )
    return StorageRuntime.load(config_file=config_file)


def _read_config(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if path.suffix.lower() == ".json":
        value = json.loads(raw)
    else:
        value = tomllib.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("configuration file must contain an object")
    return value


@dataclass(frozen=True, slots=True)
class JudgeConfigResolution:
    judge: JudgeConfig | None
    path: Path | None
    file_sha256: str | None
    changed_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        effective = {
            "deterministic_only": self.judge is None,
            "judge": _safe_value(asdict(self.judge)) if self.judge else None,
        }
        effective_keys = (
            sorted(f"judge.{name}" for name in asdict(self.judge)) if self.judge else []
        )
        return {
            "component": "evaluator",
            "configuration_kind": "scientific-workload",
            "valid": True,
            "master_config": {
                "kind": "file" if self.path is not None else "built-in",
                "path": str(self.path) if self.path is not None else None,
                "selected_by": "explicit" if self.path is not None else "built-in",
                "sha256": self.file_sha256,
            },
            "config_layers": (
                [
                    {
                        "path": str(self.path),
                        "selected_by": "explicit",
                        "sha256": self.file_sha256,
                        "changed_keys": list(self.changed_keys),
                    }
                ]
                if self.path is not None
                else []
            ),
            "field_sources": {
                key: str(self.path) if key in self.changed_keys else "built-in"
                for key in effective_keys
            },
            "overrides": [],
            "effective": effective,
            "warnings": [],
            "errors": [],
        }


def resolve_judge_configuration(path: str | Path | None) -> JudgeConfigResolution:
    if path is None:
        return JudgeConfigResolution(None, None, None)
    selected_path = Path(path).expanduser().resolve()
    raw = selected_path.read_bytes()
    if selected_path.suffix.lower() == ".json":
        value = json.loads(raw)
    else:
        value = tomllib.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("configuration file must contain an object")
    selected = value.get("judge", value)
    if not isinstance(selected, dict):
        raise ValueError("judge configuration must be an object")
    return JudgeConfigResolution(
        judge=JudgeConfig.from_dict(selected),
        path=selected_path,
        file_sha256=sha256(raw).hexdigest(),
        changed_keys=tuple(sorted(f"judge.{name}" for name in selected)),
    )


def _safe_value(value: Any, key: str = "") -> Any:
    if any(
        marker in key.lower() for marker in ("secret", "password", "token", "api_key")
    ):
        return "<redacted>" if value is not None else None
    if isinstance(value, dict):
        return {str(name): _safe_value(item, str(name)) for name, item in value.items()}
    if isinstance(value, str) and "://" in value:
        return _redacted_uri(value)
    return value


def _redacted_uri(value: str) -> str:
    parsed = urlsplit(value)
    host = parsed.hostname or ""
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    netloc = (
        host
        if parsed.username is not None or parsed.password is not None
        else parsed.netloc
    )
    query = urlencode(
        [
            (
                name,
                "<redacted>"
                if any(
                    marker in name.lower()
                    for marker in ("secret", "password", "token", "api_key")
                )
                else item,
            )
            for name, item in parse_qsl(parsed.query, keep_blank_values=True)
        ]
    )
    return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))


def _config_error(path: Path | None, exc: Exception) -> dict[str, Any]:
    return {
        "component": "evaluator",
        "configuration_kind": "scientific-workload",
        "valid": False,
        "master_config": {
            "kind": "file" if path is not None else "built-in",
            "path": str(path.expanduser().resolve()) if path is not None else None,
            "selected_by": "explicit" if path is not None else "built-in",
            "sha256": None,
        },
        "config_layers": [],
        "field_sources": {},
        "overrides": [],
        "effective": {},
        "warnings": [],
        "errors": [{"code": "configuration_invalid", "message": str(exc)}],
    }
