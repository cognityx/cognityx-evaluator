"""Command-line entry point for immutable pair evaluation."""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path
from typing import Any

from cognityx_storage import StorageConfig, StorageRuntime

from cognityx_evaluator.configuration import (
    EvaluatorConfig,
    JudgeConfig,
    TrackingConfig,
)
from cognityx_evaluator.errors import EvaluatorError
from cognityx_evaluator.evaluator import evaluate_pair


def build_parser() -> argparse.ArgumentParser:
    """Build the public `cognityx-evaluator evaluate pair` command tree."""
    parser = argparse.ArgumentParser(prog="cognityx-evaluator")
    commands = parser.add_subparsers(dest="command", required=True)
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
    return parser


def main(argv: list[str] | None = None) -> int:
    """Evaluate a pair and print its authoritative manifest reference."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        runtime = _storage_runtime(args.storage_config, args.storage_root)
        judge = None
        if args.judge_config and not args.deterministic_only:
            value = _read_config(Path(args.judge_config))
            selected = value.get("judge", value)
            if not isinstance(selected, dict):
                raise ValueError("judge configuration must be an object")
            judge = JudgeConfig.from_dict(selected)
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
        parser.exit(2, json.dumps(payload, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": "completed",
                "evaluator_run_id": result.manifest["evaluator_run_id"],
                "manifest_uri": result.manifest_uri,
                "manifest_checksum": result.manifest["manifest_checksum"],
                "tracking": {
                    "status": result.tracking.status,
                    "backend": result.tracking.backend,
                    "external_run_id": result.tracking.external_run_id,
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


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
