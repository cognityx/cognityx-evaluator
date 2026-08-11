from __future__ import annotations

from cognityx_evaluator.cli import build_parser


def test_cli_supports_deterministic_pair_evaluation():
    args = build_parser().parse_args(
        [
            "evaluate",
            "pair",
            "--pair-manifest",
            "storage://local-main/artifacts/pair/manifest.json",
            "--storage-root",
            "/tmp/storage",
            "--deterministic-only",
        ]
    )
    assert args.command == "evaluate"
    assert args.target == "pair"
    assert args.deterministic_only is True
