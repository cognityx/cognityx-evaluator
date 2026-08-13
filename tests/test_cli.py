from __future__ import annotations

import json

import pytest

from cognityx_evaluator.cli import build_parser, main, resolve_judge_configuration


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


def test_config_show_without_file_is_static_deterministic_only(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        "cognityx_evaluator.cli._storage_runtime",
        lambda *_args: pytest.fail("Storage was opened"),
    )
    monkeypatch.setattr(
        "cognityx_evaluator.cli.evaluate_pair",
        lambda *_args, **_kwargs: pytest.fail("evaluation ran"),
    )

    assert main(["config", "show"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["master_config"]["kind"] == "built-in"
    assert shown["effective"]["deterministic_only"] is True


def test_explicit_judge_config_reports_hash_without_secret_value(
    tmp_path, capsys
) -> None:
    path = tmp_path / "judge.toml"
    path.write_text(
        "[judge]\n"
        'base_url="https://user:password@example.test/v1?access_token=URI_SECRET"\n'
        'model="judge"\napi_key_env="SECRET_VALUE"\n',
        encoding="utf-8",
    )

    assert main(["config", "validate", "--judge-config", str(path)]) == 0
    output = capsys.readouterr().out
    shown = json.loads(output)
    assert (
        shown["master_config"]["sha256"]
        == __import__("hashlib").sha256(path.read_bytes()).hexdigest()
    )
    assert "user:password" not in output
    assert "URI_SECRET" not in output
    assert "SECRET_VALUE" not in output
    assert shown["field_sources"]["judge.model"] == str(path.resolve())
    assert shown["field_sources"]["judge.retries"] == "built-in"
    assert resolve_judge_configuration(path).judge is not None


def test_missing_judge_config_returns_nonzero_json(tmp_path, capsys) -> None:
    assert (
        main(["config", "validate", "--judge-config", str(tmp_path / "missing")]) == 2
    )
    assert json.loads(capsys.readouterr().out)["valid"] is False
