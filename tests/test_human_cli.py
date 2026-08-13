from types import SimpleNamespace

import pytest

from cognityx_evaluator import cli
from cognityx_evaluator.human import render_human


def test_human_renderer_preserves_full_identifiers_and_empty_results() -> None:
    assert render_human([]) == "No records."
    checksum = "b" * 64
    uri = "storage://local-main/artifacts/evaluation/manifest.json"
    output = render_human({"manifest_checksum": checksum, "manifest_uri": uri})
    assert checksum in output
    assert uri in output
    assert "\x1b" not in output


def test_config_human_calls_static_resolver_once(monkeypatch, capsys) -> None:
    calls = 0

    class Resolution:
        def to_dict(self):
            return {
                "component": "evaluator",
                "valid": True,
                "master_config": {"kind": "built-in", "sha256": None},
                "config_layers": [],
                "overrides": [],
                "effective": {"deterministic_only": True},
                "warnings": [],
                "errors": [],
            }

    def resolve(path):
        nonlocal calls
        calls += 1
        return Resolution()

    monkeypatch.setattr(cli, "resolve_judge_configuration", resolve)
    assert cli.main(["config", "show", "--human"]) == 0
    assert calls == 1
    output = capsys.readouterr().out
    assert "Component: evaluator" in output
    assert not output.lstrip().startswith("{")


def test_evaluate_human_invokes_domain_operation_once(monkeypatch, capsys) -> None:
    calls = 0
    monkeypatch.setattr(cli, "_storage_runtime", lambda *_: object())

    def evaluate(*args, **kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            manifest={
                "evaluator_run_id": "eval-full-id",
                "manifest_checksum": "c" * 64,
            },
            manifest_uri="storage://local-main/artifacts/eval/manifest.json",
            tracking=SimpleNamespace(
                status="recorded", backend="none", external_run_id=None
            ),
        )

    monkeypatch.setattr(cli, "evaluate_pair", evaluate)
    assert (
        cli.main(
            [
                "evaluate",
                "pair",
                "--pair-manifest",
                "storage://local-main/artifacts/pair/manifest.json",
                "--human",
            ]
        )
        == 0
    )
    assert calls == 1
    output = capsys.readouterr().out
    assert "eval-full-id" in output
    assert "c" * 64 in output


def test_evaluate_human_preserves_domain_error_on_stderr(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "_storage_runtime", lambda *_: object())
    monkeypatch.setattr(
        cli,
        "evaluate_pair",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("invalid pair")),
    )

    with pytest.raises(SystemExit) as captured:
        cli.main(
            [
                "evaluate",
                "pair",
                "--pair-manifest",
                "storage://local-main/artifacts/pair/manifest.json",
                "--human",
            ]
        )

    output = capsys.readouterr()
    assert captured.value.code == 2
    assert output.out == ""
    assert "Error: configuration_invalid" in output.err
