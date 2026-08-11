# Cognityx Evaluator

`cognityx-evaluator` decides how well two already-generated model answers satisfy
a frozen test. It does not train a model and it does not run the candidate model
again. Instead, it verifies an immutable Cognityx Inference pair, checks each
answer independently, and publishes an auditable scoring run through Cognityx
Storage.

Here is its place in the application flow:

```text
DataForge freezes evaluation data
  -> Training publishes an adapter
  -> Inference publishes base and adapter predictions
  -> Evaluator scores those saved predictions
  -> a later experiment publisher compares seeds and publishes results
```

Checks that have an exact answer run first. For example, the evaluator can
verify an exact identifier, a number with its role and unit, or every member of
a required set. These are deterministic checks: the same input always produces
the same result. Finding a required value proves coverage, but it does not by
itself prove the meaning of the sentence. Only unresolved meaning is sent to an
optional semantic judge, and that judge sees one answer without being told
whether it came from the base model or adapter. This hiding of treatment
identity is called candidate blindness.

Cognityx Storage is the authoritative record. MLflow is an optional secondary
index and is disabled by default.

## Quick start

```bash
uv sync --all-extras --dev
uv run cognityx-evaluator evaluate pair \
  --pair-manifest storage://local-main/artifacts/inference/research/pairs/PAIR/manifest.json \
  --storage-root .cognityx/storage \
  --deterministic-only
```

Without a configured judge, unresolved semantic dimensions are marked
`needs_review`; they are never guessed. See the
[documentation](docs/index.md) for schemas, validation rules, and judge setup.

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy .
uv run mkdocs build --strict
uv build
```
