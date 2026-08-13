# Cognityx Evaluator

Cognityx Evaluator checks answers that Cognityx Inference has already saved. It
does not train, serve, or rerun a candidate model. Its purpose is to turn one
verified base-and-adapter prediction pair into an immutable, auditable score.

```text
DataForge evaluation set
  -> Training adapter
  -> Inference pair
  -> Evaluator run
  -> later experiment publisher
```

DataForge owns the frozen questions, references, requirements, and evidence.
Training owns optimization and adapter publication. Inference owns model
execution and prediction publication. Evaluator owns per-answer scoring. A
later experiment component will own treatment orchestration, multi-seed
statistics, stop/go decisions, and Git result publication.

Exact checks run before any model judge. When meaning remains unresolved, an
optional judge is called only through Cognityx Inference. It sees one candidate
at a time without treatment labels. Storage is authoritative; MLflow is an
optional searchable index.

An exact check can prove that a required identifier or number is present, but
presence alone does not prove what the sentence means. Positive semantic
scores are therefore conservative, and a base-versus-adapter result is reported
only when both answers have a finalized score. Missing evidence is reported as
an unresolved comparison, not as a tie.

## Inspect judge configuration

The optional judge file defines a scientific scoring method, so it remains an
explicit input rather than an ambient component setting. Inspect it without
Storage, pair-manifest reads, provider calls, tracking, or publication:

```bash
cognityx-evaluator config show
cognityx-evaluator config validate --judge-config judge.toml
```

Add `--human` when a person is reading a configuration report or completed
pair-evaluation result. JSON remains the unchanged default. The readable view
uses the same already-redacted payload and never causes configuration inspection
to load a pair, contact a judge/provider, initialize tracking, or publish.

```bash
cognityx-evaluator config show --human
cognityx-evaluator config validate --judge-config judge.toml --human
cognityx-evaluator evaluate pair --pair-manifest <storage-uri> --human
```

Without a judge file, the report truthfully shows the built-in
deterministic-only state. With a file, it reports the normalized path, exact
file-byte SHA-256, secret-safe effective judge identity, and validation result.
