# Semantic-judge research readiness

This checklist prepares Evaluator to score an already-generated research pair.
It does not choose a research model, call a judge, change a score, or start a
research run.

## Public configuration boundary

Run the public pair command with `--judge-config PATH` and do not add
`--deterministic-only`. The JSON or TOML file must contain a `judge` object with:

- the Cognityx Inference `base_url`;
- a frozen judge `model` and `model_revision`;
- `provider`, `backend`, and `profile` values accepted by that Inference service;
- a frozen `prompt_version`, normally
  `candidate-blind-semantic-judge/v1`;
- deterministic generation settings such as `temperature = 0` and a seed;
- request timeout, retries, and maximum output tokens.

The configured model must already be available through the Cognityx Inference
HTTP service. Evaluator requests `load_policy = "require_loaded"`; it does not
embed a vendor model library or privately load judge weights. The research
protocol must choose and freeze the judge model and runtime before execution.

## Decision behavior

Evaluator first checks exact identifiers, typed numbers, required sets,
qualifiers, forbidden claims, and explicit contradictions. When those hard
checks fully decide a dimension, the semantic judge cannot overwrite it. Only
the unresolved dimension names and one candidate-blind payload are sent to the
judge.

If the judge returns a valid decision, it fills only unresolved values. If the
service is unavailable or its response is malformed after all retries, the
candidate becomes `evaluation_error`; Evaluator never invents a score.

The primary endpoint is:

```text
grounded_correct =
  answer correctness passed
  AND required fact completeness passed
  AND no fatal contradiction
```

Source faithfulness remains a separate dimension. Therefore
`grounded_correct` can be `true` or `false` while source faithfulness is still
unresolved. In that case the whole candidate remains `needs_review`, and pair
comparison stays `comparison_unresolved` until both candidates are fully
scored. This is the current intentional contract.

## Before a future research run

- [ ] Freeze the judge model, model revision, backend, profile, and prompt
  version in the research protocol.
- [ ] Confirm the declared judge model is already loaded behind the named
  Cognityx Inference boundary.
- [ ] Confirm the evaluation plan supplies candidate-blind requirements,
  reference material, and source evidence.
- [ ] Use a judge configuration file and omit `--deterministic-only`.
- [ ] Verify timeout, retry, output-limit, temperature, and seed settings.
- [ ] Choose the existing tracking profile (`none` or `mlflow`) without making
  MLflow authoritative; scores and judge attempts remain in Storage.
- [ ] Run preflight and a synthetic contract test before any scientific work.
