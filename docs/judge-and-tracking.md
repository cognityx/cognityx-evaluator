# Semantic judge and tracking

The optional judge receives only the question, frozen requirements, frozen
reference and evidence, the candidate, and the unresolved dimension names. It
does not receive base/adapter labels, treatment names, previous scores, or a
requested winner. The stored judge payload provides an audit of this candidate
blindness.

Judge configuration records the Cognityx Inference URL, model, provider,
backend, revision, profile, prompt version, temperature, seed, timeout, retries,
and output limit. Thinking is disabled. Raw attempts are stored separately. A
malformed or unavailable judge response produces `evaluation_error`; no score
is invented.

Tracking defaults to `none`. Optional MLflow tracking supports SQLite or a
remote tracking URI, an experiment name, a parent run ID, and `warn` or `error`
failure policy. It logs compact summary metrics and Storage references only.
Prediction and score blobs remain in Storage. With `warn`, tracking failure does
not invalidate the already-published Storage run.

The existing Evaluator tracking configuration and tracker imports are retained
as compatibility adapters over `cognityx-observability`. Evaluator still owns
role-separated summary preparation; the shared package owns NoOp and MLflow
session mechanics, parent relationships, artifact-reference export, and
failure containment.
