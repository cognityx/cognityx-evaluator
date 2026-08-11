# Architecture and ownership

The evaluator has four narrow stages:

1. `PairLoader` verifies the pair, both run manifests, prediction checksums,
   frozen evaluation set, record count, order, and runtime fingerprint.
2. Deterministic gates check typed facts such as exact identifiers, numbers,
   sets, qualifiers, forbidden claims, and explicit contradictions.
3. An optional candidate-blind semantic judge resolves only dimensions that
   remain unknown. The judge calls Cognityx Inference, never a vendor SDK.
4. `EvaluatorPublisher` writes scores and summary first, then writes the run
   manifest last as the completed-run signal.

Pair comparison happens only after both candidate scores exist. No language
model is asked which candidate wins. A base win, adapter win, or tie requires
two finalized Boolean `grounded_correct` endpoints. If either endpoint is
unknown or either evaluation is incomplete, the outcome is
`comparison_unresolved`.

The evaluator never changes frozen evaluation records, retrieves extra source
material, rewrites a reference answer, or produces a corrected gold answer.
Statistics across seeds belong to the later experiment layer.
