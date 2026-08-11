# Input and output contracts

The primary input is a completed `cognityx.inference.pair/v1` manifest addressed
by a `storage://` URI. The loader verifies its checksum and follows its two run
references through Storage. It also verifies the DataForge evaluation manifest
and records referenced by the pair.

Each `cognityx.evaluator.score/v1` row in `scores.jsonl` represents one
evaluation record. It contains separate base and adapter scores, raw candidates
for audit, prediction references, generation status, correctness, required-fact
completeness, fatal contradiction, source faithfulness, deterministic evidence,
optional semantic evidence, reason codes, grounded-correct status, and a
derived pair outcome.

Pair outcome is `base_win`, `adapter_win`, `tie`, or
`comparison_unresolved`. A comparison is final only when both saved generations
are complete, both evaluations are scored, and both `grounded_correct` values
are Boolean. Two true endpoints or two false endpoints are ties. Any missing
endpoint, incomplete generation, review requirement, or evaluation error makes
the comparison unresolved instead of silently turning missing evidence into a
tie.

Generation status is one of `complete`, `truncated`, `empty`, `malformed`, or
`infrastructure_failure`. Inference `finish_reason=length` always becomes
`truncated`, even if the partial text sounds plausible.

Completed runs use `cognityx.evaluator.run/v1` under:

```text
artifacts/evaluator/runs/<evaluator_run_id>/
  scores.jsonl
  summary.json
  judge-attempts.jsonl  # only when a judge was called
  manifest.json         # written last
```

The summary is grouped by `research_role`. Exact recall and paraphrase
evaluation therefore remain separate diagnostic suites. `base_wins`,
`adapter_wins`, and `ties` include only the records counted by
`comparable_pair_count`. That count is the denominator for any competitive
outcome rate. `comparison_unresolved` is reported separately. Candidate totals
and every generation status remain visible even when a pair cannot be compared.
