# Python API

The main entry point is `evaluate_pair`.

```python
from cognityx_evaluator import evaluate_pair

result = evaluate_pair(
    "storage://local-main/artifacts/inference/research/pairs/PAIR/manifest.json",
    storage_runtime=runtime,
)
```

Without a semantic judge, complete deterministic decisions are scored and any
unresolved dimensions become `needs_review`.

::: cognityx_evaluator

::: cognityx_evaluator.configuration
