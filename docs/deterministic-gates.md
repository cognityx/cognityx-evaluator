# Deterministic gates

Deterministic gates use only typed information already frozen in an evaluation
record. Supported checks include:

- exact identifiers and canonical phrases;
- numeric values bound to a declared role and unit;
- every member of a required set;
- required qualifiers;
- explicitly forbidden or unsupported members and claims;
- explicitly declared contradiction phrases.

The rules are generic. They do not contain application-specific names or role
dictionaries, and they do not invent a requirement that is absent from the
record. A missing or insufficient specification leaves the affected dimension
`unresolved` so it can be reviewed semantically.

A typed value appearing in an answer proves only that the required fact is
present. For example, `ZX-42` also appears in “ZX-42 does not apply,” so its
presence cannot prove that the answer is correct, free of contradiction, or
faithful to the source. Those meaning-based dimensions stay `unresolved` and
go to the candidate-blind judge when one is configured. This policy avoids a
growing dictionary of English negation words.

The current free-text contract has one proof-complete positive rule: an answer
that is the normalized equivalent of the frozen reference answer can pass all
four dimensions deterministically. Declared hard violations can still fail a
dimension immediately, including identifier mismatch, wrong numeric
role/value/unit, missing required members or qualifiers, unsupported claims,
and explicit contradictions. Merely reusing words found in the frozen record
does not prove source faithfulness.

`GROUNDED_CORRECT` means correctness passed, completeness passed, there is no
fatal contradiction, and generation is scorable. Source faithfulness remains a
separate dimension so a factually correct but unsupported answer can still be
represented.
