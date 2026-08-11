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

`GROUNDED_CORRECT` means correctness passed, completeness passed, there is no
fatal contradiction, and generation is scorable. Source faithfulness remains a
separate dimension so a factually correct but unsupported answer can still be
represented.
