"""Generic deterministic gates over typed frozen evaluation requirements."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from cognityx_evaluator.contracts import DimensionStatus

_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
}
_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "must",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "to",
        "with",
    }
)


@dataclass(frozen=True, slots=True)
class DeterministicDecision:
    """Resolved and unresolved dimensions from typed checks only."""

    answer_correctness: DimensionStatus
    required_fact_completeness: DimensionStatus
    fatal_contradiction: bool | None
    source_faithfulness: DimensionStatus
    checks: tuple[dict[str, Any], ...]
    supported_claims: tuple[str, ...]
    unsupported_claims: tuple[str, ...]
    missing_required_facts: tuple[str, ...]
    reason_codes: tuple[str, ...]

    @property
    def unresolved_dimensions(self) -> tuple[str, ...]:
        """Return only dimensions that need semantic adjudication."""
        unresolved: list[str] = []
        if self.answer_correctness is DimensionStatus.UNRESOLVED:
            unresolved.append("answer_correctness")
        if self.required_fact_completeness is DimensionStatus.UNRESOLVED:
            unresolved.append("required_fact_completeness")
        if self.fatal_contradiction is None:
            unresolved.append("fatal_contradiction")
        if self.source_faithfulness is DimensionStatus.UNRESOLVED:
            unresolved.append("source_faithfulness")
        return tuple(unresolved)

    def to_dict(self) -> dict[str, Any]:
        """Return auditable deterministic evidence."""
        return {
            "answer_correctness": self.answer_correctness,
            "required_fact_completeness": self.required_fact_completeness,
            "fatal_contradiction": self.fatal_contradiction,
            "source_faithfulness": self.source_faithfulness,
            "checks": [dict(item) for item in self.checks],
            "supported_claims": list(self.supported_claims),
            "unsupported_claims": list(self.unsupported_claims),
            "missing_required_facts": list(self.missing_required_facts),
            "reason_codes": list(self.reason_codes),
            "unresolved_dimensions": list(self.unresolved_dimensions),
        }


def evaluate_deterministically(
    record: Mapping[str, Any],
    candidate: str,
) -> DeterministicDecision:
    """Evaluate only requirements that are explicitly present in the record."""
    requirements = _mapping(record.get("answer_requirements"))
    answerability = _mapping(record.get("source_answerability"))
    specifications = _requirement_specifications(requirements, answerability)
    normalized_candidate = _normalize(candidate)
    checks: list[dict[str, Any]] = []
    supported: list[str] = []
    missing: list[str] = []
    correctness_failures: list[str] = []

    for specification in specifications:
        result = _check_requirement(candidate, normalized_candidate, specification)
        checks.append(result)
        requirement_id = str(result["requirement_id"])
        if result["status"] == "passed":
            supported.extend(str(item) for item in result.get("matched_values", []))
        elif result["status"] == "failed":
            missing.append(requirement_id)
            if result.get("correctness_failure"):
                correctness_failures.append(str(result["reason_code"]))

    unsupported_patterns = _declared_patterns(
        requirements,
        answerability,
        keys=(
            "unsupported_members",
            "forbidden_members",
            "unsupported_claims",
            "forbidden_claims",
        ),
    )
    contradiction_patterns = _declared_patterns(
        requirements,
        answerability,
        keys=("contradictions", "contradicted_claims", "forbidden_contradictions"),
    )
    unsupported = [
        value for value in unsupported_patterns if _contains_phrase(candidate, value)
    ]
    contradictions = [
        value for value in contradiction_patterns if _contains_phrase(candidate, value)
    ]
    reason_codes = [
        str(item["reason_code"]) for item in checks if item["status"] == "failed"
    ]
    if unsupported:
        reason_codes.append("unsupported_claim")
    if contradictions:
        reason_codes.append("fatal_contradiction")
        correctness_failures.append("fatal_contradiction")

    evaluated = [item for item in checks if item["status"] != "unresolved"]
    if missing:
        completeness = DimensionStatus.FAILED
    elif specifications and len(evaluated) == len(specifications):
        completeness = DimensionStatus.PASSED
    else:
        completeness = DimensionStatus.UNRESOLVED

    if correctness_failures:
        correctness = DimensionStatus.FAILED
    elif evaluated:
        correctness = DimensionStatus.PASSED
    else:
        correctness = DimensionStatus.UNRESOLVED

    adequate_typed_facts = bool(specifications) and len(evaluated) == len(
        specifications
    )
    if contradictions:
        fatal_contradiction: bool | None = True
    elif adequate_typed_facts or _same_text(candidate, _reference(record)):
        fatal_contradiction = False
    else:
        fatal_contradiction = None

    if unsupported or contradictions:
        source_faithfulness = DimensionStatus.FAILED
    elif _same_text(candidate, _reference(record)):
        source_faithfulness = DimensionStatus.PASSED
    elif adequate_typed_facts and _candidate_uses_frozen_vocabulary(record, candidate):
        source_faithfulness = DimensionStatus.PASSED
    else:
        source_faithfulness = DimensionStatus.UNRESOLVED

    return DeterministicDecision(
        answer_correctness=correctness,
        required_fact_completeness=completeness,
        fatal_contradiction=fatal_contradiction,
        source_faithfulness=source_faithfulness,
        checks=tuple(checks),
        supported_claims=tuple(dict.fromkeys(supported)),
        unsupported_claims=tuple(dict.fromkeys((*unsupported, *contradictions))),
        missing_required_facts=tuple(dict.fromkeys(missing)),
        reason_codes=tuple(dict.fromkeys(reason_codes)),
    )


def _check_requirement(
    candidate: str,
    normalized_candidate: str,
    specification: Mapping[str, Any],
) -> dict[str, Any]:
    requirement_id = str(
        specification.get("requirement_id")
        or specification.get("semantic_role")
        or "unnamed_requirement"
    )
    value_type = str(specification.get("value_type") or "unspecified")
    expected = specification.get("expected_value")
    expected_members = specification.get("expected_members")
    match_policy = specification.get("match_policy")
    answer: dict[str, Any] = {
        "requirement_id": requirement_id,
        "kind": value_type,
        "status": "unresolved",
        "matched_values": [],
    }

    if value_type == "number" and expected is not None:
        if _numeric_role_present(candidate, expected, specification):
            answer.update(status="passed", matched_values=[str(expected)])
        else:
            answer.update(
                status="failed",
                reason_code="numeric_role_binding_failed",
                correctness_failure=_another_number_for_role(candidate, specification),
            )
    elif value_type == "set" or isinstance(expected_members, list):
        members = [str(item) for item in expected_members or []]
        if not members:
            return answer
        absent = [
            item for item in members if _normalize(item) not in normalized_candidate
        ]
        if absent:
            answer.update(
                status="failed",
                reason_code="missing_required_members",
                missing_values=absent,
                correctness_failure=False,
            )
        else:
            answer.update(status="passed", matched_values=members)
    elif expected is not None and (
        value_type in {"identifier", "exact_phrase", "canonical"}
        or match_policy in {"exact", "exact_phrase", "canonical"}
    ):
        if value_type == "identifier" or match_policy == "exact":
            matched = _contains_exact_identifier(candidate, str(expected))
        else:
            matched = _contains_phrase(candidate, str(expected))
        if matched:
            answer.update(status="passed", matched_values=[str(expected)])
        else:
            answer.update(
                status="failed",
                reason_code="exact_identifier_violation"
                if value_type == "identifier"
                else "incomplete_exact_phrase",
                correctness_failure=value_type == "identifier",
            )
    elif expected is not None:
        if _contains_phrase(candidate, str(expected)):
            answer.update(status="passed", matched_values=[str(expected)])
        else:
            answer.update(
                status="failed",
                reason_code="missing_required_fact",
                correctness_failure=False,
            )

    qualifiers = _as_strings(specification.get("required_qualifiers"))
    missing_qualifiers = [
        qualifier
        for qualifier in qualifiers
        if not _contains_phrase(candidate, qualifier)
    ]
    if missing_qualifiers:
        answer.update(
            status="failed",
            reason_code="missing_mandatory_qualifier",
            missing_qualifiers=missing_qualifiers,
            correctness_failure=False,
        )
    return answer


def _requirement_specifications(
    requirements: Mapping[str, Any],
    answerability: Mapping[str, Any],
) -> list[dict[str, Any]]:
    declared = requirements.get("requirements")
    if not isinstance(declared, list):
        declared = [
            {
                "requirement_id": str(slot),
                "semantic_role": str(slot),
                "value_type": "unspecified",
            }
            for slot in requirements.get("required_slots", [])
        ]
    bindings = {
        str(item.get("requirement_id")): item
        for item in answerability.get("requirement_bindings", [])
        if isinstance(item, Mapping) and item.get("requirement_id")
    }
    values = answerability.get("slot_values")
    slot_values = values if isinstance(values, Mapping) else {}
    result: list[dict[str, Any]] = []
    for item in declared:
        if not isinstance(item, Mapping):
            continue
        specification = dict(item)
        requirement_id = str(specification.get("requirement_id") or "")
        specification.update(bindings.get(requirement_id, {}))
        if requirement_id in slot_values and "expected_value" not in specification:
            value = slot_values[requirement_id]
            if isinstance(value, list):
                specification.update(value_type="set", expected_members=value)
            elif isinstance(value, Mapping):
                specification.update(value)
                if "value" in value and "expected_value" not in specification:
                    specification["expected_value"] = value["value"]
            else:
                specification["expected_value"] = value
        result.append(specification)
    return result


def _numeric_role_present(
    candidate: str,
    expected: Any,
    specification: Mapping[str, Any],
) -> bool:
    tokens = _normalize(candidate).split()
    number = _normalize(expected)
    positions = [index for index, token in enumerate(tokens) if token == number]
    role_terms = _role_terms(specification)
    unit_terms = _normalize(specification.get("unit") or "").split()
    for position in positions:
        window = tokens[max(0, position - 4) : position + 5]
        role_matches = not role_terms or any(term in window for term in role_terms)
        unit_matches = not unit_terms or all(
            any(token.rstrip("s") == unit.rstrip("s") for token in window)
            for unit in unit_terms
        )
        if role_matches and unit_matches:
            return True
    return False


def _another_number_for_role(
    candidate: str,
    specification: Mapping[str, Any],
) -> bool:
    tokens = _normalize(candidate).split()
    role_terms = _role_terms(specification)
    unit_terms = _normalize(specification.get("unit") or "").split()
    for index, token in enumerate(tokens):
        if not re.fullmatch(r"\d+(?:\.\d+)?", token):
            continue
        window = tokens[max(0, index - 4) : index + 5]
        if (not role_terms or any(term in window for term in role_terms)) and (
            not unit_terms
            or all(
                any(value.rstrip("s") == unit.rstrip("s") for value in window)
                for unit in unit_terms
            )
        ):
            return True
    return False


def _role_terms(specification: Mapping[str, Any]) -> list[str]:
    terms = specification.get("semantic_role_terms") or specification.get("role_terms")
    if terms:
        return [
            token for item in _as_strings(terms) for token in _normalize(item).split()
        ]
    role = str(
        specification.get("semantic_role") or specification.get("requirement_id") or ""
    )
    generic = {"amount", "expected", "number", "required", "value"}
    return [token for token in _normalize(role).split() if token not in generic]


def _declared_patterns(
    *sources: Mapping[str, Any],
    keys: Iterable[str],
) -> list[str]:
    patterns: list[str] = []
    for source in sources:
        for key in keys:
            patterns.extend(_as_strings(source.get(key)))
        for collection_name in ("requirements", "requirement_bindings"):
            for item in source.get(collection_name, []):
                if not isinstance(item, Mapping):
                    continue
                for key in keys:
                    patterns.extend(_as_strings(item.get(key)))
    return list(dict.fromkeys(value for value in patterns if value))


def _as_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        for key in ("canonical_text", "value", "phrase", "member", "claim"):
            if value.get(key) is not None:
                return [str(value[key])]
        return []
    if isinstance(value, Iterable):
        return [item for nested in value for item in _as_strings(nested)]
    return [str(value)]


def _normalize(value: Any) -> str:
    text = str(value).lower()
    for word, digit in _NUMBER_WORDS.items():
        text = re.sub(rf"\b{word}\b", digit, text)
    return re.sub(r"[^a-z0-9._-]+", " ", text).strip()


def _contains_phrase(candidate: str, expected: str) -> bool:
    return _normalize(expected) in _normalize(candidate)


def _contains_exact_identifier(candidate: str, expected: str) -> bool:
    return (
        re.search(
            rf"(?<![A-Za-z0-9_-]){re.escape(expected)}(?![A-Za-z0-9_-])",
            candidate,
            flags=re.IGNORECASE,
        )
        is not None
    )


def _reference(record: Mapping[str, Any]) -> str:
    return str(record.get("gold_reference") or record.get("reference_answer") or "")


def _same_text(first: str, second: str) -> bool:
    return bool(second.strip()) and _normalize(first) == _normalize(second)


def _candidate_uses_frozen_vocabulary(
    record: Mapping[str, Any],
    candidate: str,
) -> bool:
    frozen = " ".join(
        (
            str(record.get("question") or record.get("input") or ""),
            _reference(record),
            json.dumps(record.get("source_evidence"), sort_keys=True, default=str),
            json.dumps(record.get("record_provenance"), sort_keys=True, default=str),
            json.dumps(record.get("source_answerability"), sort_keys=True, default=str),
        )
    )
    supported = set(_normalize(frozen).split()) | _STOP_WORDS
    candidate_tokens = set(_normalize(candidate).split()) - _STOP_WORDS
    return bool(candidate_tokens) and candidate_tokens.issubset(supported)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}
