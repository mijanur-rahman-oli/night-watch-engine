"""Strict-type rule AST evaluator, rule ordering, and facts projection."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.features import (
    BUILTIN_FACTS,
    KNOWN_FEATURES,
    compute_builtin_fact,
    compute_feature,
    get_event_field,
)
from app.ledger import SessionLedger

DECISION_SEVERITY = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}


@dataclass
class CompiledRule:
    id: str
    priority: int
    enabled: bool
    when: dict[str, Any] | None
    decision: str
    reason: str
    freeze: bool
    stop: bool


@dataclass
class CompiledRuleset:
    version: str
    default_decision: str
    default_reason: str
    rules: list[CompiledRule]

    def enabled_rules_sorted(self) -> list[CompiledRule]:
        return sorted(
            (r for r in self.rules if r.enabled and r.when is not None),
            key=lambda r: (r.priority, r.id),
        )


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _strict_eq(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def _norm_nfc_lower(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def collect_referenced_facts(node: dict[str, Any], out: list[str]) -> None:
    if "all" in node:
        for child in node["all"]:
            collect_referenced_facts(child, out)
    elif "any" in node:
        for child in node["any"]:
            collect_referenced_facts(child, out)
    elif "not" in node:
        collect_referenced_facts(node["not"], out)
    elif "fact" in node:
        out.append(node["fact"])


def eval_condition(node: dict[str, Any], resolver: Any) -> bool:
    if "all" in node:
        return all(eval_condition(c, resolver) for c in node["all"])
    if "any" in node:
        return any(eval_condition(c, resolver) for c in node["any"])
    if "not" in node:
        return not eval_condition(node["not"], resolver)

    fact_name = node["fact"]
    op = node["op"]
    expected = node.get("value")
    actual = resolver(fact_name)

    if op == "is_missing":
        return actual is None

    # Every other operator returns False when fact is missing/null
    if actual is None:
        return False

    if op == "eq":
        return _strict_eq(actual, expected)

    if op == "neq":
        if type(actual) is not type(expected):
            return False
        return actual != expected

    if op in ("gt", "gte", "lt", "lte"):
        if not _is_strict_int(actual) or not _is_strict_int(expected):
            return False
        if op == "gt":
            return actual > expected
        if op == "gte":
            return actual >= expected
        if op == "lt":
            return actual < expected
        return actual <= expected

    if op == "in":
        if not isinstance(expected, list):
            return False
        return any(_strict_eq(actual, elem) for elem in expected)

    if op == "not_in":
        if not isinstance(expected, list):
            return False
        return not any(_strict_eq(actual, elem) for elem in expected)

    if op == "contains_any":
        if not isinstance(actual, str) or not isinstance(expected, list):
            return False
        norm_actual = _norm_nfc_lower(actual)
        for elem in expected:
            if isinstance(elem, str) and _norm_nfc_lower(elem) in norm_actual:
                return True
        return False

    return False


def evaluate_ruleset(
    ruleset: CompiledRuleset,
    event: dict[str, Any],
    ts_dhaka: datetime,
    ledger: SessionLedger,
    history: list[tuple[dict[str, Any], datetime]],
) -> tuple[str, list[str], list[str], bool, dict[str, Any]]:
    """Evaluate live ruleset.

    Returns (decision, reason_codes, matched_rules, should_freeze, facts_dict).
    """
    enabled_rules = ruleset.enabled_rules_sorted()

    # Collect all unique built-in & known f.* facts referenced by ANY enabled rule
    ref_order: list[str] = []
    seen_refs: set[str] = set()
    for rule in enabled_rules:
        if rule.when is None:
            continue
        names: list[str] = []
        collect_referenced_facts(rule.when, names)
        for name in names:
            if name not in seen_refs:
                seen_refs.add(name)
                ref_order.append(name)

    # Memoize fact computations for this event
    computed_cache: dict[str, Any] = {}

    def resolve(fact_name: str) -> Any:
        if fact_name in computed_cache:
            return computed_cache[fact_name]
        if fact_name.startswith("event."):
            val = get_event_field(event, fact_name)
        elif fact_name in BUILTIN_FACTS:
            val = compute_builtin_fact(fact_name, event, ts_dhaka, ledger, history)
        elif fact_name in KNOWN_FEATURES:
            val = compute_feature(fact_name, event, ts_dhaka, history)
        else:
            val = None
        computed_cache[fact_name] = val
        return val

    # Populate facts response dict: ONLY built-in facts and known f.* features read by enabled rules
    facts_out: dict[str, Any] = {}
    for name in ref_order:
        if name in BUILTIN_FACTS or name in KNOWN_FEATURES:
            facts_out[name] = resolve(name)

    matched_rules: list[str] = []
    matched_objs: list[CompiledRule] = []
    for rule in enabled_rules:
        if rule.when is not None and eval_condition(rule.when, resolve):
            matched_rules.append(rule.id)
            matched_objs.append(rule)
            if rule.stop:
                break

    if not matched_objs:
        return (
            ruleset.default_decision,
            [ruleset.default_reason],
            [],
            False,
            facts_out,
        )

    # Combine multiple matched rules: highest severity wins (DECLINE > HOLD > APPROVE)
    final_decision = max(
        (r.decision for r in matched_objs),
        key=lambda d: DECISION_SEVERITY[d],
    )

    # Reason codes in evaluation order, deduped, omitting NONE if any fraud reason exists
    reasons: list[str] = []
    for r in matched_objs:
        if r.decision == final_decision and r.reason != "NONE" and r.reason not in reasons:
            reasons.append(r.reason)
    if not reasons:
        reasons = ["NONE"]

    should_freeze = (
        final_decision == "DECLINE"
        and any(r.decision == "DECLINE" and r.freeze for r in matched_objs)
    )

    return final_decision, reasons, matched_rules, should_freeze, facts_out
