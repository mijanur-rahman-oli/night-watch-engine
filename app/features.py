"""All 8 built-in facts and all 49 f.* windowed features from Night Watch Rule Language §2."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable

from app.ledger import SessionLedger
from app.validation import MONEY_OUT_TYPES

OUTGOING_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})

BUILTIN_FACTS = frozenset({
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
})


def get_nested(event: dict[str, Any], dotted_path: str) -> Any:
    """Resolve dotted path on event dict; returns None if absent or null."""
    cur: Any = event
    for part in dotted_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None
    return cur


def get_event_field(event: dict[str, Any], keyword: str) -> Any:
    """Resolve event.<path> keyword."""
    if not keyword.startswith("event."):
        return None
    return get_nested(event, keyword[6:])


def _type_key(val: Any) -> tuple[type, Any]:
    """Distinct sets distinguish values of different JSON types (e.g. True vs 1)."""
    return (type(val), val)


def compute_builtin_fact(
    name: str,
    event: dict[str, Any],
    ts_dhaka: datetime,
    ledger: SessionLedger,
    history: list[tuple[dict[str, Any], datetime]],
) -> Any:
    ev_type = event["type"]

    if name == "account.balance":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        return ledger.get_balance(event["account_id"])

    if name == "txn.hour":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        return ts_dhaka.hour

    if name == "txn.geo_is_home":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        geo = event.get("geo")
        home_geo = get_nested(event, "customer.home_geo")
        if geo is None or home_geo is None:
            return None
        return geo == home_geo

    if name == "txn.amount_pct_of_monthly_avg":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        amount = event["amount"]
        avg_out = event["customer"]["avg_monthly_out"]
        return (amount * 100) // max(1, avg_out)

    if name == "counterparty.is_new":
        if ev_type != "TRANSFER":
            return None
        return event["counterparty"]["first_seen"] is None

    if name == "counterparty.first_seen_days":
        if ev_type != "TRANSFER":
            return None
        fs = event["counterparty"]["first_seen"]
        if fs is None:
            return None
        return (ts_dhaka.date() - date.fromisoformat(fs)).days

    if name == "counterparty.confirmed_fraud":
        if ev_type != "TRANSFER":
            return None
        return event["counterparty"]["account_id"] in ledger.confirmed_fraud_payees

    if name == "counterparty.mins_since_beneficiary_add":
        if ev_type != "TRANSFER":
            return None
        cust_id = get_nested(event, "customer.id")
        cp_acc = get_nested(event, "counterparty.account_id")
        if cust_id is None or cp_acc is None:
            return None
        t_curr = ts_dhaka.timestamp()
        for past_ev, past_ts in reversed(history):
            if past_ev["type"] != "BENEFICIARY_ADD":
                continue
            if get_nested(past_ev, "customer.id") != cust_id:
                continue
            if get_nested(past_ev, "beneficiary.account_id") == cp_acc:
                return int((t_curr - past_ts.timestamp()) // 60)
        return None

    return None


@dataclass(frozen=True)
class FeatureSpec:
    kind: str  # "count", "sum", "max", "distinct", "latest", "mins_since"
    types: frozenset[str]
    key_path: str
    window_min: int | None = None
    include_current: bool = False
    target_path: str | None = None
    predicate: Callable[[dict[str, Any]], bool] | None = None


def _is_failed_login(ev: dict[str, Any]) -> bool:
    return ev.get("success") is False


def _is_success_login(ev: dict[str, Any]) -> bool:
    return ev.get("success") is True


def _is_big_amount(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return isinstance(amt, int) and not isinstance(amt, bool) and amt >= 10000


def _is_small_card(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return isinstance(amt, int) and not isinstance(amt, bool) and amt <= 100


def _is_new_payee_transfer(ev: dict[str, Any]) -> bool:
    cp = ev.get("counterparty")
    if not isinstance(cp, dict):
        return True
    return cp.get("first_seen") is None


FEATURE_SPECS: dict[str, FeatureSpec] = {
    "f.agents_90m": FeatureSpec("distinct", frozenset({"MFS_CASHOUT"}), "account_id", 90, True, "agent_id"),
    "f.bills_20m": FeatureSpec("count", frozenset({"BILL_PAY"}), "account_id", 20, False),
    "f.card_30m": FeatureSpec("count", frozenset({"CARD_TXN"}), "card_id", 30, False),
    "f.card_cnt_5m": FeatureSpec("count", frozenset({"CARD_TXN"}), "card_id", 5, False),
    "f.card_count_10m": FeatureSpec("count", frozenset({"CARD_TXN"}), "card_id", 10, False),
    "f.card_max_120m": FeatureSpec("max", frozenset({"CARD_TXN"}), "card_id", 120, True, "amount"),
    "f.card_max_30m": FeatureSpec("max", frozenset({"CARD_TXN"}), "card_id", 30, False, "amount"),
    "f.card_txn_15m": FeatureSpec("count", frozenset({"CARD_TXN"}), "card_id", 15, False),
    "f.cash_count_60m": FeatureSpec("count", frozenset({"MFS_CASHOUT"}), "customer.id", 60, False),
    "f.cash_max_45m": FeatureSpec("max", frozenset({"MFS_CASHOUT"}), "account_id", 45, False, "amount"),
    "f.cashouts_10m": FeatureSpec("count", frozenset({"MFS_CASHOUT"}), "account_id", 10, False),
    "f.cp_senders_30m": FeatureSpec("distinct", frozenset({"TRANSFER"}), "counterparty.account_id", 30, True, "account_id"),
    "f.cust_amt_60m": FeatureSpec("sum", frozenset({"TRANSFER", "LOGIN"}), "customer.id", 60, False, "amount"),
    "f.dev_big_60m": FeatureSpec("count", frozenset({"TRANSFER", "MFS_CASHOUT"}), "device_id", 60, False, predicate=_is_big_amount),
    "f.dev_fail_30m": FeatureSpec("count", frozenset({"LOGIN"}), "device_id", 30, False, predicate=_is_failed_login),
    "f.dev_people_60m": FeatureSpec("distinct", frozenset({"LOGIN", "TRANSFER"}), "device_id", 60, False, "customer.id"),
    "f.devices_60m": FeatureSpec("distinct", frozenset({"LOGIN"}), "customer.id", 60, False, "device_id"),
    "f.failed_25m": FeatureSpec("count", frozenset({"LOGIN"}), "customer.id", 25, False, predicate=_is_failed_login),
    "f.failed_logins_20m": FeatureSpec("count", frozenset({"LOGIN"}), "customer.id", 20, False, predicate=_is_failed_login),
    "f.failed_logins_30m": FeatureSpec("count", frozenset({"LOGIN"}), "customer.id", 30, False, predicate=_is_failed_login),
    "f.failed_logins_45m": FeatureSpec("count", frozenset({"LOGIN"}), "customer.id", 45, False, predicate=_is_failed_login),
    "f.failed_logins_60m": FeatureSpec("count", frozenset({"LOGIN"}), "customer.id", 60, False, predicate=_is_failed_login),
    "f.last_memo": FeatureSpec("latest", frozenset({"TRANSFER"}), "account_id", target_path="memo"),
    "f.last_out_memo": FeatureSpec("latest", frozenset({"TRANSFER", "MFS_CASHOUT"}), "account_id", target_path="memo"),
    "f.last_reset_method": FeatureSpec("latest", frozenset({"PASSWORD_RESET"}), "customer.id", target_path="method"),
    "f.mins_since_device_change": FeatureSpec("mins_since", frozenset({"DEVICE_CHANGE"}), "customer.id"),
    "f.mins_since_fail": FeatureSpec("mins_since", frozenset({"LOGIN"}), "customer.id", predicate=_is_failed_login),
    "f.mins_since_login": FeatureSpec("mins_since", frozenset({"LOGIN"}), "customer.id", predicate=_is_success_login),
    "f.mins_since_out": FeatureSpec("mins_since", OUTGOING_TYPES, "account_id"),
    "f.mins_since_reset": FeatureSpec("mins_since", frozenset({"PASSWORD_RESET"}), "customer.id"),
    "f.mins_since_sim_swap": FeatureSpec("mins_since", frozenset({"SIM_SWAP"}), "customer.id"),
    "f.new_device": FeatureSpec("latest", frozenset({"DEVICE_CHANGE"}), "customer.id", target_path="new_device_id"),
    "f.out_cnt_60m": FeatureSpec("count", OUTGOING_TYPES, "account_id", 60, False),
    "f.out_count_10m": FeatureSpec("count", OUTGOING_TYPES, "account_id", 10, False),
    "f.out_count_15m": FeatureSpec("count", OUTGOING_TYPES, "account_id", 15, False),
    "f.out_count_20m": FeatureSpec("count", OUTGOING_TYPES, "account_id", 20, False),
    "f.out_count_25m": FeatureSpec("count", OUTGOING_TYPES, "account_id", 25, False),
    "f.out_count_30m": FeatureSpec("count", OUTGOING_TYPES, "account_id", 30, False),
    "f.out_new_sum_90m": FeatureSpec("sum", frozenset({"TRANSFER"}), "account_id", 90, False, "amount", predicate=_is_new_payee_transfer),
    "f.out_sum_30m_inc": FeatureSpec("sum", OUTGOING_TYPES, "account_id", 30, True, "amount"),
    "f.out_sum_15m": FeatureSpec("sum", OUTGOING_TYPES, "account_id", 15, False, "amount"),
    "f.out_sum_30m": FeatureSpec("sum", OUTGOING_TYPES, "account_id", 30, False, "amount"),
    "f.out_sum_60m": FeatureSpec("sum", OUTGOING_TYPES, "account_id", 60, False, "amount"),
    "f.out_sum_90m": FeatureSpec("sum", OUTGOING_TYPES, "account_id", 90, False, "amount"),
    "f.payers_60m": FeatureSpec("distinct", frozenset({"TRANSFER"}), "counterparty.account_id", 60, False, "account_id"),
    "f.senders_15m": FeatureSpec("distinct", frozenset({"TRANSFER"}), "counterparty.account_id", 15, True, "account_id"),
    "f.senders_to_cp_60m": FeatureSpec("distinct", frozenset({"TRANSFER"}), "counterparty.account_id", 60, True, "account_id"),
    "f.small_card_10m": FeatureSpec("count", frozenset({"CARD_TXN"}), "card_id", 10, False, predicate=_is_small_card),
    "f.tr_max_60m": FeatureSpec("max", frozenset({"TRANSFER"}), "account_id", 60, False, "amount"),
}

KNOWN_FEATURES = frozenset(FEATURE_SPECS.keys())


def compute_feature(
    name: str,
    event: dict[str, Any],
    ts_dhaka: datetime,
    history: list[tuple[dict[str, Any], datetime]],
) -> Any:
    spec = FEATURE_SPECS.get(name)
    if spec is None:
        return None

    curr_key = get_nested(event, spec.key_path)
    if curr_key is None:
        return None

    t_curr = ts_dhaka.timestamp()

    if spec.kind in ("latest", "mins_since"):
        for past_ev, past_ts in reversed(history):
            if past_ev["type"] not in spec.types:
                continue
            past_key = get_nested(past_ev, spec.key_path)
            if past_key is None or type(past_key) is not type(curr_key) or past_key != curr_key:
                continue
            if spec.predicate is not None and not spec.predicate(past_ev):
                continue
            if spec.kind == "mins_since":
                return int((t_curr - past_ts.timestamp()) // 60)
            return get_nested(past_ev, spec.target_path) if spec.target_path else None
        return None

    assert spec.window_min is not None
    t_start = t_curr - spec.window_min * 60.0

    candidates: list[dict[str, Any]] = []
    for past_ev, past_ts in history:
        t_p = past_ts.timestamp()
        if t_p < t_start or t_p > t_curr:
            continue
        if past_ev["type"] not in spec.types:
            continue
        past_key = get_nested(past_ev, spec.key_path)
        if past_key is None or type(past_key) is not type(curr_key) or past_key != curr_key:
            continue
        if spec.predicate is not None and not spec.predicate(past_ev):
            continue
        candidates.append(past_ev)

    if spec.include_current:
        if event["type"] in spec.types:
            if spec.predicate is None or spec.predicate(event):
                candidates.append(event)

    if spec.kind == "count":
        return len(candidates)

    if spec.kind == "sum":
        total = 0
        for ev in candidates:
            val = get_nested(ev, spec.target_path) if spec.target_path else None
            if isinstance(val, int) and not isinstance(val, bool):
                total += val
        return total

    if spec.kind == "max":
        max_val: int | None = None
        for ev in candidates:
            val = get_nested(ev, spec.target_path) if spec.target_path else None
            if isinstance(val, int) and not isinstance(val, bool):
                if max_val is None or val > max_val:
                    max_val = val
        return max_val

    if spec.kind == "distinct":
        seen: set[tuple[type, Any]] = set()
        for ev in candidates:
            val = get_nested(ev, spec.target_path) if spec.target_path else None
            if val is not None:
                seen.add(_type_key(val))
        return len(seen)

    return None
