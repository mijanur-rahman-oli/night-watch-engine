"""Strict request validation for Byte City Night Watch API.

All 400 validation errors are raised BEFORE touching any session state or sequencer slot.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

DHAKA_TZ = timezone(timedelta(hours=6))

MONEY_IN_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
MONEY_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES
NON_MONEY_TYPES = frozenset({
    "SESSION_START",
    "SESSION_END",
    "RULES_UPDATE",
    "LOGIN",
    "SIM_SWAP",
    "DEVICE_CHANGE",
    "PASSWORD_RESET",
    "BENEFICIARY_ADD",
    "ANALYST_VERDICT",
})
VALID_EVENT_TYPES = MONEY_TYPES | NON_MONEY_TYPES

VALID_SEGMENTS = frozenset({
    "STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL",
})
VALID_AGE_BANDS = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})
VALID_RAILS = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})
VALID_ENTRY_MODES = frozenset({"ONLINE", "POS"})
VALID_VERDICTS = frozenset({"FRAUD", "LEGIT"})

TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationError(Exception):
    def __init__(self, status_code: int, code: str) -> None:
        super().__init__(code)
        self.status_code = status_code
        self.code = code


def is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def is_strict_bool(val: Any) -> bool:
    return isinstance(val, bool)


def is_non_empty_str(val: Any) -> bool:
    return isinstance(val, str) and len(val) > 0


def parse_dhaka_ts(ts_str: Any) -> datetime:
    if not isinstance(ts_str, str) or not TS_RE.match(ts_str):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        dt = datetime.fromisoformat(ts_str)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc
    return dt.astimezone(DHAKA_TZ)


def _require(obj: dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise ValidationError(400, "MISSING_FIELD")
    return obj[key]


def _require_str(obj: dict[str, Any], key: str, allow_empty: bool = False) -> str:
    val = _require(obj, key)
    if not isinstance(val, str) or (not allow_empty and len(val) == 0):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_int(obj: dict[str, Any], key: str, min_val: int | None = None) -> int:
    val = _require(obj, key)
    if not is_strict_int(val):
        raise ValidationError(400, "INVALID_FIELD")
    if min_val is not None and val < min_val:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_enum(obj: dict[str, Any], key: str, allowed: frozenset[str]) -> str:
    val = _require(obj, key)
    if not isinstance(val, str) or val not in allowed:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _validate_customer(obj: dict[str, Any]) -> None:
    cust = _require(obj, "customer")
    if not isinstance(cust, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_str(cust, "id")
    _require_enum(cust, "segment", VALID_SEGMENTS)
    _require_enum(cust, "age_band", VALID_AGE_BANDS)
    _require_int(cust, "account_age_days", min_val=0)
    _require_int(cust, "last_active_days", min_val=0)
    _require_int(cust, "avg_monthly_out", min_val=0)
    _require_str(cust, "home_geo")


def _validate_optional_memo(obj: dict[str, Any]) -> None:
    if "memo" in obj and obj["memo"] is not None:
        if not isinstance(obj["memo"], str):
            raise ValidationError(400, "INVALID_FIELD")


def _validate_counterparty(obj: dict[str, Any]) -> None:
    cp = _require(obj, "counterparty")
    if not isinstance(cp, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_str(cp, "account_id")
    _require_str(cp, "bank")
    _require_str(cp, "name")
    if "first_seen" not in cp:
        raise ValidationError(400, "MISSING_FIELD")
    fs = cp["first_seen"]
    if fs is not None:
        if not isinstance(fs, str) or not DATE_RE.match(fs):
            raise ValidationError(400, "INVALID_FIELD")
        try:
            date.fromisoformat(fs)
        except ValueError as exc:
            raise ValidationError(400, "INVALID_FIELD") from exc


def _validate_beneficiary(obj: dict[str, Any]) -> None:
    ben = _require(obj, "beneficiary")
    if not isinstance(ben, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_str(ben, "account_id")
    _require_str(ben, "bank")
    _require_str(ben, "name")


def _validate_merchant(obj: dict[str, Any]) -> None:
    mer = _require(obj, "merchant")
    if not isinstance(mer, dict):
        raise ValidationError(400, "INVALID_FIELD")
    _require_str(mer, "id")
    _require_str(mer, "category")
    _require_str(mer, "country")


def _validate_config(obj: dict[str, Any]) -> None:
    cfg = _require(obj, "config")
    if not isinstance(cfg, dict):
        raise ValidationError(400, "INVALID_FIELD")
    parse_dhaka_ts(_require(cfg, "night_start"))
    parse_dhaka_ts(_require(cfg, "night_end"))
    _require_int(cfg, "hold_capacity_per_hour", min_val=0)
    _require_int(cfg, "gap_timeout_ms", min_val=1)
    accounts = _require(cfg, "accounts")
    if not isinstance(accounts, list):
        raise ValidationError(400, "INVALID_FIELD")
    for acc in accounts:
        if not isinstance(acc, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_str(acc, "account_id")
        _require_str(acc, "customer_id")
        _require_int(acc, "balance", min_val=0)
    rules = _require(cfg, "rules")
    if not isinstance(rules, dict):
        raise ValidationError(400, "INVALID_FIELD")


def validate_raw_event(payload: Any) -> tuple[dict[str, Any], datetime]:
    """Validate raw JSON payload and return (event_dict, ts_dhaka)."""
    if not isinstance(payload, dict):
        raise ValidationError(400, "MALFORMED_JSON")

    _require_str(payload, "session_id")
    _require_int(payload, "seq", min_val=1)

    ev_type = _require(payload, "type")
    if not isinstance(ev_type, str):
        raise ValidationError(400, "INVALID_FIELD")
    if ev_type not in VALID_EVENT_TYPES:
        raise ValidationError(400, "UNKNOWN_TYPE")

    ts_dhaka = parse_dhaka_ts(_require(payload, "ts"))
    parse_dhaka_ts(_require(payload, "received_at"))

    if ev_type == "SESSION_START":
        _validate_config(payload)
    elif ev_type == "SESSION_END":
        pass
    elif ev_type == "RULES_UPDATE":
        rules = _require(payload, "rules")
        if not isinstance(rules, dict):
            raise ValidationError(400, "INVALID_FIELD")
    elif ev_type == "ANALYST_VERDICT":
        _require_int(payload, "ref_seq", min_val=1)
        _require_enum(payload, "verdict", VALID_VERDICTS)
    elif ev_type == "SIM_SWAP":
        _validate_customer(payload)
    elif ev_type == "LOGIN":
        _validate_customer(payload)
        _require_str(payload, "device_id")
        _require_str(payload, "geo")
        succ = _require(payload, "success")
        if not is_strict_bool(succ):
            raise ValidationError(400, "INVALID_FIELD")
    elif ev_type == "DEVICE_CHANGE":
        _validate_customer(payload)
        _require_str(payload, "old_device_id")
        _require_str(payload, "new_device_id")
    elif ev_type == "PASSWORD_RESET":
        _validate_customer(payload)
        _require_str(payload, "device_id")
        _require_str(payload, "method")
    elif ev_type == "BENEFICIARY_ADD":
        _validate_customer(payload)
        _validate_beneficiary(payload)
    elif ev_type == "SALARY_CREDIT":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "source")
    elif ev_type == "REMITTANCE_IN":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "source_country")
    elif ev_type == "TRANSFER":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_enum(payload, "rail", VALID_RAILS)
        _require_str(payload, "device_id")
        _require_str(payload, "geo")
        _validate_counterparty(payload)
        _validate_optional_memo(payload)
    elif ev_type == "MFS_CASHOUT":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "agent_id")
        _require_str(payload, "geo")
        _validate_optional_memo(payload)
    elif ev_type == "CARD_TXN":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "card_id")
        _validate_merchant(payload)
        _require_enum(payload, "entry_mode", VALID_ENTRY_MODES)
    elif ev_type == "BILL_PAY":
        _validate_customer(payload)
        _require_str(payload, "account_id")
        _require_int(payload, "amount", min_val=1)
        _require_str(payload, "biller_category")

    return payload, ts_dhaka


def validate_session_accounts(event: dict[str, Any], accounts: dict[str, int]) -> None:
    """Validate account_id (and counterparty.account_id on INTERNAL transfer)."""
    ev_type = event["type"]
    if ev_type in MONEY_TYPES:
        if event["account_id"] not in accounts:
            raise ValidationError(400, "UNKNOWN_ACCOUNT")
    if ev_type == "TRANSFER" and event.get("rail") == "INTERNAL":
        cp_acc = event["counterparty"]["account_id"]
        if cp_acc not in accounts:
            raise ValidationError(400, "UNKNOWN_ACCOUNT")
