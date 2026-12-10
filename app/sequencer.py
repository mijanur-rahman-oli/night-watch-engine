"""Per-session async sequencer with OOO buffering, shared gap timer,
idempotency cache, PAYLOAD_MISMATCH/STALE_SEQ detection, and bounded memory.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.compiler import CompilationError, RuleCompiler
from app.evaluator import CompiledRuleset, evaluate_ruleset
from app.ledger import SessionLedger
from app.validation import (
    MONEY_IN_TYPES,
    MONEY_OUT_TYPES,
    ValidationError,
    validate_session_accounts,
)

ACK_BODY: dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}

MAX_COMPLETED_SESSIONS = 500


def canonical_payload(event: dict[str, Any]) -> str:
    """Canonical JSON representation ignoring received_at for idempotency checks."""
    filtered = {k: v for k, v in event.items() if k != "received_at"}
    return json.dumps(filtered, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@dataclass
class ProcessedRecord:
    canonical: str
    status: int
    body: dict[str, Any]


@dataclass
class InFlightRecord:
    canonical: str
    future: asyncio.Future[tuple[int, dict[str, Any]]]


class SessionState:
    def __init__(
        self,
        session_id: str,
        gap_timeout_ms: int,
        ledger: SessionLedger,
        ruleset: CompiledRuleset,
    ) -> None:
        self.session_id = session_id
        self.gap_timeout_sec = gap_timeout_ms / 1000.0
        self.ledger = ledger
        self.ruleset = ruleset

        self.lock = asyncio.Lock()
        self.cond = asyncio.Condition(self.lock)

        self.next_seq: int = 1
        self.processed: dict[int, ProcessedRecord] = {}
        self.skipped: set[int] = set()
        self.in_flight: dict[int, InFlightRecord] = {}
        self.history: list[tuple[dict[str, Any], datetime]] = []

        self.gap_for_seq: int | None = None
        self.gap_deadline: float | None = None
        self.ended: bool = False


class SessionManager:
    def __init__(self, compiler: RuleCompiler) -> None:
        self.compiler = compiler
        self._sessions: dict[str, SessionState] = {}
        self._completed_order: OrderedDict[str, None] = OrderedDict()
        self._start_locks: dict[str, asyncio.Lock] = {}

    def _get_start_lock(self, session_id: str) -> asyncio.Lock:
        lock = self._start_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._start_locks[session_id] = lock
        return lock

    def _mark_completed(self, session_id: str) -> None:
        self._completed_order[session_id] = None
        self._completed_order.move_to_end(session_id)
        while len(self._completed_order) > MAX_COMPLETED_SESSIONS:
            old_sid, _ = self._completed_order.popitem(last=False)
            old_sess = self._sessions.get(old_sid)
            if old_sess is not None:
                old_sess.history.clear()

    async def handle_event(
        self, event: dict[str, Any], ts_dhaka: datetime
    ) -> tuple[int, dict[str, Any]]:
        session_id = event["session_id"]
        seq = event["seq"]
        ev_type = event["type"]

        if ev_type == "SESSION_START":
            return await self._handle_session_start(event, ts_dhaka)

        session = self._sessions.get(session_id)
        if session is None:
            raise ValidationError(400, "UNKNOWN_SESSION")

        # Validate accounts BEFORE touching sequencer or gap buffer
        validate_session_accounts(event, session.ledger.accounts)

        canon = canonical_payload(event)
        wait_future: asyncio.Future[tuple[int, dict[str, Any]]] | None = None

        async with session.lock:
            # 1. Duplicate of already-processed seq
            rec = session.processed.get(seq)
            if rec is not None:
                if rec.canonical == canon:
                    return rec.status, rec.body
                return 409, {"error": "PAYLOAD_MISMATCH"}

            # 2. Stale seq (skipped or behind next_seq)
            if seq in session.skipped or seq < session.next_seq:
                return 409, {"error": "STALE_SEQ"}

            # 3. Concurrent duplicate of an in-flight seq
            inflight = session.in_flight.get(seq)
            if inflight is not None:
                if inflight.canonical != canon:
                    return 409, {"error": "PAYLOAD_MISMATCH"}
                wait_future = inflight.future

        if wait_future is not None:
            return await wait_future

        # 4. New event >= next_seq: register in-flight and wait for turn
        loop = asyncio.get_running_loop()
        my_future: asyncio.Future[tuple[int, dict[str, Any]]] = loop.create_future()

        async with session.lock:
            # Re-check after reacquiring lock
            rec = session.processed.get(seq)
            if rec is not None:
                if rec.canonical == canon:
                    return rec.status, rec.body
                return 409, {"error": "PAYLOAD_MISMATCH"}
            if seq in session.skipped or seq < session.next_seq:
                return 409, {"error": "STALE_SEQ"}
            inflight = session.in_flight.get(seq)
            if inflight is not None:
                if inflight.canonical != canon:
                    return 409, {"error": "PAYLOAD_MISMATCH"}
                wait_future = inflight.future
            else:
                session.in_flight[seq] = InFlightRecord(canonical=canon, future=my_future)

        if wait_future is not None:
            return await wait_future

        try:
            async with session.cond:
                while seq > session.next_seq:
                    now = time.monotonic()
                    if session.gap_for_seq != session.next_seq or session.gap_deadline is None:
                        session.gap_for_seq = session.next_seq
                        session.gap_deadline = now + session.gap_timeout_sec
                    remaining = session.gap_deadline - now
                    if remaining <= 0:
                        session.skipped.add(session.next_seq)
                        session.next_seq += 1
                        session.gap_for_seq = None
                        session.gap_deadline = None
                        session.cond.notify_all()
                        continue
                    try:
                        await asyncio.wait_for(session.cond.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        pass

                # Now seq == session.next_seq (or somehow skipped)
                if seq < session.next_seq:
                    result = (409, {"error": "STALE_SEQ"})
                else:
                    session.gap_for_seq = None
                    session.gap_deadline = None
                    status, body = await self._process_in_order(session, event, ts_dhaka)
                    session.processed[seq] = ProcessedRecord(
                        canonical=canon, status=status, body=body
                    )
                    session.next_seq += 1
                    session.cond.notify_all()
                    result = (status, body)

                session.in_flight.pop(seq, None)
                if not my_future.done():
                    my_future.set_result(result)
                return result
        except Exception as exc:  # noqa: BLE001
            async with session.lock:
                session.in_flight.pop(seq, None)
            if not my_future.done():
                my_future.set_exception(exc)
            raise

    async def _handle_session_start(
        self, event: dict[str, Any], ts_dhaka: datetime
    ) -> tuple[int, dict[str, Any]]:
        session_id = event["session_id"]
        seq = event["seq"]
        canon = canonical_payload(event)

        async with self._get_start_lock(session_id):
            existing = self._sessions.get(session_id)
            if existing is not None:
                async with existing.lock:
                    rec = existing.processed.get(seq)
                    if rec is not None:
                        if rec.canonical == canon:
                            return rec.status, rec.body
                        return 409, {"error": "PAYLOAD_MISMATCH"}
                    return 409, {"error": "STALE_SEQ"}

            cfg = event["config"]
            ledger = SessionLedger.from_config(cfg)
            raw_rules = cfg["rules"]
            default = raw_rules.get("default", {})
            default_ruleset = CompiledRuleset(
                version=str(raw_rules.get("version", "")),
                default_decision=default.get("decision", "APPROVE"),
                default_reason=default.get("reason", "NONE"),
                rules=[],
            )

            try:
                compiled = await self.compiler.compile_ruleset(raw_rules)
                status, body = 200, dict(ACK_BODY)
                compiled_ok = True
            except CompilationError:
                compiled = default_ruleset
                status, body = 422, {"error": "COMPILATION_FAILED"}
                compiled_ok = False

            session = SessionState(
                session_id=session_id,
                gap_timeout_ms=int(cfg["gap_timeout_ms"]),
                ledger=ledger,
                ruleset=compiled,
            )
            session.processed[seq] = ProcessedRecord(
                canonical=canon, status=status, body=body
            )
            if compiled_ok:
                session.history.append((event, ts_dhaka))
            session.next_seq = seq + 1
            self._sessions[session_id] = session
            return status, body

    async def _process_in_order(
        self, session: SessionState, event: dict[str, Any], ts_dhaka: datetime
    ) -> tuple[int, dict[str, Any]]:
        ev_type = event["type"]
        seq = event["seq"]

        if ev_type == "RULES_UPDATE":
            try:
                new_ruleset = await self.compiler.compile_ruleset(event["rules"])
            except CompilationError:
                return 422, {"error": "COMPILATION_FAILED"}
            session.ruleset = new_ruleset
            session.history.append((event, ts_dhaka))
            return 200, dict(ACK_BODY)

        if ev_type == "SESSION_END":
            session.history.append((event, ts_dhaka))
            session.ended = True
            self._mark_completed(session.session_id)
            return 200, dict(ACK_BODY)

        if ev_type == "ANALYST_VERDICT":
            session.ledger.apply_analyst_verdict(event["ref_seq"], event["verdict"])
            session.history.append((event, ts_dhaka))
            return 200, dict(ACK_BODY)

        if ev_type in MONEY_IN_TYPES:
            bal = session.ledger.apply_money_in(event["account_id"], event["amount"])
            session.history.append((event, ts_dhaka))
            return 200, {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": bal,
                "explanation": f"APPROVE incoming {ev_type} of {event['amount']} Taka; balance_after={bal}.",
            }

        if ev_type in MONEY_OUT_TYPES:
            return self._process_money_out(session, seq, event, ts_dhaka)

        # All other non-money events: LOGIN, SIM_SWAP, DEVICE_CHANGE, PASSWORD_RESET, BENEFICIARY_ADD
        session.history.append((event, ts_dhaka))
        return 200, dict(ACK_BODY)

    def _process_money_out(
        self,
        session: SessionState,
        seq: int,
        event: dict[str, Any],
        ts_dhaka: datetime,
    ) -> tuple[int, dict[str, Any]]:
        account_id = event["account_id"]
        amount = event["amount"]
        ledger = session.ledger

        # Always record TRANSFER payee for future ANALYST_VERDICT FRAUD tracking
        ledger.record_transfer_payee(seq, event)

        # Step 2: Frozen account
        if ledger.is_frozen(account_id):
            bal = ledger.get_balance(account_id)
            session.history.append((event, ts_dhaka))
            return 200, {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": bal,
                "explanation": f"DECLINE because account {account_id} is frozen.",
            }

        # Step 3: Insufficient funds
        if not ledger.has_sufficient_funds(account_id, amount):
            bal = ledger.get_balance(account_id)
            session.history.append((event, ts_dhaka))
            return 200, {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": bal,
                "explanation": f"DECLINE due to insufficient funds: available {bal} < amount {amount}.",
            }

        # Step 4: Rule engine
        decision, reason_codes, matched_rules, should_freeze, facts_out = evaluate_ruleset(
            session.ruleset, event, ts_dhaka, ledger, session.history
        )

        # Step 5: Hold capacity
        if decision == "HOLD" and not ledger.has_hold_capacity(ts_dhaka):
            decision = "APPROVE"
            reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            should_freeze = False

        # Step 6 & 7: Freeze + Apply money effect
        bal, actions = ledger.apply_money_out(seq, event, ts_dhaka, decision, should_freeze)
        session.history.append((event, ts_dhaka))

        facts_str = ", ".join(
            f"{k}={'null' if v is None else json.dumps(v, ensure_ascii=False)}"
            for k, v in facts_out.items()
        )
        rules_str = ",".join(matched_rules) if matched_rules else "default"
        explanation = (
            f"{decision} by {rules_str} ({','.join(reason_codes)}); "
            f"facts: {facts_str}."
        )

        return 200, {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": bal,
            "facts": facts_out,
            "explanation": explanation,
        }
