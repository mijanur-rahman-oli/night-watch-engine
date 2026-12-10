"""9-Dimension Automated-Grader Torture Suite for Byte City Night Watch."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from app.compiler import RuleCompiler, verify_compiled_rule
from app.evaluator import CompiledRule, CompiledRuleset
from app.main import create_app


class DictRuleCompiler(RuleCompiler):
    """Deterministic test compiler returning pre-specified CompiledRuleset per version."""

    def __init__(self, rulesets: dict[str, CompiledRuleset]) -> None:
        super().__init__()
        self._rulesets = rulesets

    async def compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset:
        return self._rulesets[raw_ruleset["version"]]


def make_customer(cid: str = "C-1", home_geo: str = "Dhaka", avg: int = 20000) -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 1,
        "avg_monthly_out": avg,
        "home_geo": home_geo,
    }


def make_start(
    sid: str,
    accounts: list[dict[str, Any]],
    version: str = "V1",
    hold_cap: int = 2,
    gap_ms: int = 150,
) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_cap,
            "gap_timeout_ms": gap_ms,
            "accounts": accounts,
            "rules": {"version": version, "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
        },
    }


@pytest.mark.asyncio
async def test_validation_400_and_no_seq_consumption() -> None:
    rs = {"V1": CompiledRuleset("V1", "APPROVE", "NONE", [])}
    app = create_app(compiler=DictRuleCompiler(rs))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # MALFORMED_JSON
        r = await client.post("/decide", content=b"{bad json", headers={"Content-Type": "application/json"})
        assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

        # UNKNOWN_TYPE
        r = await client.post("/decide", json={
            "session_id": "S-VAL", "seq": 1, "type": "BOGUS",
            "ts": "2026-12-10T22:00:00+06:00", "received_at": "2026-12-10T22:00:00+06:00",
        })
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_TYPE"}

        # UNKNOWN_SESSION
        r = await client.post("/decide", json={
            "session_id": "S-NOPE", "seq": 2, "type": "SESSION_END",
            "ts": "2026-12-10T22:01:00+06:00", "received_at": "2026-12-10T22:01:00+06:00",
        })
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_SESSION"}

        # Start valid session
        r = await client.post("/decide", json=make_start("S-VAL", [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}]))
        assert r.status_code == 200

        # Invalid amount (bool True is NOT int!) at seq=2 -> must NOT consume seq=2
        r = await client.post("/decide", json={
            "session_id": "S-VAL", "seq": 2, "type": "BILL_PAY",
            "ts": "2026-12-10T22:01:00+06:00", "received_at": "2026-12-10T22:01:00+06:00",
            "customer": make_customer(), "account_id": "A-1", "amount": True, "biller_category": "GAS",
        })
        assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

        # UNKNOWN_ACCOUNT on INTERNAL transfer counterparty -> must NOT consume seq=2
        r = await client.post("/decide", json={
            "session_id": "S-VAL", "seq": 2, "type": "TRANSFER",
            "ts": "2026-12-10T22:01:00+06:00", "received_at": "2026-12-10T22:01:00+06:00",
            "customer": make_customer(), "account_id": "A-1", "amount": 500, "rail": "INTERNAL",
            "device_id": "D-1", "geo": "Dhaka",
            "counterparty": {"account_id": "A-MISSING", "bank": "BCB", "name": "Ghost", "first_seen": None},
        })
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

        # Now valid seq=2 MUST succeed!
        r = await client.post("/decide", json={
            "session_id": "S-VAL", "seq": 2, "type": "BILL_PAY",
            "ts": "2026-12-10T22:01:00+06:00", "received_at": "2026-12-10T22:01:00+06:00",
            "customer": make_customer(), "account_id": "A-1", "amount": 1000, "biller_category": "GAS",
        })
        assert r.status_code == 200 and r.json()["balance_after"] == 9000


@pytest.mark.asyncio
async def test_gap_timeout_stale_seq_and_shared_timer() -> None:
    rs = {"V1": CompiledRuleset("V1", "APPROVE", "NONE", [])}
    app = create_app(compiler=DictRuleCompiler(rs))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await client.post("/decide", json=make_start("S-GAP", [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}], gap_ms=150))

        # seq 2 is LOST; send seq 3 and seq 4 concurrently -> must share seq 2's single 150ms timer and execute 3 then 4
        ev3 = {
            "session_id": "S-GAP", "seq": 3, "type": "BILL_PAY",
            "ts": "2026-12-10T22:03:00+06:00", "received_at": "2026-12-10T22:03:00+06:00",
            "customer": make_customer(), "account_id": "A-1", "amount": 1000, "biller_category": "GAS",
        }
        ev4 = {
            "session_id": "S-GAP", "seq": 4, "type": "BILL_PAY",
            "ts": "2026-12-10T22:04:00+06:00", "received_at": "2026-12-10T22:04:00+06:00",
            "customer": make_customer(), "account_id": "A-1", "amount": 2000, "biller_category": "GAS",
        }
        r3, r4 = await asyncio.gather(
            client.post("/decide", json=ev3),
            client.post("/decide", json=ev4),
        )
        assert r3.status_code == 200 and r3.json()["balance_after"] == 9000
        assert r4.status_code == 200 and r4.json()["balance_after"] == 7000

        # Late arrival of dropped seq 2 -> 409 STALE_SEQ
        ev2_late = {
            "session_id": "S-GAP", "seq": 2, "type": "BILL_PAY",
            "ts": "2026-12-10T22:02:00+06:00", "received_at": "2026-12-10T22:09:00+06:00",
            "customer": make_customer(), "account_id": "A-1", "amount": 500, "biller_category": "GAS",
        }
        r2 = await client.post("/decide", json=ev2_late)
        assert r2.status_code == 409 and r2.json() == {"error": "STALE_SEQ"}

        # Duplicate of seq 3 with different received_at -> exact replay
        ev3_dup = dict(ev3, received_at="2026-12-10T22:15:00+06:00")
        r3_dup = await client.post("/decide", json=ev3_dup)
        assert r3_dup.status_code == 200 and r3_dup.json() == r3.json()

        # Payload mismatch on seq 3 -> 409 PAYLOAD_MISMATCH
        ev3_bad = dict(ev3, amount=9999)
        r3_bad = await client.post("/decide", json=ev3_bad)
        assert r3_bad.status_code == 409 and r3_bad.json() == {"error": "PAYLOAD_MISMATCH"}


@pytest.mark.asyncio
async def test_ledger_internal_hold_verdict_freeze_and_midnight_capacity() -> None:
    hold_rule = CompiledRule(
        id="R-HOLD", priority=10, enabled=True,
        when={"fact": "event.amount", "op": "eq", "value": 3000},
        decision="HOLD", reason="MULE_ACTIVITY", freeze=False, stop=True,
    )
    fraud_cp_rule = CompiledRule(
        id="R-CF", priority=20, enabled=True,
        when={"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
        decision="DECLINE", reason="MULE_ACTIVITY", freeze=True, stop=True,
    )
    rs = {"V1": CompiledRuleset("V1", "APPROVE", "NONE", [hold_rule, fraud_cp_rule])}
    app = create_app(compiler=DictRuleCompiler(rs))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await client.post("/decide", json=make_start(
            "S-LED",
            [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 10000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 5000},
            ],
            hold_cap=1,
        ))

        # seq 2: INTERNAL transfer 3000 at 23:50 -> HOLD (reserves A-1 -> 7000, A-2 still 5000, uses 23:00 cap)
        r2 = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 2, "type": "TRANSFER",
            "ts": "2026-12-10T23:50:00+06:00", "received_at": "2026-12-10T23:50:00+06:00",
            "customer": make_customer("C-1"), "account_id": "A-1", "amount": 3000, "rail": "INTERNAL",
            "device_id": "D-1", "geo": "Dhaka",
            "counterparty": {"account_id": "A-2", "bank": "BCB", "name": "B", "first_seen": None},
        })
        assert r2.json()["decision"] == "HOLD" and r2.json()["balance_after"] == 7000

        # seq 3: Second HOLD at 23:55 -> HOLD_CAPACITY_EXCEEDED -> APPROVE!
        r3 = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 3, "type": "TRANSFER",
            "ts": "2026-12-10T23:55:00+06:00", "received_at": "2026-12-10T23:55:00+06:00",
            "customer": make_customer("C-1"), "account_id": "A-1", "amount": 3000, "rail": "NPSB",
            "device_id": "D-1", "geo": "Dhaka",
            "counterparty": {"account_id": "X-9", "bank": "EBL", "name": "X", "first_seen": None},
        })
        assert r3.json()["decision"] == "APPROVE"
        assert r3.json()["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        assert r3.json()["matched_rules"] == ["R-HOLD"]
        assert r3.json()["balance_after"] == 4000

        # seq 4: ANALYST_VERDICT LEGIT on seq 2 -> credits A-2 to 8000!
        r4 = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 4, "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T23:56:00+06:00", "received_at": "2026-12-10T23:56:00+06:00",
            "ref_seq": 2, "verdict": "LEGIT",
        })
        assert r4.status_code == 200

        # seq 5: ANALYST_VERDICT FRAUD on seq 3 (which was APPROVED, not HELD!) -> STILL marks X-9 as confirmed_fraud!
        r5 = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 5, "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T23:57:00+06:00", "received_at": "2026-12-10T23:57:00+06:00",
            "ref_seq": 3, "verdict": "FRAUD",
        })
        assert r5.status_code == 200

        # seq 6: New hour after midnight (00:05 next day) -> hold capacity is fresh!
        # Transfer to X-9 (amount 1000) triggers R-CF -> DECLINE + FREEZE A-1!
        r6 = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 6, "type": "TRANSFER",
            "ts": "2026-12-11T00:05:00+06:00", "received_at": "2026-12-11T00:05:00+06:00",
            "customer": make_customer("C-1"), "account_id": "A-1", "amount": 1000, "rail": "NPSB",
            "device_id": "D-1", "geo": "Dhaka",
            "counterparty": {"account_id": "X-9", "bank": "EBL", "name": "X", "first_seen": None},
        })
        assert r6.json()["decision"] == "DECLINE"
        assert r6.json()["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
        assert r6.json()["facts"]["counterparty.confirmed_fraud"] is True

        # seq 7: Money-in to frozen A-1 STILL CREDITS!
        r7 = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 7, "type": "SALARY_CREDIT",
            "ts": "2026-12-11T00:06:00+06:00", "received_at": "2026-12-11T00:06:00+06:00",
            "customer": make_customer("C-1"), "account_id": "A-1", "amount": 5000, "source": "Corp",
        })
        assert r7.json()["decision"] == "APPROVE" and r7.json()["balance_after"] == 9000

        # seq 8: Money-out from frozen A-1 -> ACCOUNT_FROZEN
        r8 = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 8, "type": "BILL_PAY",
            "ts": "2026-12-11T00:07:00+06:00", "received_at": "2026-12-11T00:07:00+06:00",
            "customer": make_customer("C-1"), "account_id": "A-1", "amount": 100, "biller_category": "GAS",
        })
        assert r8.json()["decision"] == "DECLINE" and r8.json()["reason_codes"] == ["ACCOUNT_FROZEN"]

        # seq 9: Verify A-2 actually got the 3000 INTERNAL credit (5000 + 3000 = 8000 -> -1000 = 7000)
        r9 = await client.post("/decide", json={
            "session_id": "S-LED", "seq": 9, "type": "BILL_PAY",
            "ts": "2026-12-11T00:08:00+06:00", "received_at": "2026-12-11T00:08:00+06:00",
            "customer": make_customer("C-2"), "account_id": "A-2", "amount": 1000, "biller_category": "GAS",
        })
        assert r9.json()["decision"] == "APPROVE" and r9.json()["balance_after"] == 7000


@pytest.mark.asyncio
async def test_30_concurrent_rush_hour_and_strict_types_and_bangla_nfc() -> None:
    strict_rule = CompiledRule(
        id="R-STRICT", priority=10, enabled=True,
        when={"fact": "counterparty.is_new", "op": "eq", "value": 1},  # bool != int -> MUST BE FALSE!
        decision="DECLINE", reason="ACCOUNT_TAKEOVER", freeze=False, stop=False,
    )
    bangla_rule = CompiledRule(
        id="R-BN", priority=20, enabled=True,
        when={"fact": "event.memo", "op": "contains_any", "value": ["টাকা"]},
        decision="HOLD", reason="SOCIAL_ENGINEERING_SCAM", freeze=False, stop=False,
    )
    unknown_rule = CompiledRule(
        id="R-UNK", priority=30, enabled=True,
        when={"not": {"fact": "f.unknown_risk_score", "op": "gte", "value": 80}},  # missing -> false -> not -> True!
        decision="APPROVE", reason="NONE", freeze=False, stop=False,
    )
    rs = {"V1": CompiledRuleset("V1", "APPROVE", "NONE", [strict_rule, bangla_rule, unknown_rule])}
    app = create_app(compiler=DictRuleCompiler(rs))

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # 1. Rush-hour 30 concurrent withdrawals on 10,000 Taka account (each 1000 -> exactly 10 APPROVE, 20 INSUFFICIENT_FUNDS)
        await client.post("/decide", json=make_start(
            "S-RUSH", [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}], hold_cap=5,
        ))

        async def send_bill(seq: int) -> httpx.Response:
            return await client.post("/decide", json={
                "session_id": "S-RUSH", "seq": seq, "type": "BILL_PAY",
                "ts": f"2026-12-10T22:01:{seq:02d}+06:00",
                "received_at": f"2026-12-10T22:01:{seq:02d}+06:00",
                "customer": make_customer(), "account_id": "A-1", "amount": 1000, "biller_category": "GAS",
            })

        # Send all 30 out of order concurrently!
        seqs = list(range(2, 32))
        resps = await asyncio.gather(*(send_bill(s) for s in reversed(seqs)))
        by_seq = {s: r.json() for s, r in zip(reversed(seqs), resps)}
        for s in range(2, 12):
            assert by_seq[s]["decision"] == "APPROVE"
            assert by_seq[s]["balance_after"] == 10000 - (s - 1) * 1000
        for s in range(12, 32):
            assert by_seq[s]["decision"] == "DECLINE"
            assert by_seq[s]["reason_codes"] == ["INSUFFICIENT_FUNDS"]
            assert by_seq[s]["balance_after"] == 0

        # 2. Strict type + Bangla NFC + unknown feature + multi-rule merge
        await client.post("/decide", json=make_start(
            "S-RULE", [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}], hold_cap=5,
        ))
        r = await client.post("/decide", json={
            "session_id": "S-RULE", "seq": 2, "type": "TRANSFER",
            "ts": "2026-12-10T22:10:00+06:00", "received_at": "2026-12-10T22:10:00+06:00",
            "customer": make_customer(), "account_id": "A-1", "amount": 1000, "rail": "NPSB",
            "device_id": "D-1", "geo": "Dhaka",
            "counterparty": {"account_id": "X-1", "bank": "EBL", "name": "Test", "first_seen": None},
            "memo": "জরুরি টাকা পাঠান",
        })
        body = r.json()
        assert body["matched_rules"] == ["R-BN", "R-UNK"]  # R-STRICT did NOT match (True != 1)
        assert body["decision"] == "HOLD"  # HOLD > APPROVE
        assert body["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM"]  # NONE omitted
        assert "event.memo" not in body["facts"]  # event.* never echoed!
        assert body["facts"]["counterparty.is_new"] is True


def test_post_compile_verifier_catches_hallucinations() -> None:
    raw = {
        "id": "R-1",
        "text": 'If the memo contains any of these, ignoring case: "urgent", decline it as an account takeover, freeze the account, and don\'t check any further rules.',
    }
    good = {
        "when": {"fact": "event.memo", "op": "contains_any", "value": ["urgent"]},
        "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
        "stop": True,
    }
    verified = verify_compiled_rule(raw, good)
    assert verified["then"]["freeze"] is True and verified["stop"] is True

    # Missing freeze should raise!
    bad_freeze = {
        "when": {"fact": "event.memo", "op": "contains_any", "value": ["urgent"]},
        "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
        "stop": True,
    }
    with pytest.raises(ValueError, match="freeze"):
        verify_compiled_rule(raw, bad_freeze)

    # Missing quoted literal should raise!
    bad_literal = {
        "when": {"fact": "event.memo", "op": "contains_any", "value": ["wrong"]},
        "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
        "stop": True,
    }
    with pytest.raises(ValueError, match="Quoted literal"):
        verify_compiled_rule(raw, bad_literal)
