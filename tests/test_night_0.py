"""Night 0 (P-03) exact field-by-field verification test (offline + optional live LLM)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.compiler import RuleCompiler
from app.evaluator import CompiledRule, CompiledRuleset
from app.main import create_app

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "Night_Watch_Night_0.json"


class StubNight0Compiler(RuleCompiler):
    """Exact spec-defined ASTs for Night 0 (R-1 and R-2) for deterministic offline testing."""

    async def compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset:
        version = raw_ruleset["version"]
        default = raw_ruleset["default"]
        r_ato_02 = CompiledRule(
            id="R-ATO-02",
            priority=10,
            enabled=True,
            when={
                "all": [
                    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                    {"fact": "counterparty.is_new", "op": "eq", "value": True},
                    {
                        "any": [
                            {"fact": "event.amount", "op": "gte", "value": 50000},
                            {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                        ]
                    },
                ]
            },
            decision="DECLINE",
            reason="ACCOUNT_TAKEOVER",
            freeze=True,
            stop=True,
        )
        r_ato_03 = CompiledRule(
            id="R-ATO-03",
            priority=20,
            enabled=True,
            when={
                "all": [
                    {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                ]
            },
            decision="HOLD",
            reason="ACCOUNT_TAKEOVER",
            freeze=False,
            stop=False,
        )
        rules = [r_ato_02] if version == "R-1" else [r_ato_02, r_ato_03]
        return CompiledRuleset(
            version=version,
            default_decision=default["decision"],
            default_reason=default["reason"],
            rules=rules,
        )


def assert_delivery_match(resp: httpx.Response, expected_status: int, expected_body: dict[str, Any]) -> None:
    assert resp.status_code == expected_status, f"status {resp.status_code} != {expected_status}: {resp.text}"
    body = resp.json()
    for key in ("decision", "reason_codes", "matched_rules", "actions"):
        assert body.get(key) == expected_body[key], f"Mismatch on {key}: {body.get(key)} != {expected_body[key]}"
    if "balance_after" in expected_body:
        assert body.get("balance_after") == expected_body["balance_after"]
    if "facts" in expected_body:
        assert body.get("facts") == expected_body["facts"], f"Facts mismatch: {body.get('facts')} != {expected_body['facts']}"
    if "explanation" in expected_body:
        assert isinstance(body.get("explanation"), str) and len(body["explanation"]) > 0


async def replay_night_0(client: httpx.AsyncClient) -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    deliveries = fixture["deliveries"]

    # Health check
    h = await client.get("/health")
    assert h.status_code == 200
    assert h.json() == {"status": "ok"}

    by_seq = {d["event"]["seq"]: d for d in deliveries}

    # seq 1 & 2 sequential
    for seq in (1, 2):
        d = by_seq[seq]
        r = await client.post("/decide", json=d["event"])
        assert_delivery_match(r, d["status"], d["body"])

    # OOO wave: send seq 4 first, then seq 3 after 50ms stagger
    async def send_delayed(seq: int, delay: float) -> httpx.Response:
        if delay:
            await asyncio.sleep(delay)
        return await client.post("/decide", json=by_seq[seq]["event"])

    r4, r3 = await asyncio.gather(send_delayed(4, 0.0), send_delayed(3, 0.05))
    assert_delivery_match(r4, by_seq[4]["status"], by_seq[4]["body"])
    assert_delivery_match(r3, by_seq[3]["status"], by_seq[3]["body"])

    # seq 5, 6, 7 sequential
    for seq in (5, 6, 7):
        d = by_seq[seq]
        r = await client.post("/decide", json=d["event"])
        assert_delivery_match(r, d["status"], d["body"])


@pytest.mark.asyncio
async def test_night_0_offline() -> None:
    app = create_app(compiler=StubNight0Compiler())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await replay_night_0(client)


@pytest.mark.asyncio
@pytest.mark.skipif(
    not (os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY")),
    reason="Set GROQ_API_KEY or GEMINI_API_KEY to run live compiler test",
)
async def test_night_0_live_llm() -> None:
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await replay_night_0(client)
