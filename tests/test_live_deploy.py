"""Smoke + Night 0 test against the LIVE deployed Render HTTPS URL."""

from __future__ import annotations

import os
import time
import uuid

import httpx
import pytest

from tests.test_night_0 import FIXTURE_PATH, assert_delivery_match

import asyncio
import json


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("LIVE_BASE_URL"), reason="Set LIVE_BASE_URL to test deployed service")
async def test_live_deployed_night_0() -> None:
    base_url = os.environ["LIVE_BASE_URL"].rstrip("/")
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    # Use a fresh unique session_id so re-running never collides with earlier runs
    fresh_sid = f"S-LIVE-{uuid.uuid4().hex[:8]}"

    async with httpx.AsyncClient(base_url=base_url, timeout=15.0) as client:
        h = await client.get("/health")
        assert h.status_code == 200 and h.json() == {"status": "ok"}

        by_seq = {}
        for d in fixture["deliveries"]:
            ev = dict(d["event"], session_id=fresh_sid)
            by_seq[ev["seq"]] = {"event": ev, "status": d["status"], "body": d["body"]}

        for seq in (1, 2):
            t0 = time.monotonic()
            r = await client.post("/decide", json=by_seq[seq]["event"])
            elapsed = time.monotonic() - t0
            assert elapsed < 8.0, f"seq {seq} took {elapsed:.2f}s (>8s limit!)"
            assert_delivery_match(r, by_seq[seq]["status"], by_seq[seq]["body"])

        async def send_delayed(seq: int, delay: float) -> httpx.Response:
            if delay:
                await asyncio.sleep(delay)
            return await client.post("/decide", json=by_seq[seq]["event"])

        r4, r3 = await asyncio.gather(send_delayed(4, 0.0), send_delayed(3, 0.05))
        assert_delivery_match(r4, by_seq[4]["status"], by_seq[4]["body"])
        assert_delivery_match(r3, by_seq[3]["status"], by_seq[3]["body"])

        for seq in (5, 6, 7):
            t0 = time.monotonic()
            r = await client.post("/decide", json=by_seq[seq]["event"])
            elapsed = time.monotonic() - t0
            assert elapsed < 8.0, f"seq {seq} took {elapsed:.2f}s (>8s limit!)"
            assert_delivery_match(r, by_seq[seq]["status"], by_seq[seq]["body"])
