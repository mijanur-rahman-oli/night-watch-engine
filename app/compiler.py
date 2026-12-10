"""Async non-blocking rule compiler with 4-tier failover
(Groq gpt-oss-120b -> qwen3.8-27b -> gpt-oss-20b -> Gemini 2.5 Flash / Vertex Express),
SHA-256 caching, parallel batching, deterministic Post-Compile Verifier, and 1-shot self-repair.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from typing import Any

import httpx

from app.evaluator import CompiledRule, CompiledRuleset

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS = [
    ("openai/gpt-oss-120b", 4.5),
    ("qwen/qwen3.8-27b", 3.5),
    ("openai/gpt-oss-20b", 3.0),
]
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
VERTEX_EXPRESS_URL = "https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent"

VALID_OPS = frozenset({
    "eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing",
})
VALID_DECISIONS = frozenset({"APPROVE", "HOLD", "DECLINE"})
VALID_REASONS = frozenset({
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
})

REASON_PHRASE_MAP = [
    ("account takeover", "ACCOUNT_TAKEOVER"),
    ("mule activity", "MULE_ACTIVITY"),
    ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"),
    ("card testing", "CARD_TESTING"),
    ("dormant reactivation", "DORMANT_REACTIVATION"),
    ("no fraud reason", "NONE"),
]

QUOTED_RE = re.compile(r'"([^"]*)"')


class CompilationError(Exception):
    pass


SYSTEM_PROMPT = """You are an exact compiler for Byte City Bank's Night Watch fraud rule language.
Translate each spoken-English rule into the EXACT JSON AST matching the schema and Keyword Table below.

OUTPUT FORMAT (strict JSON object):
{
  "rules": [
    {
      "id": "<exact rule id>",
      "when": <condition>,
      "then": {
        "decision": "APPROVE" | "HOLD" | "DECLINE",
        "reason": "ACCOUNT_TAKEOVER" | "MULE_ACTIVITY" | "SOCIAL_ENGINEERING_SCAM" | "CARD_TESTING" | "DORMANT_REACTIVATION" | "NONE",
        "freeze": true | false
      },
      "stop": true | false
    }
  ]
}

CONDITION FORMS:
- Leaf: {"fact": "<keyword>", "op": "<op>", "value": <value>} (for "is_missing", set "value": null)
- All:  {"all": [ <condition>, ... ]}
- Any:  {"any": [ <condition>, ... ]}
- Not:  {"not": <condition>}

OPERATORS:
- eq, neq (same JSON type; "is not equal to"/"is something other than" -> neq)
- gt ("more than X"), gte ("X or more", "at least X"), lt ("less than X"), lte ("X or less", "no more than X")
- in ("is one of"), not_in ("is none of", EVEN for 1-element list)
- contains_any ("contains any of these, ignoring case") -> array of strings
- is_missing ("is missing or null") -> value: null

STRICT CONVENTIONS (§1.7):
1. Preserve exact numbers as integers (never round or change).
2. Preserve double-quoted strings VERBATIM (exact case, spacing, Bangla Unicode).
3. STRICT TYPES: Never coerce explicitly named types! "the number 1" MUST be integer 1 (even on a boolean fact), "the string \\"7000\\"" MUST be string "7000" (even on an integer fact).
4. Empty lists/groups: "one of an empty list" -> {"op":"in","value":[]}; "all of an empty list of conditions" -> {"all":[]}; "any of an empty list of conditions" -> {"any":[]}.
5. UNKNOWN FACTS / WINDOWS: If a rule mentions ANY fact, metric, or window NOT listed in the Keyword Table below (e.g., "risk score", "12 minutes"), NEVER snap it to a nearby window and NEVER fail! Emit "fact": "f.unknown_<short_snake_case>" so runtime treats it as missing.
6. Outcome words:
   - "approve" -> APPROVE, "hold" -> HOLD, "decline" -> DECLINE
   - "freeze the account" -> freeze: true (ONLY on DECLINE), else freeze: false
   - "don't check any further rules" / "do not check any further rules" -> stop: true
   - "keep checking the rest" -> stop: false

KEYWORD TABLE (§2):
Event fields:
event.type (LOGIN|DEVICE_CHANGE|SIM_SWAP|PASSWORD_RESET|BENEFICIARY_ADD|TRANSFER|MFS_CASHOUT|CARD_TXN|BILL_PAY|SALARY_CREDIT|REMITTANCE_IN|ANALYST_VERDICT),
event.amount, event.account_id, event.customer.id,
event.customer.segment (STUDENT|SALARIED|BUSINESS|ELDERLY|EXPAT_FAMILY|GENERAL),
event.customer.age_band (18-25|26-35|36-45|46-59|60+),
event.customer.account_age_days, event.customer.last_active_days, event.customer.avg_monthly_out, event.customer.home_geo,
event.geo, event.device_id, event.rail (NPSB|BEFTN|RTGS|INTERNAL), event.memo,
event.counterparty.account_id, event.counterparty.bank, event.counterparty.name, event.counterparty.first_seen,
event.agent_id, event.card_id, event.merchant.id, event.merchant.category, event.merchant.country,
event.entry_mode (ONLINE|POS), event.biller_category, event.source, event.source_country,
event.success, event.old_device_id, event.new_device_id, event.method,
event.beneficiary.account_id, event.beneficiary.bank, event.beneficiary.name, event.ref_seq, event.verdict.

Built-in facts (8):
account.balance, txn.hour, txn.geo_is_home, txn.amount_pct_of_monthly_avg,
counterparty.is_new, counterparty.first_seen_days, counterparty.confirmed_fraud, counterparty.mins_since_beneficiary_add.

Features (49 exact keywords — NO other windows exist!):
- f.agents_90m: distinct agent_id, MFS_CASHOUT, same account_id, 90m (current counts)
- f.bills_20m: count BILL_PAY, same account_id, 20m (excl)
- f.card_30m: count CARD_TXN, same card_id, 30m (excl)
- f.card_cnt_5m: count CARD_TXN, same card_id, 5m (excl)
- f.card_count_10m: count CARD_TXN, same card_id, 10m (excl)
- f.card_max_120m: max amount CARD_TXN, same card_id, 120m (current counts)
- f.card_max_30m: max amount CARD_TXN, same card_id, 30m (excl)
- f.card_txn_15m: count CARD_TXN, same card_id, 15m (excl)
- f.cash_count_60m: count MFS_CASHOUT, same customer.id, 60m (excl)
- f.cash_max_45m: max amount MFS_CASHOUT, same account_id, 45m (excl)
- f.cashouts_10m: count MFS_CASHOUT, same account_id, 10m (excl)
- f.cp_senders_30m: distinct account_id, TRANSFER, same counterparty.account_id, 30m (current counts)
- f.cust_amt_60m: sum amount TRANSFER+LOGIN, same customer.id, 60m (excl)
- f.dev_big_60m: count TRANSFER+MFS_CASHOUT with amount>=10000, same device_id, 60m (excl)
- f.dev_fail_30m: count failed LOGIN, same device_id, 30m (excl)
- f.dev_people_60m: distinct customer.id, LOGIN+TRANSFER, same device_id, 60m (excl)
- f.devices_60m: distinct device_id, LOGIN, same customer.id, 60m (excl)
- f.failed_25m: count failed LOGIN, same customer.id, 25m (excl)
- f.failed_logins_20m, f.failed_logins_30m, f.failed_logins_45m, f.failed_logins_60m: count failed LOGIN, same customer.id, 20/30/45/60m (excl)
- f.last_memo: latest earlier TRANSFER memo, same account_id
- f.last_out_memo: latest earlier TRANSFER+MFS_CASHOUT memo, same account_id
- f.last_reset_method: latest earlier PASSWORD_RESET method, same customer.id
- f.mins_since_device_change: mins since latest DEVICE_CHANGE, same customer.id
- f.mins_since_fail: mins since latest failed LOGIN, same customer.id
- f.mins_since_login: mins since latest successful LOGIN, same customer.id
- f.mins_since_out: mins since latest outgoing payment (TRANSFER/MFS_CASHOUT/CARD_TXN/BILL_PAY), same account_id
- f.mins_since_reset: mins since latest PASSWORD_RESET, same customer.id
- f.mins_since_sim_swap: mins since latest SIM_SWAP, same customer.id
- f.new_device: latest earlier DEVICE_CHANGE new_device_id, same customer.id
- f.out_cnt_60m: count 4 outgoing types, same account_id, 60m (excl)
- f.out_count_10m, f.out_count_15m, f.out_count_20m, f.out_count_25m, f.out_count_30m: count 4 outgoing types, same account_id, 10/15/20/25/30m (excl)
- f.out_new_sum_90m: sum amount TRANSFER to new payee (first_seen missing/null), same account_id, 90m (excl)
- f.out_sum_30m_inc: sum amount 4 outgoing types, same account_id, 30m (current counts)
- f.out_sum_15m, f.out_sum_30m, f.out_sum_60m, f.out_sum_90m: sum amount 4 outgoing types, same account_id, 15/30/60/90m (excl)
- f.payers_60m: distinct account_id, TRANSFER, same counterparty.account_id, 60m (excl)
- f.senders_15m: distinct account_id, TRANSFER, same counterparty.account_id, 15m (current counts)
- f.senders_to_cp_60m: distinct account_id, TRANSFER, same counterparty.account_id, 60m (current counts)
- f.small_card_10m: count CARD_TXN with amount<=100, same card_id, 10m (excl)
- f.tr_max_60m: max amount TRANSFER, same account_id, 60m (excl)

FEW-SHOT EXAMPLE:
Input:
[{"id":"R-ATO-02","text":"Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules."},
{"id":"R-ATO-03","text":"If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."}]
Output:
{"rules":[{"id":"R-ATO-02","when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"then":{"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true},"stop":true},{"id":"R-ATO-03","when":{"all":[{"fact":"f.failed_logins_45m","op":"gte","value":2},{"fact":"f.mins_since_sim_swap","op":"lte","value":60}]},"then":{"decision":"HOLD","reason":"ACCOUNT_TAKEOVER","freeze":false},"stop":false}]}
"""


def _collect_ast_strings(node: Any, out: set[str]) -> None:
    if isinstance(node, str):
        out.add(node)
    elif isinstance(node, list):
        for item in node:
            _collect_ast_strings(item, out)
    elif isinstance(node, dict):
        for k, v in node.items():
            if k == "value":
                _collect_ast_strings(v, out)
            elif k in ("all", "any", "not"):
                _collect_ast_strings(v, out)


def validate_condition_ast(node: Any, depth: int = 0) -> None:
    if depth > 12 or not isinstance(node, dict):
        raise ValueError("Invalid condition node")
    if "all" in node:
        if not isinstance(node["all"], list):
            raise ValueError("'all' must be a list")
        for c in node["all"]:
            validate_condition_ast(c, depth + 1)
        return
    if "any" in node:
        if not isinstance(node["any"], list):
            raise ValueError("'any' must be a list")
        for c in node["any"]:
            validate_condition_ast(c, depth + 1)
        return
    if "not" in node:
        validate_condition_ast(node["not"], depth + 1)
        return
    fact = node.get("fact")
    op = node.get("op")
    if not isinstance(fact, str) or not fact:
        raise ValueError("Leaf missing 'fact' string")
    if op not in VALID_OPS:
        raise ValueError(f"Invalid operator: {op}")
    val = node.get("value")
    if op in ("gt", "gte", "lt", "lte"):
        if not (isinstance(val, int) and not isinstance(val, bool)):
            raise ValueError(f"Operator {op} requires integer value, got {val!r}")
    if op in ("in", "not_in") and not isinstance(val, list):
        raise ValueError(f"Operator {op} requires list value")
    if op == "contains_any":
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            raise ValueError("contains_any requires list of strings")


def verify_compiled_rule(raw_rule: dict[str, Any], compiled: dict[str, Any]) -> dict[str, Any]:
    """Deterministic Post-Compile Verifier checking schema + §1.7 outcome & literal fidelity."""
    if not isinstance(compiled, dict):
        raise ValueError("Compiled rule must be an object")

    validate_condition_ast(compiled.get("when"))

    then = compiled.get("then")
    if not isinstance(then, dict):
        raise ValueError("Missing 'then' object")
    decision = then.get("decision")
    reason = then.get("reason")
    freeze = then.get("freeze", False)
    stop = compiled.get("stop")

    if decision not in VALID_DECISIONS:
        raise ValueError(f"Invalid decision: {decision}")
    if reason not in VALID_REASONS:
        raise ValueError(f"Invalid reason: {reason}")
    if not isinstance(freeze, bool):
        raise ValueError("'freeze' must be bool")
    if not isinstance(stop, bool):
        raise ValueError("'stop' must be bool")

    text = raw_rule["text"]
    text_lower = text.lower()

    if "decline it" in text_lower and decision != "DECLINE":
        raise ValueError(f"Text says 'decline it' but decision={decision}")
    if "hold it" in text_lower and decision != "HOLD":
        raise ValueError(f"Text says 'hold it' but decision={decision}")
    if "approve it" in text_lower and decision != "APPROVE":
        raise ValueError(f"Text says 'approve it' but decision={decision}")

    wants_freeze = "freeze the account" in text_lower
    if wants_freeze and decision == "DECLINE" and not freeze:
        raise ValueError("Text says 'freeze the account' but freeze=False")
    if not wants_freeze and freeze:
        freeze = False
    if decision != "DECLINE":
        freeze = False

    if ("don't check any further rules" in text_lower or "do not check any further rules" in text_lower) and not stop:
        raise ValueError("Text says don't check further rules but stop=False")
    if "keep checking the rest" in text_lower and stop:
        raise ValueError("Text says keep checking the rest but stop=True")

    for phrase, code in REASON_PHRASE_MAP:
        if phrase in text_lower and reason != code:
            raise ValueError(f"Text says '{phrase}' ({code}) but compiled reason={reason}")

    ast_strings: set[str] = set()
    _collect_ast_strings(compiled["when"], ast_strings)
    for literal in QUOTED_RE.findall(text):
        if literal not in ast_strings:
            raise ValueError(f"Quoted literal {literal!r} missing from compiled AST")

    return {
        "when": compiled["when"],
        "then": {"decision": decision, "reason": reason, "freeze": freeze},
        "stop": stop,
    }


class RuleCompiler:
    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self._client = http_client
        self._cache: dict[str, dict[str, Any]] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self._client

    @staticmethod
    def _text_hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _strip_fences(text: str) -> str:
        t = text.strip()
        if t.startswith("```"):
            t = re.sub(r"^```(?:json)?\s*", "", t)
            t = re.sub(r"\s*```$", "", t)
        return t.strip()

    async def _call_groq(self, messages: list[dict[str, str]], model: str, timeout: float = 4.5) -> str:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set")
        resp = await self._get_client().post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": messages,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    async def _call_gemini(self, prompt_text: str, timeout: float = 3.5) -> str:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set")
        base_url = VERTEX_EXPRESS_URL if api_key.startswith("AQ.") else GEMINI_URL
        resp = await self._get_client().post(
            f"{base_url}?key={api_key}",
            headers={"Content-Type": "application/json"},
            json={
                "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
                "generationConfig": {
                    "temperature": 0,
                    "responseMimeType": "application/json",
                },
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    async def _compile_batch(self, batch: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        payload = [{"id": r["id"], "text": r["text"]} for r in batch]
        user_msg = (
            "Compile each rule in this JSON array into the exact output schema. "
            "Return ONLY valid JSON:\n"
            + json.dumps(payload, ensure_ascii=False)
        )

        last_err: Exception | None = None
        for attempt in range(2):
            extra = ""
            if attempt == 1 and last_err is not None:
                extra = f"\n\nPREVIOUS OUTPUT FAILED VALIDATION WITH ERROR: {last_err}\nFix this exact issue and return valid JSON."

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg + extra},
            ]

            chain = [("groq", m, t) for m, t in GROQ_MODELS] + [("gemini", "gemini-2.5-flash", 3.5)]
            for pname, model, tout in chain:
                try:
                    raw_text = (
                        await self._call_groq(messages, model=model, timeout=tout)
                        if pname == "groq"
                        else await self._call_gemini(user_msg + extra, timeout=tout)
                    )
                    parsed = json.loads(self._strip_fences(raw_text))
                    rules_list = parsed.get("rules")
                    if not isinstance(rules_list, list):
                        raise ValueError("Top-level 'rules' list missing")
                    by_id = {r["id"]: r for r in rules_list if isinstance(r, dict) and "id" in r}
                    verified: dict[str, dict[str, Any]] = {}
                    for orig in batch:
                        rid = orig["id"]
                        if rid not in by_id:
                            raise ValueError(f"Missing compiled rule for id={rid}")
                        verified[rid] = verify_compiled_rule(orig, by_id[rid])
                    return verified
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    continue

        raise CompilationError(f"Rule compilation failed: {last_err}")

    async def compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset:
        version = str(raw_ruleset.get("version", ""))
        default = raw_ruleset.get("default", {})
        default_decision = default.get("decision", "APPROVE")
        default_reason = default.get("reason", "NONE")
        raw_rules = raw_ruleset.get("rules", [])

        uncached: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        for r in raw_rules:
            if not r.get("enabled", False):
                continue
            h = self._text_hash(r["text"])
            if h not in self._cache and h not in seen_hashes:
                seen_hashes.add(h)
                uncached.append(r)

        if uncached:
            chunks = [uncached[i : i + 10] for i in range(0, len(uncached), 10)]
            results = await asyncio.gather(*(self._compile_batch(c) for c in chunks))
            for chunk, res_map in zip(chunks, results):
                for r in chunk:
                    self._cache[self._text_hash(r["text"])] = res_map[r["id"]]
                    print("COMPILED:", r["id"], res_map[r["id"]], flush=True)

        compiled_rules: list[CompiledRule] = []
        for r in raw_rules:
            if not r.get("enabled", False):
                compiled_rules.append(
                    CompiledRule(
                        id=r["id"],
                        priority=int(r["priority"]),
                        enabled=False,
                        when=None,
                        decision="APPROVE",
                        reason="NONE",
                        freeze=False,
                        stop=False,
                    )
                )
            else:
                body = self._cache[self._text_hash(r["text"])]
                compiled_rules.append(
                    CompiledRule(
                        id=r["id"],
                        priority=int(r["priority"]),
                        enabled=True,
                        when=body["when"],
                        decision=body["then"]["decision"],
                        reason=body["then"]["reason"],
                        freeze=body["then"]["freeze"],
                        stop=body["stop"],
                    )
                )

        return CompiledRuleset(
            version=version,
            default_decision=default_decision,
            default_reason=default_reason,
            rules=compiled_rules,
        )