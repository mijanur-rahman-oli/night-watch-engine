# Night Watch — Byte City Bank Real-Time Fraud Rule Engine

Submission for **RUET Byte City AI Hackathon (RUET CSE Fest 2K27) — Mission 01 (Online Preliminary)**.

## Architecture
- **API & Runtime:** Python 3.11+, FastAPI, Uvicorn (single async worker for deterministic per-session in-memory state), `httpx.AsyncClient` for non-blocking outbound API calls.
- **Validation (`app/validation.py`):** Strict pre-sequencer JSON & schema validation (`400` errors never consume a `seq` slot or mutate state).
- **Sequencer (`app/sequencer.py`):** Per-session `asyncio.Lock` + `asyncio.Condition`, OOO wave buffering, shared single `gap_timeout_ms` (1500 ms) timer per missing `seq`, idempotent replay cache (ignoring `received_at`), `409 PAYLOAD_MISMATCH`, `409 STALE_SEQ`, and bounded completed-session history.
- **Bank Ledger (`app/ledger.py`):** Exact available balances, permanent freezes, Dhaka clock-hour (`YYYY-MM-DDTHH`) analyst hold capacity, `INTERNAL` transfers, and `ANALYST_VERDICT` hold resolution + permanent `confirmed_fraud` tracking.
- **Features & Evaluator (`app/features.py`, `app/evaluator.py`):** All 8 built-in facts and all 49 `f.*` windowed features, strict JSON type semantics (`bool != int`), Unicode NFC case-insensitive `contains_any`, `(priority, id)` rule ordering, `stop` control, and exact `facts` projection.
- **Rule Compiler (`app/compiler.py`):** Async batched compiler (`Groq llama-3.3-70b-versatile` primary with automatic `Gemini 2.5 Flash` failover), SHA-256 rule-text cache, disabled-rule skipping, deterministic Post-Compile Verifier (verifying quoted literals, `freeze`, `stop`, and reason phrases), and 1-shot AST self-repair.

## Local Setup & Run
```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash (or source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
cp .env.example .env            # Add GROQ_API_KEY and GEMINI_API_KEY
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Testing
```bash
python -m pytest -v
```

## AI Coding Assistants Used
- **Google Gemini** (architecture design, specification audit, code generation, and test verification)
- **Groq (`llama-3.3-70b-versatile`)** and **Google Gemini (`gemini-2.5-flash`)** (runtime natural-language fraud rule compilation)
