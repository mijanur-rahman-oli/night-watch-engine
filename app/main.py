"""FastAPI entrypoint for Byte City Night Watch real-time fraud rule engine."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.compiler import RuleCompiler
from app.sequencer import SessionManager
from app.validation import ValidationError, validate_raw_event

load_dotenv()


def create_app(compiler: RuleCompiler | None = None) -> FastAPI:
    http_client = httpx.AsyncClient()
    rule_compiler = compiler if compiler is not None else RuleCompiler(http_client=http_client)
    manager = SessionManager(compiler=rule_compiler)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await http_client.aclose()

    app = FastAPI(title="Byte City Night Watch Engine", lifespan=lifespan)
    app.state.manager = manager
    app.state.compiler = rule_compiler

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.post("/decide")
    async def decide(request: Request) -> JSONResponse:
        try:
            raw_body = await request.body()
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                raise ValidationError(400, "MALFORMED_JSON") from exc

            event, ts_dhaka = validate_raw_event(payload)
            status, body = await manager.handle_event(event, ts_dhaka)
            return JSONResponse(status_code=status, content=body)
        except ValidationError as err:
            return JSONResponse(status_code=err.status_code, content={"error": err.code})
        except Exception:  # noqa: BLE001
            return JSONResponse(status_code=500, content={"error": "INTERNAL_ERROR"})

    return app


app = create_app()
