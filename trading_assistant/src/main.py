"""FastAPI routes. Run from the project root: uvicorn main:app --app-dir src"""
import logging
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Literal

import openai
import truststore
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from langgraph.types import Command
from pydantic import BaseModel

truststore.inject_into_ssl()  # use the OS certificate store (works behind TLS-inspecting proxies)
load_dotenv()  # before any traced or LLM code
logging.basicConfig(level=logging.INFO, format="%(levelname)s:     [%(name)s] %(message)s")

import tools  # noqa: E402
from graph import build_graph  # noqa: E402

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Stock Trading Assistant (paper trading)")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


class ChatRequest(BaseModel):
    thread_id: str
    message: str


class ResumeRequest(BaseModel):
    thread_id: str
    decision: Literal["yes", "no"]


@lru_cache
def get_graph():
    return build_graph()


def to_response(thread_id: str, state: dict) -> dict:
    if state.get("__interrupt__"):
        return {"status": "pending_approval", "thread_id": thread_id,
                "summary": state["__interrupt__"][0].value}
    return {"status": "reply", "reply": state["messages"][-1].content}


@app.exception_handler(openai.APIConnectionError)
def llm_unreachable(_request: Request, _exc: openai.APIConnectionError) -> JSONResponse:
    return JSONResponse(status_code=503, content={
        "detail": "Can't reach the OpenAI API (connection failed or timed out). "
                  "Check your network or proxy, then try again."})


@app.exception_handler(openai.AuthenticationError)
def llm_auth(_request: Request, _exc: openai.AuthenticationError) -> JSONResponse:
    return JSONResponse(status_code=503, content={
        "detail": "OpenAI rejected the API key. Check OPENAI_API_KEY in .env."})


@app.exception_handler(BotoCoreError)
@app.exception_handler(ClientError)
def bedrock_failed(_request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={
        "detail": f"AWS Bedrock call failed: {exc}. If your SSO session expired, run "
                  "`aws sso login --profile <your profile>` and try again."})


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    config = {"configurable": {"thread_id": req.thread_id}}
    state = get_graph().invoke({"messages": [{"role": "user", "content": req.message}]}, config=config)
    return to_response(req.thread_id, state)


@app.post("/chat/resume")
def resume(req: ResumeRequest) -> dict:
    graph = get_graph()
    config = {"configurable": {"thread_id": req.thread_id}}
    if not graph.get_state(config).next:
        raise HTTPException(409, "No pending approval for this thread")
    state = graph.invoke(Command(resume=req.decision), config=config)
    return to_response(req.thread_id, state)


@app.get("/portfolio")
def portfolio() -> dict:
    holdings = []
    for symbol, h in tools.store.get_holdings().items():
        quote = tools.provider.get_quote(symbol)
        holdings.append({**asdict(h), "price": quote.price, "price_source": quote.source,
                         "market_value": round(h.quantity * quote.price, 2)})
    cash = tools.store.get_cash()
    market_value = round(sum(h["market_value"] for h in holdings), 2)
    return {"cash": cash, "holdings": holdings, "market_value": market_value,
            "total_value": round(cash + market_value, 2)}


@app.get("/trades")
def trades() -> list[dict]:
    return [asdict(t) for t in tools.store.get_trades()]


@app.get("/health")
def health() -> dict:
    return {"ok": True}
