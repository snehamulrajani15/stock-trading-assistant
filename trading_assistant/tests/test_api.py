import pytest
from fastapi.testclient import TestClient

import main
from conftest import FakeLLM
from graph import build_graph

BUY = [{"symbol": "AMZN", "side": "buy", "quantity": 10}]


@pytest.fixture
def client(store, monkeypatch):
    graph = build_graph(FakeLLM(orders=BUY))
    monkeypatch.setattr(main, "get_graph", lambda: graph)
    return TestClient(main.app)


def start_buy(client, thread):
    r = client.post("/chat", json={"thread_id": thread, "message": "Buy 10 AMZN"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "pending_approval"
    assert body["thread_id"] == thread
    assert "buy 10 AMZN @ 183.77" in body["summary"]
    assert "Net cost: 1837.70" in body["summary"]


def test_health(client):
    assert client.get("/health").json() == {"ok": True}


def test_chat_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Approve" in r.text and "/chat/resume" in r.text


def test_resume_no_writes_nothing(client, store):
    before = store.get_trades()
    start_buy(client, "no")
    r = client.post("/chat/resume", json={"thread_id": "no", "decision": "no"})
    assert r.json() == {"status": "reply", "reply": "Order cancelled by the user. Nothing was traded."}
    assert store.get_trades() == before
    assert store.get_cash() == 10000.00


def test_resume_yes_appends_rows(client, store):
    before = len(store.get_trades())
    start_buy(client, "yes")
    r = client.post("/chat/resume", json={"thread_id": "yes", "decision": "yes"})
    assert r.json()["status"] == "reply"
    assert "Order executed" in r.json()["reply"]
    trades = store.get_trades()
    assert len(trades) == before + 1
    assert (trades[-1].symbol, trades[-1].quantity, trades[-1].total) == ("AMZN", 10, 1837.70)
    assert store.get_cash() == pytest.approx(10000 - 1837.70)


def test_llm_unreachable_is_503(store, monkeypatch):
    import httpx
    import openai

    class Down:
        def invoke(self, *_a, **_k):
            raise openai.APITimeoutError(request=httpx.Request("POST", "https://api.openai.com"))

    monkeypatch.setattr(main, "get_graph", lambda: Down())
    r = TestClient(main.app).post("/chat", json={"thread_id": "x", "message": "hi"})
    assert r.status_code == 503
    assert "Can't reach the OpenAI API" in r.json()["detail"]


def test_resume_without_pending_is_409(client):
    r = client.post("/chat/resume", json={"thread_id": "nothing", "decision": "yes"})
    assert r.status_code == 409


def test_resume_rejects_bad_decision(client):
    r = client.post("/chat/resume", json={"thread_id": "x", "decision": "maybe"})
    assert r.status_code == 422


def test_portfolio_and_trades(client):
    p = client.get("/portfolio").json()
    assert p["cash"] == 10000.00
    assert {h["symbol"] for h in p["holdings"]} == {"AAPL", "MSFT"}
    assert p["total_value"] == pytest.approx(10000 + 15 * 187.42 + 4 * 412.18)
    assert len(client.get("/trades").json()) == 4
