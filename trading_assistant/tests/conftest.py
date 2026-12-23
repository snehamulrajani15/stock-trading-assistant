"""Shared fixtures: temp CSV data, the mock price provider and a stub LLM (no network, no API key)."""
import os
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # modules read data/ relative to the working directory
os.environ.setdefault("OPENAI_API_KEY", "test-key")  # never used: the LLM is stubbed
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["RISK_PROFILE"] = "moderate"  # set before main.py loads .env, which never overrides
os.environ["RISK_MODE"] = "warn"

import tools  # noqa: E402
from graph import RouterOutput, build_graph  # noqa: E402
from market import MockProvider  # noqa: E402
from store import Store  # noqa: E402

# Prices in data/prices.csv used below: AAPL 187.42, MSFT 412.18, AMZN 183.77
TRADES = """timestamp,symbol,side,quantity,price_per_share,total
2026-10-01T10:00:00,AAPL,buy,10,100.00,1000.00
2026-10-02T10:00:00,AAPL,buy,10,200.00,2000.00
2026-10-03T10:00:00,AAPL,sell,5,250.00,1250.00
2026-10-04T10:00:00,MSFT,buy,4,400.00,1600.00
"""


@pytest.fixture
def store(tmp_path, monkeypatch):
    (tmp_path / "trades.csv").write_text(TRADES)
    (tmp_path / "account.csv").write_text("cash\n10000.00\n")
    s = Store(tmp_path)
    monkeypatch.setattr(tools, "store", s)
    monkeypatch.setattr(tools, "provider", MockProvider(ROOT / "data" / "prices.csv"))
    return s


class FakeLLM:
    """Stands in for gpt-4o-mini.

    router: message text -> RouterOutput (unknown text -> 'other').
    orders: the orders the 'agent' passes to place_orders in one call.
    """

    def __init__(self, router=None, orders=None):
        self.router = router or {}
        self.orders = orders
        self.agent_calls = 0

    def with_structured_output(self, schema):
        fake = self

        class Classifier:
            def invoke(self, messages):
                text = messages[-1].content if hasattr(messages[-1], "content") else messages[-1]["content"]
                return fake.router.get(text, RouterOutput(intent="other", confidence=0.9))

        return Classifier()

    def bind_tools(self, _tools):
        return self

    def invoke(self, messages):
        self.agent_calls += 1
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(last.content)
        if self.orders:
            return AIMessage("", tool_calls=[{"name": "place_orders", "args": {"orders": self.orders},
                                              "id": f"call_{self.agent_calls}"}])
        return AIMessage("I can help with paper trading.")


@pytest.fixture
def make_graph():
    def _make(**kwargs):
        llm = FakeLLM(**kwargs)
        return build_graph(llm), llm
    return _make
