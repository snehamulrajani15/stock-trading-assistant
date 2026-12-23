"""Risk-appetite guardrail: exact arithmetic, then the warn and block behaviour in the graph."""
import pytest
from langgraph.types import Command

from guardrails import RISK_PROFILES, check_risk
from store import Trade

MODERATE, CONSERVATIVE = RISK_PROFILES["moderate"], RISK_PROFILES["conservative"]


def buy(symbol, qty, price):
    return Trade("t", symbol, "buy", qty, price, round(qty * price, 2))


def sell(symbol, qty, price):
    return Trade("t", symbol, "sell", qty, price, round(qty * price, 2))


# Portfolio for the pure tests: 1,000 cash + 10 A @ 100 = 2,000 total.
CASH, HELD, PRICES = 1000.0, {"A": 10}, {"A": 100.0, "B": 100.0}


def test_within_appetite():
    assert check_risk([buy("B", 1, 100)], CASH, HELD, PRICES, MODERATE) == []


def test_trade_too_large():
    [msg] = check_risk([buy("B", 3, 100)], CASH, HELD, PRICES, MODERATE)  # 300 = 15%
    assert "spends 300.00, 15.0% of your portfolio" in msg and "up to 10%" in msg


def test_position_too_concentrated():
    [msg] = check_risk([buy("A", 1, 100)], CASH, HELD, PRICES, MODERATE)  # A -> 1,100 = 55%
    assert msg.startswith("A would be 55.0% of your portfolio")


def test_cash_below_floor():
    # 300 cash + 17 A = 2,000; buying 100 of B leaves 200 cash = 10% < 20% for conservative
    [msg] = check_risk([buy("B", 1, 100)], 300.0, {"A": 17}, PRICES, CONSERVATIVE)
    assert "Cash would fall to 200.00 (10.0% of your portfolio)" in msg


def test_selling_never_breaches():
    assert check_risk([sell("A", 10, 100)], CASH, HELD, PRICES, CONSERVATIVE) == []


def test_several_breaches_reported_together():
    msgs = check_risk([buy("A", 8, 100)], CASH, HELD, PRICES, MODERATE)  # 40%, A 90%, cash 10%
    assert len(msgs) == 2  # trade size and concentration; cash 200/2000 = 10% is not below 10%


# --- In the graph: fixture portfolio is 10,000 cash + 15 AAPL + 4 MSFT = 14,460.02 ---------

BIG_BUY = [{"symbol": "AMZN", "side": "buy", "quantity": 10}]  # 1,837.70 = 12.7% > 10%
CFG = {"configurable": {"thread_id": "r"}}


def test_warn_mode_flags_on_approval_card(store, make_graph, caplog):
    graph, _ = make_graph(orders=BIG_BUY)
    state = graph.invoke({"messages": [{"role": "user", "content": "buy"}]}, CFG)
    summary = state["__interrupt__"][0].value
    assert "Outside your moderate risk profile" in summary
    assert "12.7% of your portfolio" in summary
    assert "GUARDRAIL risk_appetite" in caplog.text

    before = len(store.get_trades())
    graph.invoke(Command(resume="yes"), CFG)
    assert len(store.get_trades()) == before + 1  # the user may still approve...
    assert "GUARDRAIL risk_override_approved" in caplog.text  # ...and that is recorded


def test_block_mode_rejects_without_asking(store, make_graph, monkeypatch, caplog):
    monkeypatch.setenv("RISK_MODE", "block")
    graph, _ = make_graph(orders=BIG_BUY)
    before = store.get_trades()
    state = graph.invoke({"messages": [{"role": "user", "content": "buy"}]}, CFG)
    assert "__interrupt__" not in state
    assert state["messages"][-1].content.startswith("Order rejected: it is outside your moderate")
    assert store.get_trades() == before
    assert "GUARDRAIL risk_appetite" in caplog.text


@pytest.mark.parametrize("profile, flagged", [("aggressive", False), ("conservative", True)])
def test_profile_comes_from_env(store, make_graph, monkeypatch, profile, flagged):
    monkeypatch.setenv("RISK_PROFILE", profile)
    graph, _ = make_graph(orders=[{"symbol": "AMZN", "side": "buy", "quantity": 4}])  # 5.1%
    state = graph.invoke({"messages": [{"role": "user", "content": "buy"}]}, CFG)
    assert ("Outside your" in state["__interrupt__"][0].value) is flagged
