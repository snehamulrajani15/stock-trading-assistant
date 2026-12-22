"""Router (classifier stubbed), deterministic handlers and the single approval interrupt."""
import pytest
from langgraph.types import Command

from graph import RouterOutput


def ask(graph, text, thread="t"):
    return graph.invoke({"messages": [{"role": "user", "content": text}]},
                        {"configurable": {"thread_id": thread}})


@pytest.mark.parametrize("text, intent, symbol, expected", [
    ("What is my portfolio worth?", "portfolio_value", None, "Total portfolio value: 14460.02"),
    ("What do I own?", "holdings", None, "AAPL: 15 shares, avg cost 150.00"),
    ("Show my MSFT trades", "trade_history", "MSFT", "buy 4 MSFT @ 400.00"),
    ("How am I doing on AAPL?", "pnl", "AAPL", "AAPL: +561.30 (+24.9%)"),
    ("Price of TSLA?", "quote", "TSLA", "TSLA:"),
])
def test_router_sends_fixed_intents_to_code(store, make_graph, text, intent, symbol, expected):
    graph, llm = make_graph(router={text: RouterOutput(intent=intent, symbol=symbol, confidence=0.95)})
    state = ask(graph, text)
    assert state["intent"] == intent
    assert expected in state["messages"][-1].content
    assert llm.agent_calls == 0  # numbers came from code, not the agent


def test_low_confidence_falls_back_to_agent(store, make_graph):
    text = "hmm, portfolio?"
    graph, llm = make_graph(router={text: RouterOutput(intent="portfolio_value", confidence=0.3)})
    state = ask(graph, text)
    assert state["intent"] == "other"
    assert llm.agent_calls == 1


def test_trade_interrupts_once_for_many_orders(store, make_graph):
    orders = [{"symbol": "AMZN", "side": "buy", "quantity": 2},
              {"symbol": "AAPL", "side": "sell", "quantity": 5}]
    graph, _ = make_graph(orders=orders)
    state = ask(graph, "Buy 2 AMZN and sell 5 AAPL")
    interrupts = state["__interrupt__"]
    assert len(interrupts) == 1
    summary = interrupts[0].value
    assert "buy 2 AMZN @ 183.77" in summary and "sell 5 AAPL @ 187.42" in summary
    assert "Net proceeds: 569.56" in summary  # 937.10 - 367.54, computed in code

    state = graph.invoke(Command(resume="yes"), {"configurable": {"thread_id": "t"}})
    assert "__interrupt__" not in state
    assert state["messages"][-1].content.startswith("Order executed")
