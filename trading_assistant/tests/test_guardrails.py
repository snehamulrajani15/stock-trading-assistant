"""Each guardrail rejects with a clear error, before the approval interrupt."""
import pytest

from store import TradeRejectedError
from tools import place_orders


def run(orders):
    # Rejections return before interrupt(), so the tool can run outside a graph.
    return place_orders.invoke({"orders": orders})


@pytest.mark.parametrize("orders, expected", [
    ([{"symbol": "MSFT", "side": "buy", "quantity": 100}], "Not enough cash"),
    ([{"symbol": "AAPL", "side": "sell", "quantity": 16}], "Not enough shares of AAPL"),
    ([{"symbol": "AMZN", "side": "sell", "quantity": 1}], "Not enough shares of AMZN"),
    ([{"symbol": "AAPL", "side": "buy", "quantity": 0}], "Quantity must be positive"),
    ([{"symbol": "AAPL", "side": "buy", "quantity": -3}], "Quantity must be positive"),
    ([{"symbol": "ZZZZ", "side": "buy", "quantity": 1}], "Unknown symbol: ZZZZ"),
    ([{"symbol": "AAPL", "side": "buy", "quantity": 1001}], "Max 1000 shares per order"),
    # The second order fails once the first has used the cash.
    ([{"symbol": "AAPL", "side": "buy", "quantity": 50},
      {"symbol": "MSFT", "side": "buy", "quantity": 10}], "Not enough cash for 10 MSFT"),
])
def test_rejections(store, orders, expected):
    before = store.get_trades()
    result = run(orders)
    assert result.startswith("Order rejected:")
    assert expected in result
    assert store.get_trades() == before


def test_store_rechecks_before_write(store):
    """Even if the tool check is bypassed, the store refuses an over-cash buy."""
    with pytest.raises(TradeRejectedError, match="Not enough cash"):
        store.record_trades([("MSFT", "buy", 100, 412.18)])


def test_price_comes_from_provider(store, make_graph):
    """The order schema has no price field; the provider's price is what gets written."""
    graph, _ = make_graph(orders=[{"symbol": "AMZN", "side": "buy", "quantity": 2, "price": 1.0}])
    from langgraph.types import Command
    cfg = {"configurable": {"thread_id": "p"}}
    graph.invoke({"messages": [{"role": "user", "content": "buy"}]}, cfg)
    graph.invoke(Command(resume="yes"), cfg)
    last = store.get_trades()[-1]
    assert (last.symbol, last.price_per_share, last.total) == ("AMZN", 183.77, 367.54)
