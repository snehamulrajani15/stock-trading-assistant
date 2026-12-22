import pytest

from store import TradeRejectedError


def test_holdings_and_avg_cost(store):
    held = store.get_holdings()
    assert set(held) == {"AAPL", "MSFT"}
    # 20 AAPL at avg 150; selling 5 keeps avg 150 for the remaining 15
    assert held["AAPL"].quantity == 15
    assert held["AAPL"].avg_cost == 150.00
    assert held["MSFT"].quantity == 4
    assert held["MSFT"].avg_cost == 400.00


def test_fully_sold_symbol_is_not_held(store):
    store.record_trades([("MSFT", "sell", 4, 410.0)])
    assert "MSFT" not in store.get_holdings()


def test_cash(store):
    assert store.get_cash() == 10000.00


def test_record_trades_updates_cash_and_rows(store):
    before = len(store.get_trades())
    store.record_trades([("AMZN", "buy", 10, 183.77), ("AAPL", "sell", 5, 187.42)])
    assert len(store.get_trades()) == before + 2
    assert store.get_cash() == pytest.approx(10000 - 1837.70 + 937.10)


def test_record_trades_is_all_or_nothing(store):
    before = store.get_trades()
    with pytest.raises(TradeRejectedError):
        store.record_trades([("AMZN", "buy", 1, 183.77), ("MSFT", "sell", 100, 412.18)])
    assert store.get_trades() == before
    assert store.get_cash() == 10000.00
