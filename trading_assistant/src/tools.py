"""LLM tools: price lookup and a single-approval order tool. Prices and totals come from code only."""
from typing import Literal, TypedDict

from langchain_core.tools import tool
from langgraph.types import interrupt

import guardrails
from market import UnknownSymbolError, YFinanceProvider
from store import Store, TradeRejectedError

MAX_ORDER_SHARES = 1000

provider = YFinanceProvider()
store = Store()


class Order(TypedDict):
    symbol: str
    side: Literal["buy", "sell"]
    quantity: int


@tool
def get_stock_price(symbol: str) -> str:
    """Get the current price of one stock by ticker symbol."""
    try:
        quote = provider.get_quote(symbol)
    except UnknownSymbolError as e:
        return str(e)
    note = "" if quote.source == "live" else " (live price unavailable, using sample price)"
    return f"{quote.symbol}: {quote.price:.2f}{note}"


@tool
def place_orders(orders: list[Order]) -> str:
    """Place ALL buy/sell orders in ONE call. Asks the user for approval before anything is traded.

    Each order has a symbol, a side ("buy" or "sell") and a quantity. Do not pass prices.
    """
    priced = []
    lines = []
    try:
        for o in orders:
            if o["quantity"] > MAX_ORDER_SHARES:
                raise TradeRejectedError(f"Max {MAX_ORDER_SHARES} shares per order: {o['symbol']}")
            quote = provider.get_quote(o["symbol"])
            priced.append((quote.symbol, o["side"], o["quantity"], quote.price))
            note = "" if quote.source == "live" else " [sample price]"
            lines.append(f"{o['side']} {o['quantity']} {quote.symbol} @ {quote.price:.2f}{note}")
        trades, _ = store.check_orders(priced)  # reject impossible orders before asking
    except (UnknownSymbolError, TradeRejectedError) as e:
        return f"Order rejected: {e}"

    breaches = _risk_breaches(trades)
    profile, mode = guardrails.risk_profile(), guardrails.risk_mode()
    if breaches:
        guardrails.record("risk_appetite", profile=profile.name, mode=mode, breaches=breaches)
        if mode == "block":
            return (f"Order rejected: it is outside your {profile.name} risk profile.\n- "
                    + "\n- ".join(breaches))

    total = sum(t.total if t.side == "buy" else -t.total for t in trades)
    summary = "\n".join(lines) + f"\nNet {'cost' if total >= 0 else 'proceeds'}: {abs(total):.2f}"
    if breaches:
        summary += f"\n\n⚠ Outside your {profile.name} risk profile:\n- " + "\n- ".join(breaches)

    decision = interrupt(summary)
    if str(decision).strip().lower() != "yes":
        return "Order cancelled by the user. Nothing was traded."
    if breaches:
        guardrails.record("risk_override_approved", profile=profile.name, breaches=breaches)

    try:
        done = store.record_trades(priced)  # validates again before writing
    except TradeRejectedError as e:
        return f"Order rejected: {e}"
    return "Order executed:\n" + "\n".join(
        f"{t.side} {t.quantity} {t.symbol} @ {t.price_per_share:.2f} = {t.total:.2f}" for t in done)


def _risk_breaches(trades) -> list[str]:
    """Price the whole portfolio and check the trade against the user's risk profile."""
    held = {s: h.quantity for s, h in store.get_holdings().items()}
    symbols = set(held) | {t.symbol for t in trades}
    prices = {s: provider.get_quote(s).price for s in symbols}
    return guardrails.check_risk(trades, store.get_cash(), held, prices, guardrails.risk_profile())


tools = [get_stock_price, place_orders]
