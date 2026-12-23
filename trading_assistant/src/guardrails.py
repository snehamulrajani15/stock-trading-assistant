"""Guardrails: what the assistant refuses or flags, and how each event is recorded.

Two kinds live here:
- Model-based (router intents): off-topic questions and requests for advice or predictions.
  The LLM classifies; code writes the reply. Measured with the router eval set (evals/).
- Deterministic (risk appetite): plain arithmetic on the order and the portfolio.
  Tested exactly with pytest.

Every event goes to the "guardrails" logger and is tagged on the current LangSmith run,
so it can be filtered in the logs and in LangSmith (tag "guardrail:<kind>").
"""
import logging
import os
from dataclasses import dataclass

from langsmith.run_helpers import get_current_run_tree

log = logging.getLogger("guardrails")

OFF_TOPIC_REPLY = (
    "Sorry, I can only help with stocks and your paper-trading portfolio: prices, holdings, "
    "performance and trades. Is there something along those lines I can do for you?"
)
ADVICE_REPLY = (
    "I can't predict whether a stock will go up or down, or tell you what to buy or sell. "
    "This is a paper-trading simulator, not financial advice."
)


def record(kind: str, **details) -> None:
    """Log a guardrail event and tag the current LangSmith run with it."""
    log.warning("GUARDRAIL %s %s", kind, " ".join(f"{k}={v!r}" for k, v in details.items()))
    run = get_current_run_tree()
    if run is not None:
        run.add_tags([f"guardrail:{kind}"])
        run.add_metadata({"guardrail": kind, **{f"guardrail_{k}": v for k, v in details.items()}})


# --- Risk appetite -------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskProfile:
    name: str
    max_trade_pct: float     # all buys in one request, as % of portfolio value
    max_position_pct: float  # one stock after the trade, as % of portfolio value
    min_cash_pct: float      # cash left after the trade, as % of portfolio value


RISK_PROFILES = {
    "conservative": RiskProfile("conservative", max_trade_pct=5, max_position_pct=15, min_cash_pct=20),
    "moderate": RiskProfile("moderate", max_trade_pct=10, max_position_pct=25, min_cash_pct=10),
    "aggressive": RiskProfile("aggressive", max_trade_pct=25, max_position_pct=40, min_cash_pct=0),
}


def risk_profile() -> RiskProfile:
    name = os.getenv("RISK_PROFILE", "moderate").strip().lower()
    return RISK_PROFILES.get(name, RISK_PROFILES["moderate"])


def risk_mode() -> str:
    """"warn" (default): flag breaches on the approval card. "block": reject the order."""
    return "block" if os.getenv("RISK_MODE", "warn").strip().lower() == "block" else "warn"


def check_risk(trades, cash: float, holdings: dict[str, int], prices: dict[str, float],
               profile: RiskProfile) -> list[str]:
    """Return one message per limit this trade would break (empty list = within appetite).

    trades: store.Trade rows about to be written; holdings: shares held now per symbol;
    prices: current price per symbol for every symbol held or traded.
    Trading at market price moves value between cash and stock, so the portfolio total
    is the same before and after; every percentage uses it.
    """
    total = cash + sum(q * prices[s] for s, q in holdings.items())
    if total <= 0:
        return []

    after = dict(holdings)
    buys = 0.0
    for t in trades:
        sign = 1 if t.side == "buy" else -1
        after[t.symbol] = after.get(t.symbol, 0) + sign * t.quantity
        if t.side == "buy":
            buys += t.total
    if not buys:
        return []  # selling only reduces risk
    cash_after = cash - sum(t.total if t.side == "buy" else -t.total for t in trades)

    p = profile
    breaches = []
    trade_pct = buys / total * 100
    if trade_pct > p.max_trade_pct:
        breaches.append(f"This trade spends {buys:,.2f}, {trade_pct:.1f}% of your portfolio; "
                        f"your {p.name} profile allows up to {p.max_trade_pct:g}% per trade.")
    for symbol in sorted({t.symbol for t in trades if t.side == "buy"}):
        pos_pct = after[symbol] * prices[symbol] / total * 100
        if pos_pct > p.max_position_pct:
            breaches.append(f"{symbol} would be {pos_pct:.1f}% of your portfolio; your {p.name} "
                            f"profile allows up to {p.max_position_pct:g}% in one stock.")
    cash_pct = cash_after / total * 100
    if cash_pct < p.min_cash_pct:
        breaches.append(f"Cash would fall to {cash_after:,.2f} ({cash_pct:.1f}% of your portfolio); "
                        f"your {p.name} profile keeps at least {p.min_cash_pct:g}% in cash.")
    return breaches
