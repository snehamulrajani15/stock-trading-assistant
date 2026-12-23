# Stock Trading Assistant (paper trading)

A small LangGraph agent behind a FastAPI service: you chat with it about stocks, it answers
portfolio questions straight from your own data, and it asks for your approval before any trade.

> **Paper trading only.** This is a simulator for a portfolio project. No real orders are
> placed, the sample portfolio is synthetic, and nothing here is financial advice.

![Demo: a quote, holdings, and a two-stock buy approved once](docs/demo.gif)

## What it shows

- **Intent routing.** A cheap `gpt-4o-mini` classifier (structured output) picks one intent.
  Fixed questions (portfolio value, holdings, trade history, P&L, quotes) are answered by
  plain Python from the CSVs, so every number is exact. Everything else goes to a tool agent.
- **Human in the loop.** Trades go through one tool, `place_orders(orders)`, that prices every
  order, runs the guardrails and then pauses the graph with `interrupt()`. The API returns a
  pending approval; the user's yes/no resumes the same thread with `Command(resume=...)`.
  The user is asked **once**, however many stocks are in the order.
- **Guardrails in code.** Cash, shares held, positive quantities, known symbols and a
  1,000-share cap per order are checked before the approval and again before writing.
  Prices come only from the market provider; the LLM never supplies a price or a total.
  A **risk-appetite** check (conservative, moderate or aggressive) flags or blocks trades that
  are too large, too concentrated in one stock or leave too little cash.
- **Topic guardrails.** Off-topic questions (the weather) and requests for predictions or
  advice ("will NVDA go up?") are routed to polite, code-written replies. Every guardrail
  event is logged and tagged in LangSmith (`guardrail:<kind>`).
- **Evals.** A labelled router dataset run as a LangSmith experiment, scoring intent
  accuracy, guardrail recall and false-guardrail rate. See
  [docs/guardrails-and-evals.md](docs/guardrails-and-evals.md) for how it all works.
- **Observability.** Every run is traced in LangSmith (router, handler, agent, tool calls).
  <!-- Sample trace: paste a public LangSmith trace link here -->

## Architecture

```mermaid
flowchart LR
    UI[Chat page<br/>static/index.html] -->|POST /chat, /chat/resume| API[FastAPI<br/>main.py]
    API --> G
    subgraph G[LangGraph + MemorySaver]
        R[router<br/>gpt-4o-mini classifier] -->|portfolio_value, holdings,<br/>trade_history, pnl, quote| H[handlers.py<br/>deterministic]
        R -->|trade, other| A[agent<br/>gpt-4o-mini + tools]
        A <--> T[tools.py<br/>get_stock_price, place_orders]
        T -.->|interrupt: approve?| API
    end
    H --> S[(store.py<br/>trades.csv, account.csv)]
    T --> S
    H --> M[market.py<br/>yfinance, CSV fallback]
    T --> M
    G -.-> LS[LangSmith]
```

| Module | Role |
| --- | --- |
| `src/main.py` | FastAPI routes and the chat page |
| `src/graph.py` | Router node, handler node, tool agent, `MemorySaver` checkpointer |
| `src/handlers.py` | Deterministic answers for the fixed intents |
| `src/tools.py` | `get_stock_price` and the single-approval `place_orders` |
| `src/market.py` | yfinance provider with a 60 s cache; falls back to `data/prices.csv` |
| `src/store.py` | CSV reads and writes; holdings and average cost derived from trades |

## Run it

Requires Python 3.12+ and an OpenAI API key (or AWS Bedrock access, see below).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add OPENAI_API_KEY (and LangSmith keys for tracing)
cd trading_assistant
uvicorn main:app --app-dir src
```

Open <http://127.0.0.1:8000> for the chat page, or <http://127.0.0.1:8000/docs> for the API.

With Docker:

```bash
docker build -t trading-assistant .
docker run --rm -p 8000:8000 --env-file .env trading-assistant
```

Regenerate the synthetic portfolio with `python scripts/generate_sample_data.py --seed 42`.

### Choosing the model

`LLM_PROVIDER=openai` (the default) uses `gpt-4o-mini`. `LLM_PROVIDER=bedrock` uses Claude Haiku
on Amazon Bedrock instead, with credentials from your AWS profile; set `BEDROCK_MODEL`,
`AWS_REGION` and `AWS_PROFILE` (see `.env.example`). With an SSO profile, run
`aws sso login --profile <profile>` first.

### Risk appetite

`RISK_PROFILE` is `conservative`, `moderate` (default) or `aggressive`. `RISK_MODE=warn`
(default) shows breaches on the approval card; `RISK_MODE=block` rejects the order.

### Tracing

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT` in `.env`.
`LANGSMITH_ENDPOINT` must match your account's region:
`https://api.smith.langchain.com` (US) or `https://eu.api.smith.langchain.com` (EU).
The app uses the operating system's certificate store (`truststore`), so it also works
behind a corporate proxy that inspects TLS.

## API

| Endpoint | Request | Response |
| --- | --- | --- |
| `POST /chat` | `{thread_id, message}` | `{status: "reply", reply}` or `{status: "pending_approval", thread_id, summary}` |
| `POST /chat/resume` | `{thread_id, decision: "yes" \| "no"}` | `{status: "reply", reply}`; `409` if nothing is pending |
| `GET /portfolio` | | Cash, holdings with live prices, market and total value |
| `GET /trades` | | Trade history |
| `GET /health` | | `{ok: true}` |

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"thread_id": "demo", "message": "Buy 20 AMZN and 10 MSFT"}'
# {"status": "pending_approval", "thread_id": "demo",
#  "summary": "buy 20 AMZN @ ...\nbuy 10 MSFT @ ...\nNet cost: ..."}

curl -s localhost:8000/chat/resume -H 'content-type: application/json' \
  -d '{"thread_id": "demo", "decision": "yes"}'
# {"status": "reply", "reply": "Order executed:\n..."}
```

## Tests

```bash
cd trading_assistant
python -m pytest
```

The suite needs no network or API key: it uses the CSV price provider, a temp data
directory and a stub LLM. It covers the store (holdings, average cost, cash, all-or-nothing
writes), every guardrail, the router and handlers, the single interrupt for multi-stock
orders, the API approval flow (`no` writes nothing, `yes` appends rows) and every guardrail.

The router is measured separately with the real model:

```bash
cd trading_assistant
python evals/run_router_eval.py --local   # or without --local to record a LangSmith experiment
```

## Data and trade-offs

- `data/trades.csv` is the single source of truth: holdings and average cost are derived
  from it, never stored. `data/account.csv` holds the cash balance. Both start from
  synthetic data and are committed on purpose so the demo works out of the box.
- **CSV instead of a database** keeps setup at zero and the data easy to inspect, but CSV
  has no concurrency safety. Writes are guarded by a file lock and the app is meant to run
  as **one worker for one user**. A real service would use a database with transactions.
- Conversation memory (`MemorySaver`) is in-process, so pending approvals are lost on restart.
- yfinance is unofficial and can rate-limit; prices are cached for 60 s and fall back to
  `data/prices.csv`, and replies say when a sample price was used.
