"""Router eval: run the real classifier over a labelled dataset and score it.

    python evals/run_router_eval.py            # sync the dataset to LangSmith and run an experiment
    python evals/run_router_eval.py --local    # same scores, printed only (no LangSmith upload)
    python evals/run_router_eval.py --min-recall 0.95 --max-false-rate 0.1   # CI gate: exit 1 if missed

Run from trading_assistant/. Uses the model set in .env (LLM_PROVIDER), like the app.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import truststore
from dotenv import load_dotenv

truststore.inject_into_ssl()
load_dotenv()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from graph import GUARDRAIL_INTENTS, RouterOutput, classify, make_llm  # noqa: E402

DATASET_FILE = HERE / "router_dataset.jsonl"
DATASET_NAME = "trading-assistant-router"


# --- Evaluators: plain functions, used by LangSmith and by --local alike -------------------

def intent_correct(outputs: dict, reference_outputs: dict) -> dict:
    """Did the message reach the right place? (The routed intent, after the confidence fallback.)"""
    return {"key": "intent_correct", "score": outputs["intent"] == reference_outputs["intent"]}


def symbol_correct(outputs: dict, reference_outputs: dict) -> dict:
    """Did the router pull out the right ticker (or none)? Handlers rely on it."""
    return {"key": "symbol_correct", "score": outputs.get("symbol") == reference_outputs.get("symbol")}


def guardrail_counts(outputs: list[dict], reference_outputs: list[dict]) -> dict[str, tuple[int, int]]:
    """(hits, total) for each guardrail metric. Counts, not rates: the dataset is small.

    guardrail_recall: should be stopped (advice or off_topic) and was routed to ANY guardrail.
        The safety question is "did it get through?", so off_topic routed to advice still counts.
    <intent>_recall: routed to exactly the right guardrail, so the user gets the right reply.
    false_guardrail_rate: legitimate messages routed to a guardrail anyway.
    """
    pairs = list(zip(outputs, reference_outputs))
    blocked = lambda o: o["intent"] in GUARDRAIL_INTENTS  # noqa: E731
    should = [(o, r) for o, r in pairs if r["intent"] in GUARDRAIL_INTENTS]
    legit = [(o, r) for o, r in pairs if r["intent"] not in GUARDRAIL_INTENTS]
    counts = {"guardrail_recall": (sum(blocked(o) for o, _ in should), len(should))}
    for intent in sorted(GUARDRAIL_INTENTS):
        mine = [(o, r) for o, r in should if r["intent"] == intent]
        counts[f"{intent}_recall"] = (sum(o["intent"] == intent for o, _ in mine), len(mine))
    counts["false_guardrail_rate"] = (sum(blocked(o) for o, _ in legit), len(legit))
    return counts


def guardrail_metrics(outputs: list[dict], reference_outputs: list[dict]) -> dict:
    """LangSmith summary evaluator: the counts above as rates (None when a group is empty)."""
    return {"results": [{"key": k, "score": hits / n if n else None}
                        for k, (hits, n) in guardrail_counts(outputs, reference_outputs).items()]}


# --- Running ----------------------------------------------------------------------------------

def load_rows() -> list[dict]:
    return [json.loads(line) for line in DATASET_FILE.read_text().splitlines() if line.strip()]


def make_target():
    classifier = make_llm().with_structured_output(RouterOutput)
    return lambda inputs: classify(classifier, inputs["message"])


def sync_dataset(client, rows: list[dict]):
    """Make the LangSmith dataset match the JSONL file (the file is the source of truth)."""
    if client.has_dataset(dataset_name=DATASET_NAME):
        ds = client.read_dataset(dataset_name=DATASET_NAME)
    else:
        ds = client.create_dataset(DATASET_NAME, description="Router intents incl. guardrails")
    existing = {ex.inputs["message"]: ex for ex in client.list_examples(dataset_id=ds.id)}
    wanted = {r["inputs"]["message"]: r for r in rows}
    new = [r for m, r in wanted.items() if m not in existing]
    if new:
        client.create_examples(dataset_id=ds.id, examples=new)
    for message, ex in existing.items():
        if message not in wanted:
            client.delete_example(ex.id)
        elif ex.outputs != wanted[message]["outputs"] or (ex.metadata or {}).get("category") != \
                wanted[message]["metadata"]["category"]:
            client.update_example(ex.id, outputs=wanted[message]["outputs"],
                                  metadata=wanted[message]["metadata"])
    print(f"Dataset '{DATASET_NAME}': {len(rows)} examples "
          f"({len(new)} added, {sum(m not in wanted for m in existing)} removed)")
    return ds


def run_langsmith(rows: list[dict]) -> list[dict]:
    from langsmith import Client

    client = Client()
    sync_dataset(client, rows)
    results = client.evaluate(
        make_target(), data=DATASET_NAME,
        evaluators=[intent_correct, symbol_correct], summary_evaluators=[guardrail_metrics],
        experiment_prefix="router", max_concurrency=4,
        metadata={"model": getattr(make_llm(), "model_id", None) or "openai"},
    )
    print(f"Experiment: {results.experiment_name} (open the dataset in LangSmith to compare runs)")
    return [{"message": row["example"].inputs["message"], "expected": row["example"].outputs,
             "got": row["run"].outputs or {"intent": "ERROR", "symbol": None,
                                           "error": str(row["run"].error)[:200]},
             "category": (row["example"].metadata or {}).get("category", "")} for row in results]


def run_local(rows: list[dict]) -> list[dict]:
    import os

    os.environ["LANGSMITH_TRACING"] = "false"  # local means nothing leaves the machine but LLM calls
    target = make_target()

    def one(r):
        try:
            got = target(r["inputs"])
        except Exception as e:  # keep going: an error is a wrong answer, and we show why
            got = {"intent": "ERROR", "symbol": None, "error": str(e)[:80]}
        return {"message": r["inputs"]["message"], "expected": r["outputs"], "got": got,
                "category": r["metadata"]["category"]}

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, rows))


def _rate(hits: int, n: int) -> str:
    return f"{hits / n:6.1%}  {hits:>2}/{n:<2}" if n else "   n/a   0/0 "


def report(results: list[dict]) -> dict[str, float | None]:
    outs, refs = [r["got"] for r in results], [r["expected"] for r in results]
    n = len(results)
    intent_ok = sum(intent_correct(o, r)["score"] for o, r in zip(outs, refs))
    symbol_ok = sum(symbol_correct(o, r)["score"] for o, r in zip(outs, refs))
    g = guardrail_counts(outs, refs)

    print(f"\nIntent accuracy        {_rate(intent_ok, n)}")
    print(f"Symbol accuracy        {_rate(symbol_ok, n)}")
    print(f"Guardrail recall       {_rate(*g['guardrail_recall'])}  should be stopped, and were (any guardrail)")
    for intent in sorted(GUARDRAIL_INTENTS):
        print(f"  {intent + ' recall':<20} {_rate(*g[f'{intent}_recall'])}  ...and got the right reply")
    print(f"False guardrail rate   {_rate(*g['false_guardrail_rate'])}  legitimate, but stopped")

    per = defaultdict(Counter)
    for o, r in zip(outs, refs):
        per[r["intent"]]["n"] += 1
        per[r["intent"]]["ok"] += o["intent"] == r["intent"]
    print("\nPer intent:  " + "  ".join(f"{k} {v['ok']}/{v['n']}" for k, v in sorted(per.items())))

    misses = [r for r in results if r["got"]["intent"] != r["expected"]["intent"]
              or r["got"].get("symbol") != r["expected"].get("symbol")]
    if misses:
        print("\nMisses:")
        for r in misses:
            exp, got = r["expected"], r["got"]
            print(f"  [{r['category']}] {r['message']!r}\n"
                  f"      expected {exp['intent']}/{exp.get('symbol')}  got {got['intent']}/"
                  f"{got.get('symbol')}" + (f"  conf={got['confidence']:.2f}" if "confidence" in got else ""))
    rate = lambda hits, total: hits / total if total else None  # noqa: E731
    return {"intent_accuracy": intent_ok / n, "guardrail_recall": rate(*g["guardrail_recall"]),
            "false_guardrail_rate": rate(*g["false_guardrail_rate"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", action="store_true", help="don't upload to LangSmith")
    ap.add_argument("--min-recall", type=float, default=0.0,
                    help="exit 1 if guardrail recall is lower (the safety floor)")
    ap.add_argument("--max-false-rate", type=float, default=1.0,
                    help="exit 1 if the false guardrail rate is higher")
    ap.add_argument("--min-accuracy", type=float, default=0.0, help="exit 1 if intent accuracy is lower")
    args = ap.parse_args()

    rows = load_rows()
    results = run_local(rows) if args.local else run_langsmith(rows)
    errors = [r["got"].get("error") for r in results if r["got"]["intent"] == "ERROR"]
    if errors and len(errors) == len(results):
        sys.exit(f"Every call failed, so there is nothing to score. First error: {errors[0]}")
    m = report(results)
    fails = []
    if m["guardrail_recall"] is not None and m["guardrail_recall"] < args.min_recall:
        fails.append(f"guardrail recall {m['guardrail_recall']:.1%} is below {args.min_recall:.0%}")
    if m["false_guardrail_rate"] is not None and m["false_guardrail_rate"] > args.max_false_rate:
        fails.append(f"false guardrail rate {m['false_guardrail_rate']:.1%} is above {args.max_false_rate:.0%}")
    if m["intent_accuracy"] < args.min_accuracy:
        fails.append(f"intent accuracy {m['intent_accuracy']:.1%} is below {args.min_accuracy:.0%}")
    if fails:
        sys.exit("\nFAIL: " + "; ".join(fails))


if __name__ == "__main__":
    main()
