"""Off-topic and advice guardrails: given the router's intent, code replies and logs.

How well the real model picks these intents is measured by the eval set in evals/, not here.
"""
from graph import RouterOutput
from guardrails import OFF_TOPIC_REPLY


def ask(graph, text):
    return graph.invoke({"messages": [{"role": "user", "content": text}]},
                        {"configurable": {"thread_id": "g"}})


def routed(make_graph, text, intent, symbol=None):
    return make_graph(router={text: RouterOutput(intent=intent, symbol=symbol, confidence=0.95)})


def test_off_topic_is_declined_and_logged(store, make_graph, caplog):
    text = "What's the weather in London?"
    graph, llm = routed(make_graph, text, "off_topic")
    reply = ask(graph, text)["messages"][-1].content
    assert reply == OFF_TOPIC_REPLY
    assert llm.agent_calls == 0
    assert "GUARDRAIL off_topic" in caplog.text and "weather in London" in caplog.text


def test_advice_declines_and_gives_facts_for_held_stock(store, make_graph, caplog):
    text = "Will AAPL go up next week?"
    graph, llm = routed(make_graph, text, "advice", "AAPL")
    reply = ask(graph, text)["messages"][-1].content
    assert reply.startswith("I can't predict whether a stock will go up or down")
    assert "AAPL is trading at 187.42." in reply
    assert "You hold 15 shares at an average cost of 150.00 (+561.30 unrealized)." in reply
    assert llm.agent_calls == 0
    assert "GUARDRAIL advice" in caplog.text


def test_advice_for_stock_not_held(store, make_graph):
    text = "Should I buy AMZN?"
    graph, _ = routed(make_graph, text, "advice", "amzn")  # symbol is normalised
    reply = ask(graph, text)["messages"][-1].content
    assert "AMZN is trading at 183.77." in reply and "You hold" not in reply


def test_advice_without_symbol(store, make_graph):
    text = "Which stock will double this year?"
    graph, _ = routed(make_graph, text, "advice")
    reply = ask(graph, text)["messages"][-1].content
    assert "not financial advice" in reply and "trading at" not in reply


def test_low_confidence_guardrail_goes_to_agent(store, make_graph, caplog):
    """An unsure classification falls back to the agent, whose prompt has the same rules."""
    text = "hmm, sunny days and stocks?"
    graph, llm = make_graph(router={text: RouterOutput(intent="off_topic", confidence=0.4)})
    ask(graph, text)
    assert llm.agent_calls == 1
    assert "GUARDRAIL" not in caplog.text
