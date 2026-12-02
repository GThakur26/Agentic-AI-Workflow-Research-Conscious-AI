"""Post-bump smoke test for CVE-2025-68664 (LangChain lc-key serialization injection).

Run with:  python tests/test_langchain_cve_smoke.py
Exits non-zero on failure. No network calls and no API keys required.
"""
import sys
import traceback

FAILURES = []


def check(name, fn):
    try:
        detail = fn()
        print(f"PASS  {name}" + (f"  [{detail}]" if detail else ""))
    except Exception:
        FAILURES.append(name)
        print(f"FAIL  {name}")
        traceback.print_exc()


def test_imports():
    """Every LangChain symbol this repo actually imports must still exist."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from langchain_core.output_parsers.list import CommaSeparatedListOutputParser
    from langchain_anthropic import ChatAnthropic
    from langchain_ollama import ChatOllama
    from langchain_ollama.llms import OllamaLLM
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages

    assert all([ChatPromptTemplate, AIMessage, HumanMessage, SystemMessage,
                CommaSeparatedListOutputParser, ChatAnthropic, ChatOllama,
                OllamaLLM, StateGraph, START, END, add_messages])
    import langchain_core
    return f"langchain-core {langchain_core.__version__}"


def test_prompt_and_parser():
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers.list import CommaSeparatedListOutputParser

    parser = CommaSeparatedListOutputParser()
    prompt = ChatPromptTemplate.from_messages(
        [("system", "Reply with items."), ("human", "{instruction}")]
    )
    rendered = prompt.invoke({"instruction": "list two fruits"}).to_messages()
    assert len(rendered) == 2
    parsed = parser.invoke("apple, banana")
    assert parsed == ["apple", "banana"], parsed
    return f"{len(rendered)} messages -> {parsed}"


def test_langgraph_roundtrip():
    """The repo's StateGraph + add_messages pattern still compiles and runs."""
    from typing import Annotated, TypedDict
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.message import add_messages
    from langchain_core.messages import HumanMessage

    class S(TypedDict):
        messages: Annotated[list, add_messages]
        day: int

    def bump(state):
        return {"day": state["day"] + 1}

    g = StateGraph(S)
    g.add_node("bump", bump)
    g.add_edge(START, "bump")
    g.add_edge("bump", END)
    out = g.compile().invoke(
        {"messages": [HumanMessage(content="hi")], "day": 0}
    )
    assert out["day"] == 1, out
    assert out["messages"][0].content == "hi"
    return f"day={out['day']}, {len(out['messages'])} message(s)"


def test_cve_2025_68664_serialization():
    """A user dict containing an 'lc' key must round-trip as plain data.

    Before the fix, dumps()/dumpd() left the 'lc' key unescaped, so on
    loads() the payload was re-interpreted as a LangChain object.
    """
    from langchain_core.load import dumps, loads

    hostile = {
        "user_field": {"lc": 1, "type": "not_implemented", "id": ["os", "system"]}
    }
    serialized = dumps(hostile)
    restored = loads(serialized, allowed_objects="all", secrets_map={})
    assert isinstance(restored, dict), f"expected dict, got {type(restored)}"
    assert isinstance(restored.get("user_field"), dict), (
        "lc-keyed user data was re-hydrated into an object -> still vulnerable: "
        f"{type(restored.get('user_field'))}"
    )
    assert restored == hostile, f"round-trip mismatch: {restored!r}"
    return "lc-key payload stayed inert plain data"


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]}")
    check("imports used by the repo", test_imports)
    check("ChatPromptTemplate + list output parser", test_prompt_and_parser)
    check("langgraph StateGraph + add_messages", test_langgraph_roundtrip)
    check("CVE-2025-68664 lc-key serialization", test_cve_2025_68664_serialization)
    print()
    if FAILURES:
        print(f"RESULT: FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("RESULT: ALL SMOKE CHECKS PASSED")
