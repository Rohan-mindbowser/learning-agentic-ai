"""Minimal LangChain + Groq examples for learning agentic AI.

Run with:
    uv run chat          # basic chat invocation
    uv run chat-tools    # tool-calling (the foundation of agents)
"""

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq

load_dotenv()

MODEL = "openai/gpt-oss-20b"


def make_llm(**kwargs) -> ChatGroq:
    """Build a ChatGroq client. Reads GROQ_API_KEY from the environment."""
    return ChatGroq(model=MODEL, temperature=0, **kwargs)


def basic() -> None:
    """Send one message and print the reply."""
    llm = make_llm()
    response = llm.invoke("In two sentences, what is an AI agent?")
    print(response.content)


# --- Tool calling: this is what turns an LLM into an agent ---


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers together."""
    return a * b


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    # Stubbed — a real tool would call a weather API here.
    return f"It's 24°C and sunny in {city}."


def tools() -> None:
    """Let the model decide which tool(s) to call for a question."""
    toolkit = [multiply, get_weather]
    llm = make_llm().bind_tools(toolkit)
    by_name = {t.name: t for t in toolkit}

    question = "What's 23 times 19, and what's the weather in Pune?"
    print(f"User: {question}\n")

    ai_msg = llm.invoke(question)

    if not ai_msg.tool_calls:
        print(ai_msg.content)
        return

    for call in ai_msg.tool_calls:
        result = by_name[call["name"]].invoke(call["args"])
        print(f"→ {call['name']}({call['args']}) = {result}")


if __name__ == "__main__":
    basic()
    print("\n---\n")
    tools()
