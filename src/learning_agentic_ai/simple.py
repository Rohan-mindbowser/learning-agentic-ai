"""Simplest possible example: send a query, get a response.

Run with:
    uv run simple                 # uses the default query
    uv run simple "your question" # pass your own query
"""

import sys

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def main() -> None:
    # Use a command-line argument as the query, or fall back to a default.
    query = sys.argv[1] if len(sys.argv) > 1 else "What is agentic AI?"

    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    response = llm.invoke(query)

    print(f"Query:    {query}\n")
    print(f"Response: {response.content}")


if __name__ == "__main__":
    main()
