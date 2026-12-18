from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent

load_dotenv()

def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    return f"The weather in {city} is sunny"

def main():

    model = init_chat_model("groq:openai/gpt-oss-20b")

    agent = create_agent(
    model=model,  
    tools=[get_weather],
    )

    for token, metadata in agent.stream(
        {"messages": [("user", "Write a 200 word paragraph on AI")]},
        stream_mode="messages",
    ):
        print(token.content, end="", flush=True)
    print()
