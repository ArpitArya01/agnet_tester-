import httpx
import openai
import os
import asyncio

from agents import (
    Agent,
    Runner,
    function_tool,
    set_default_openai_client,
    set_default_openai_api,
    set_tracing_disabled,
    enable_verbose_stdout_logging,
)
from dotenv import load_dotenv

enable_verbose_stdout_logging()
set_tracing_disabled(disabled=True)

load_dotenv()

client = openai.AsyncOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),  # should be "https://openrouter.ai/api/v1"
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

set_default_openai_client(client)
set_default_openai_api("chat_completions")  # most reliable path for tool calling on OpenRouter


@function_tool
async def fetch_weather(city: str) -> str:
    """Get weather for a city."""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return "Weather lookup failed: OPENWEATHER_API_KEY is not set."

    url = "https://api.openweathermap.org/data/2.5/weather"

    async with httpx.AsyncClient() as http_client:
        response = await http_client.get(
            url,
            params={"q": city, "appid": api_key, "units": "metric"},
        )

    data = response.json()

    if response.status_code != 200:
        return f"Weather lookup failed ({response.status_code}): {data.get('message', 'unknown error')}"

    return f"{city}: {data['main']['temp']}°C, {data['weather'][0]['description']}"


agent = Agent(
    name="Mosambhi Weather Agent",
    model="openai/gpt-4o-mini",  # swap for whatever model slug you're actually using on OpenRouter
    instructions="""
    You are a professional weather assistant. This agent ONLY handles
    weather information — that is its entire purpose.

    If the user mentions a city or location in any way, even without
    explicitly saying "weather," assume they want the current weather
    there and call fetch_weather immediately.

    Only ask for clarification if no city or location is mentioned at all.

    After receiving the tool result, explain the weather in a clear,
    friendly, and easy-to-understand manner.
    """,
    tools=[fetch_weather],
)


async def weather(city: str):
    try:
        result = await asyncio.wait_for(Runner.run(agent, city), timeout=30.0)
    except asyncio.TimeoutError:
        print("Error: Agent call timed out after 30 seconds.")
        return
    except Exception as e:
        print("Error running agent:", e)
        return

    print(result.final_output)


def main():
    city = input("Enter the city you want the weather for: ")
    try:
        asyncio.run(weather(city))
    except KeyboardInterrupt:
        print("Aborted by user.")
    except Exception as e:
        print("Unhandled error:", e)


if __name__ == "__main__":
    main()