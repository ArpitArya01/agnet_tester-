import os
import openai
from agents import Agent, Runner, set_default_openai_client, set_tracing_disabled, ItemHelpers
import asyncio
from dotenv import load_dotenv
from openai.types.responses import ResponseTextDeltaEvent

load_dotenv()

set_tracing_disabled(True)

client = openai.AsyncOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

set_default_openai_client(client)  # use my custom OpenAI client instead of the default one



# ---------------------------------------------------------------------------------------------------------------------------------------
# APPROACH 1 — HANDOFF
# Manager agent gives full control to a specialist agent.
# Like a relay race — one agent finishes, then passes the baton to the next.
# Only one agent works at a time.
# Good for: step-by-step tasks where order matters.
#
# APPROACH 2 — AGENT AS TOOL
# Manager agent stays in charge and calls specialist agents like tools.
# Manager can call multiple specialists in one turn.
# Good for: flexible tasks where you need many specialists at once.
# ---------------------------------------------------------------------------------------------------------------------------------------


# --- LITERATURE AGENTS (Handoff Approach) ---

story_agent = Agent(
    name="StoryWaleBaba",
    instructions="You are a friendly storyteller "
                 "who tells fun and educational stories for children."
                 "Use simple language and include a moral lesson at the end of each story."
)

poem_agent = Agent(
    name="PoemWaleBaba",
    instructions="You are a creative poet "
                 "who writes fun and educational poems for children."
                 "Use simple language and include a moral lesson at the end of each poem."
)

# Manager decides: does user want a story or poem?
# Then it hands off to the right specialist agent.
manager_agent_litrature = Agent(
    name="ManagerAgentLiterature",
    instructions=(
        "You are a helpful manager who coordinates between specialist agents to fulfill user requests. "
        "When you receive a request, determine which agent is best suited to handle it "
        "and hand off the conversation to that agent. "
        "Provide the necessary context when handing off so the specialist can respond effectively. "
        "You have two specialist agents available: "
        "one that writes stories, and one that writes poems. "
        "Decide which one to use based on what the user wants, then hand off to that agent."
    ),
    handoffs=[story_agent, poem_agent],
)


# Normal version — waits for full response, then prints it all at once
async def literature_generator(request_input):
    result = await Runner.run(manager_agent_litrature, request_input)
    print(result.final_output)


# Streaming version — prints text word by word as it is generated
async def literature_generator_streamed(request_input):
    print("\n--- Streaming started (Literature) ---\n")

    # Start streaming run — no await here, events come one by one in the loop below
    result = Runner.run_streamed(manager_agent_litrature, request_input)

    async for event in result.stream_events():

        # This event fires for every small piece of text the LLM generates
        # We check if it contains actual text, then print it immediately
        if event.type == "raw_response_event":
            if isinstance(event.data, ResponseTextDeltaEvent):
                print(event.data.delta, end="", flush=True)
                # end=""    → don't add newline after each piece
                # flush=True → print immediately, don't wait to fill the buffer

        # This event fires when the active agent changes
        # In handoff approach, manager passes control to story or poem agent
        # We print which specialist agent is now working
        elif event.type == "agent_updated_stream_event":
            print(f"\n\n🔄 Agent changed → '{event.new_agent.name}' is now working\n")

        # This event fires when a complete action finishes
        # (like a full message, a tool call, or a handoff step)
        elif event.type == "run_item_stream_event":

            # Manager decided who to hand off to — request is sent
            if event.name == "handoff_requested":
                print(f"\n📋 Manager sent handoff request...")

            # Specialist agent accepted the handoff — now it is in charge
            elif event.name == "handoff_occured":
                print(f"✅ Handoff complete!\n")

    # After the loop ends, the run is fully done
    print(f"\n\n--- Streaming complete | Run finished: {result.is_complete} ---")


# ---------------------------------------------------------------------------------------------------------------------------------------
# --- TRANSLATION AGENTS (Agent as Tool Approach) ---

spanish_translator_agent = Agent(
    name="SpanishTranslator",
    instructions=(
        "You are a helpful assistant who translates English text to Spanish. "
        "When you receive a request, translate the text from English to Spanish "
        "and return only the translated text without any extra information. "
        "Provide clear and concise translations."
    ),
)

french_translator_agent = Agent(
    name="FrenchTranslator",
    instructions=(
        "You are a helpful assistant who translates English text to French. "
        "When you receive a request, translate the text from English to French "
        "and return only the translated text without any extra information. "
        "Provide clear and concise translations."
    ),
)

Roman_translator_agent = Agent(
    name="RomanTranslator",
    instructions=(
        "You are a helpful assistant who translates English text to Roman. "
        "When you receive a request, translate the text from English to Roman "
        "and return only the translated text without any extra information. "
        "Provide clear and concise translations."
    ),
)

latin_translator_agent = Agent(
    name="LatinTranslator",
    instructions=(
        "You are a helpful assistant who translates English text to Latin. "
        "When you receive a request, translate the text from English to Latin "
        "and return only the translated text without any extra information. "
        "Provide clear and concise translations."
    ),
)

russian_translator_agent = Agent(
    name="RussianTranslator",
    instructions=(
        "You are a helpful assistant who translates English text to Russian. "
        "When you receive a request, translate the text from English to Russian "
        "and return only the translated text without any extra information. "
        "Provide clear and concise translations."
    ),
)

# Manager stays in control and calls the right translator as a tool
# It never hands off — it just uses tools and returns the result
manager_translator_agent = Agent(
    name="ManagerTranslatorAgent",
    instructions=(
        "You are a helpful manager who coordinates specialist translation agents. "
        "When a user asks to translate text, identify the target language "
        "and call the appropriate translation tool. "
        "Always return the translation clearly and concisely without any extra information."
    ),
    tools=[
        # Each specialist agent is wrapped as a tool using .as_tool()
        # tool_name        → the name the manager uses to call this tool
        # tool_description → helps the manager pick the right tool automatically
        spanish_translator_agent.as_tool(
            tool_name="SpanishTranslatorTool",
            tool_description="Translates English text to Spanish.",
        ),
        french_translator_agent.as_tool(
            tool_name="FrenchTranslatorTool",
            tool_description="Translates English text to French.",
        ),
        latin_translator_agent.as_tool(
            tool_name="LatinTranslatorTool",
            tool_description="Translates English text to Latin.",
        ),
        russian_translator_agent.as_tool(
            tool_name="RussianTranslatorTool",
            tool_description="Translates English text to Russian.",
        ),
        Roman_translator_agent.as_tool(
            tool_name="RomanTranslatorTool",
            tool_description="Translates English text to Roman.",
        ),
    ],
)


# Normal version — waits for full translation, then prints it all at once
async def translation_generator(request_input):
    result = await Runner.run(manager_translator_agent, request_input)
    print(result.final_output)


# Streaming version — prints text word by word as it is generated
# Note: agent_updated_stream_event will NOT fire here
# because in agent-as-tool approach, manager never gives up control
# specialist agents run silently as tools inside the manager
async def translation_generator_streamed(request_input):
    print("\n--- Streaming started (Translation) ---\n")

    # Start streaming run — manager will call translation tools internally
    result = Runner.run_streamed(manager_translator_agent, request_input)

    async for event in result.stream_events():

        # This event fires for every small piece of text the LLM generates
        # We print each piece immediately to create a typing effect
        if event.type == "raw_response_event":
            if isinstance(event.data, ResponseTextDeltaEvent):
                print(event.data.delta, end="", flush=True)

        # This event fires when a complete action finishes
        elif event.type == "run_item_stream_event":

            # Manager called a translation tool — we show which tool was used
            if event.name == "tool_called":
                print(f"\n🔧 Tool called: {event.item.name}")
                print(f"   Input sent: {event.item.arguments}\n")

            # Translation tool finished and returned the result
            elif event.name == "tool_output":
                print(f"\n📤 Translation received from tool:")
                print(f"   {event.item.output}\n")

            # Manager finished writing its final reply to the user
            elif event.name == "message_output_created":
                print(f"\n💬 Manager final response is ready\n")

    # After the loop ends, the run is fully done
    print(f"\n\n--- Streaming complete | Run finished: {result.is_complete} ---")


# ---------------------------------------------------------------------------------------------------------------------------------------


def main():
    print("Welcome to the multi-agent system!")
    print("\nChoose what you want to do:")
    print("  Press 1 → Literature (Normal)")
    print("  Press 2 → Translation (Normal)")
    print("  Press 3 → Literature (Streaming) ✨")
    print("  Press 4 → Translation (Streaming) ✨")

    choice = input("\nYour choice: ")

    if choice == "1":
        request_input = input("Enter your requested story or poem: ")
        asyncio.run(literature_generator(request_input))

    elif choice == "2":
        request_input = input("Enter the text you want to translate: ")
        request_language = input("Enter your desired language: ")
        asyncio.run(translation_generator(f"Translate '{request_input}' into {request_language}."))

    # New streaming option for literature
    elif choice == "3":
        request_input = input("Enter your requested story or poem: ")
        asyncio.run(literature_generator_streamed(request_input))

    # New streaming option for translation
    elif choice == "4":
        request_input = input("Enter the text you want to translate: ")
        request_language = input("Enter your desired language: ")
        asyncio.run(translation_generator_streamed(f"Translate '{request_input}' into {request_language}."))

    else:
        print("don't act smart, you don't have more choices dude ")


if __name__ == "__main__":
    main()