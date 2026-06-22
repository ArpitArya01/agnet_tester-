import openai
import uvicorn
import os
 
from agents import Agent, Runner, set_default_openai_client, WebSearchTool, ImageGenerationTool, set_tracing_disabled 
import asyncio
from dotenv import load_dotenv


from agents import enable_verbose_stdout_logging, set_tracing_disabled

enable_verbose_stdout_logging()
set_tracing_disabled(disabled=True)

load_dotenv()

# ------------------------------------------------------------------
# If you have an OpenAI API key, you can use it directly:
#
# set_default_openai_key("sk-...")
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# If you want to use a different OpenAI-compatible provider
# (such as OpenRouter), create a custom client and set it as
# the default client for all Agents SDK operations.
# ------------------------------------------------------------------


client = openai.AsyncOpenAI(
    
    # OpenRouter
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENROUTER_API_KEY")
)

set_default_openai_client(client)


# ------------------------------------------------------------------
# Provider Configuration Options in the OpenAI Agents SDK
#
# The SDK provides multiple ways to configure which model provider
# an agent should use. Choose the approach based on the scope of
# your application.
#
# 1. set_default_openai_client(...)
#    Sets a global default client for the entire application.
#    All agents and Runner executions will use this client unless
#    explicitly overridden.
#
#    Best for:
#    - Using a single provider (e.g., OpenAI, OpenRouter)
#    - Small to medium projects
#    - Centralized configuration
#
# 2. ModelProvider
#    Assigns a custom provider for a specific execution or run.
#    This allows different runs to use different providers without
#    changing the global configuration.
#
#    Best for:
#    - Multi-provider applications
#    - Dynamic provider selection at runtime
#
# 3. Agent(model=...)
#    Configures a model or provider directly on an individual agent.
#    Different agents can use different models depending on their role.
#
#    Best for:
#    - Multi-agent systems
#    - Specialized agents with different capabilities
#
#    Example:
#    - Research Agent -> GPT-5
#    - Coding Agent   -> Claude Sonnet
#    - Vision Agent   -> Gemini Pro
#    Best for:
#    - Advanced routing
#    - Custom provider ecosystems
#    - Provider-specific features and optimizations
#
# In this project, we use set_default_openai_client() with
# OpenRouter, so all agents automatically send requests through
# the OpenRouter endpoint unless configured otherwise.
# ------------------------------------------------------------------

agent1 = Agent(name="StoryWaleBaba",
               instructions="You are a friendly storyteller " \
               "who tells fun and educational stories for children."
               "Use simple language and include a moral lesson at the end of each story."
               )



async def story_generator(req_story):
    # Execute the agent asynchronously.
    # Runner.run() sends the user's prompt to the agent,
    # manages the conversation flow, waits for the model's response,
    # and returns a RunResult object containing the final output
    # and other execution details.
    result = await Runner.run(agent1, req_story)

    # Print the agent's final response.
    # final_output contains the text returned by the agent
    # after all processing is complete.
    print(result.final_output)


def main():
    # Get the user's story request from the terminal.
    req_story = input("Enter your required story: ")

    # Start the asyncio event loop and execute the async function.
    # asyncio.run() creates an event loop, runs story_generator(),
    # waits until it finishes, and then closes the loop.
    asyncio.run(story_generator(req_story))




if __name__ == "__main__":
    main()
   

