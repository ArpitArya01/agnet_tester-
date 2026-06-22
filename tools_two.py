
import os
import asyncio
from typing import Any

import openai
from dotenv import load_dotenv
from pydantic import BaseModel

from agents import (
    Agent,
    Runner,
    FunctionTool,
    RunContextWrapper,
    set_default_openai_client,
    set_default_openai_api,
    set_tracing_disabled,
)

# ---------------------------------------------------------------------
# 1. OpenRouter client setup (same every time)
# ---------------------------------------------------------------------

load_dotenv()
set_tracing_disabled(disabled=True)

client = openai.AsyncOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
)
set_default_openai_client(client)
set_default_openai_api("chat_completions")


# ---------------------------------------------------------------------
# 2. Schema -- what the model must send to call this tool
# ---------------------------------------------------------------------

class BmiArgs(BaseModel):
    weight_kg: float
    height_cm: float


# ---------------------------------------------------------------------
# 3. Purpose: the real logic -- plain Python, testable on its own,
#    no SDK types involved. Computes BMI and labels it with a category.
# ---------------------------------------------------------------------

def calculate_bmi(weight_kg: float, height_cm: float) -> str:
    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)

    if bmi < 18.5:
        category = "underweight"
    elif bmi < 25:
        category = "normal weight"
    elif bmi < 30:
        category = "overweight"
    else:
        category = "obese"

    return f"BMI is {bmi:.1f}, which is classified as {category}."


# ---------------------------------------------------------------------
# 4. Purpose: the adapter the SDK actually calls. Validates the raw
#    JSON string from the model, then delegates to calculate_bmi above.
#    This shape (validate -> delegate) is identical across every tool.
# ---------------------------------------------------------------------

async def run_bmi_tool(ctx: RunContextWrapper[Any], args: str) -> str:
    parsed = BmiArgs.model_validate_json(args)
    return calculate_bmi(parsed.weight_kg, parsed.height_cm)


# ---------------------------------------------------------------------
# 5. Assemble the FunctionTool
# ---------------------------------------------------------------------

bmi_tool = FunctionTool(
    name="calculate_bmi",
    description="Calculates BMI from weight (kg) and height (cm), with a category label",
    params_json_schema=BmiArgs.model_json_schema(),
    on_invoke_tool=run_bmi_tool,
)


# ---------------------------------------------------------------------
# 6. Agent + Runner
# ---------------------------------------------------------------------

agent = Agent(
    name="Health Assistant",
    instructions="When given weight and height, call calculate_bmi to get the result.",
    tools=[bmi_tool],
    model="openai/gpt-4o-mini",
)


# Purpose: entry point that actually sends a message and runs the
# agent loop (model -> tool call -> model -> final answer).
async def main():
    result = await Runner.run(
        agent,
        input="I weigh 70 kg and I'm 175 cm tall. What's my BMI?",
    )
    print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())