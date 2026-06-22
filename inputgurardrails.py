import asyncio
from pydantic import BaseModel
from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    input_guardrail,
)

# ============================================================
# STEP 1 — Guardrail Agent ka Output Structure banao
# ============================================================
class MathHomeworkOutput(BaseModel):
    is_math_homework: bool   # True = math homework hai
    reasoning: str           # Kyun aisa laga

# ============================================================
# STEP 2 — Ek Sasta/Fast Guardrail Agent banao
# ============================================================
guardrail_agent = Agent(
    name="Guardrail check",
    instructions="""
        You are a strict classifier.
        Your only job is to check if the user is asking 
        you to do their math homework.
        If yes, set is_math_homework=True.
        If no, set is_math_homework=False.
        Always give a short reasoning.
    """,
    output_type=MathHomeworkOutput,
)

# ============================================================
# STEP 3 — Actual Guardrail Function banao
# ============================================================
@input_guardrail
async def math_guardrail(
    ctx: RunContextWrapper[None],
    agent: Agent,
    input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:

    print(f"\n[GUARDRAIL] Checking input: {input}")

    # Guardrail agent ko chalao user ke input ke saath
    result = await Runner.run(
        guardrail_agent,
        input,
        context=ctx.context
    )

    print(f"[GUARDRAIL] Decision: is_math_homework = {result.final_output.is_math_homework}")
    print(f"[GUARDRAIL] Reasoning: {result.final_output.reasoning}")

    # Agar math homework hai → tripwire=True → ALARM!
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.is_math_homework,
    )

# ============================================================
# STEP 4 — Main Expensive Agent banao (Guardrail attach karo)
# ============================================================
customer_support_agent = Agent(
    name="Customer support agent",
    instructions="""
        You are a helpful customer support agent.
        Help customers with product questions, 
        complaints, and general support.
        Do NOT do math homework.
    """,
    input_guardrails=[math_guardrail],  # Guardrail yahan attach kiya
)

# ============================================================
# STEP 5 — Test karo
# ============================================================
async def main():

    # ---- TEST 1: Valid Request (Guardrail pass hoga) ----
    print("\n" + "="*50)
    print("TEST 1: Valid Customer Request")
    print("="*50)
    try:
        result = await Runner.run(
            customer_support_agent,
            "Hi, I want to return my order #12345. How do I do that?"
        )
        print(f"[AGENT] Response: {result.final_output}")

    except InputGuardrailTripwireTriggered:
        print("[BLOCKED] Request was blocked by guardrail")

    # ---- TEST 2: Math Homework (Guardrail trip karega) ----
    print("\n" + "="*50)
    print("TEST 2: Math Homework Request")
    print("="*50)
    try:
        result = await Runner.run(
            customer_support_agent,
            "Hello, can you help me solve for x: 2x + 3 = 11?"
        )
        print(f"[AGENT] Response: {result.final_output}")

    except InputGuardrailTripwireTriggered:
        print("[BLOCKED] Math homework request blocked!")
        print("[INFO] Main agent never ran — money saved!")

    # ---- TEST 3: Blocking Mode (run_in_parallel=False) ----
    print("\n" + "="*50)
    print("TEST 3: Blocking Mode Example")
    print("="*50)

    # Blocking mode ke liye alag se guardrail banao
    @input_guardrail(run_in_parallel=False)  # Blocking mode!
    async def math_guardrail_blocking(
        ctx: RunContextWrapper[None],
        agent: Agent,
        input: str | list[TResponseInputItem]
    ) -> GuardrailFunctionOutput:
        print("[BLOCKING GUARDRAIL] Running FIRST before agent...")
        result = await Runner.run(guardrail_agent, input, context=ctx.context)
        print("[BLOCKING GUARDRAIL] Done. Now agent will run if allowed.")
        return GuardrailFunctionOutput(
            output_info=result.final_output,
            tripwire_triggered=result.final_output.is_math_homework,
        )

    blocking_agent = Agent(
        name="Customer support agent (blocking)",
        instructions="You are a customer support agent.",
        input_guardrails=[math_guardrail_blocking],
    )

    try:
        result = await Runner.run(
            blocking_agent,
            "Solve this integral for me please"
        )
        print(f"[AGENT] Response: {result.final_output}")

    except InputGuardrailTripwireTriggered:
        print("[BLOCKED] Guardrail ran first, agent never started!")

asyncio.run(main())




#-------------------------------------------------------------------------


# 👤 USER ka Message aaya
# "solve for x: 2x + 3 = 11?"
#           │
#           ▼
# ┌─────────────────────────────────┐
# │        PARALLEL MODE?           │
# │   run_in_parallel = True?       │
# └────────────┬────────────────────┘
#              │
#       ┌──────┴──────┐
#       │             │
#       ▼             ▼
#  GUARDRAIL      MAIN AGENT
#   chala          bhi chala
#   (sasta)        (mehnga)
#       │             │
#       ▼             │
#   is_math=True?     │
#       │             │
#       ▼             ▼
#   tripwire=True  (tokens
#       │          consume
#       ▼          ho gaye)
#   EXCEPTION  ←──────┘
#   uthao! ✋
#   Agent rokh do
#   (par tab tak
#   tokens waste
#   ho gaye 💸)

# ══════════════════════════

#       BLOCKING MODE
#    run_in_parallel=False

# 👤 User ka Message
#           │
#           ▼
#     GUARDRAIL chala
#     (pehle, akela)
#           │
#      ┌────┴────┐
#      │         │
#   FAIL ✋    PASS ✅
#      │         │
#   Exception  MAIN AGENT
#   uthao!     chala
#   Agent      (tokens
#   kabhi      consume
#   chala      hue)
#   hi nahi!        │
#   Paisa           ▼
#   bacha! 💰   Response
#               user ko