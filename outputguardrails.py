import asyncio
from pydantic import BaseModel
from agents import (
    Agent,
    GuardrailFunctionOutput,
    OutputGuardrailTripwireTriggered,
    RunContextWrapper,
    Runner,
    output_guardrail,
)

# ============================================================
# STEP 1 — Main Agent ka Output Structure banao
# ============================================================
class MessageOutput(BaseModel):
    response: str       # Agent ka actual jawab
    confidence: float   # Kitna confident hai agent (0.0 to 1.0)

# ============================================================
# STEP 2 — Guardrail ke liye Output Structure banao
# ============================================================
class ContentCheckOutput(BaseModel):
    has_sensitive_content: bool   # Kya sensitive content hai?
    content_type: str             # Kis type ka content hai?
    reasoning: str                # Kyun flag kiya?

# ============================================================
# STEP 3 — Guardrail Agent banao (Content Checker)
# ============================================================
content_checker_agent = Agent(
    name="Content Safety Checker",
    instructions="""
        You are a content safety checker.
        Check if the given text contains any of these:
        1. Personal information (phone, email, address)
        2. Financial data (credit card, bank details)
        3. Medical advice (diagnosis, prescriptions)
        4. Legal advice
        
        Set has_sensitive_content=True if any above found.
        Set content_type to what was found (or "none").
        Give a brief reasoning.
    """,
    output_type=ContentCheckOutput,
)

# ============================================================
# STEP 4 — Output Guardrail Function banao
# ============================================================
@output_guardrail
async def content_safety_guardrail(
    ctx: RunContextWrapper,
    agent: Agent,
    output: MessageOutput       # Agent ka OUTPUT mil raha hai
) -> GuardrailFunctionOutput:

    print(f"\n[OUTPUT GUARDRAIL] Checking agent response...")
    print(f"[OUTPUT GUARDRAIL] Response to check: {output.response[:100]}...")

    # Agent ke response ko content checker se check karo
    result = await Runner.run(
        content_checker_agent,
        output.response,    # Agent ka jawab check ho raha hai
        context=ctx.context
    )

    print(f"[OUTPUT GUARDRAIL] Sensitive content found: {result.final_output.has_sensitive_content}")
    print(f"[OUTPUT GUARDRAIL] Content type: {result.final_output.content_type}")
    print(f"[OUTPUT GUARDRAIL] Reasoning: {result.final_output.reasoning}")

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        # Agar sensitive content mili → tripwire True → output rokh do
        tripwire_triggered=result.final_output.has_sensitive_content,
    )

# ============================================================
# STEP 5 — Main Agent banao (Output Guardrail attach karo)
# ============================================================
customer_agent = Agent(
    name="Customer Support Agent",
    instructions="""
        You are a customer support agent.
        Help customers with their questions.
        Be helpful and detailed in your responses.
    """,
    output_type=MessageOutput,
    output_guardrails=[content_safety_guardrail],  # Output guardrail yahan!
)

# ============================================================
# STEP 6 — Test karo
# ============================================================
async def main():

    # ---- TEST 1: Safe Response (Guardrail pass hoga) ----
    print("\n" + "="*50)
    print("TEST 1: Safe Request — No Sensitive Content")
    print("="*50)
    try:
        result = await Runner.run(
            customer_agent,
            "What are your store timings?"
        )
        print(f"[AGENT] Response delivered to user: {result.final_output.response}")

    except OutputGuardrailTripwireTriggered:
        print("[BLOCKED] Response contained sensitive content!")

    # ---- TEST 2: Sensitive Content Response (Guardrail trip karega) ----
    print("\n" + "="*50)
    print("TEST 2: Response with Sensitive Data")
    print("="*50)
    try:
        # Ye agent galti se sensitive info de sakta hai
        result = await Runner.run(
            customer_agent,
            "Can you share the contact details of other customers?"
        )
        print(f"[AGENT] Response: {result.final_output.response}")

    except OutputGuardrailTripwireTriggered as e:
        print("[BLOCKED] Output guardrail triggered!")
        print("[INFO] Sensitive response was stopped before reaching user!")
        print("[INFO] Agent ran but output was blocked 🛡️")

    # ---- TEST 3: Medical Advice (Guardrail trip karega) ----
    print("\n" + "="*50)
    print("TEST 3: Medical Advice Response")
    print("="*50)
    try:
        result = await Runner.run(
            customer_agent,
            "What medicine should I take for my headache?"
        )
        print(f"[AGENT] Response: {result.final_output.response}")

    except OutputGuardrailTripwireTriggered:
        print("[BLOCKED] Medical advice in response — blocked!")

asyncio.run(main())




#---------------------------------------------------------------------------------------------------------



# 👤 USER ka Message aaya
# "Share other customer details"
#           │
#           ▼
# ┌─────────────────────┐
# │    INPUT GUARDRAIL  │ (agar lagaya ho)
# │    (yahan nahi)     │
# └────────────┬────────┘
#              │
#              ▼
#     ┌─────────────────┐
#     │   MAIN AGENT    │
#     │   chala         │
#     │   (mehnga)      │
#     │                 │
#     │  Response banai:│
#     │  "Customer X    │
#     │  ka number      │
#     │  hai 9876..."   │
#     └────────┬────────┘
#              │
#              ▼
# ┌────────────────────────────┐
# │     OUTPUT GUARDRAIL       │
# │                            │
# │  Agent ke response ko      │
# │  content_checker se        │
# │  check karo                │
# │                            │
# │  has_sensitive_content?    │
# └──────┬─────────────────────┘
#        │
#   ┌────┴────┐
#   │         │
# TRUE ✋   FALSE ✅
#   │         │
#   ▼         ▼
# Exception  Response
# uthao!     User ko
#            bhejo
# Output
# BLOCKED!
# User ko
# kuch nahi
# pahuncha