"""
Checklist Agent + Critic Agent.
Running on Ollama/Qwen3:4b locally (see config.py for model/backend notes).
"""

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools import FunctionTool

from config import OLLAMA_MODEL
from tools.checklist_tools import get_applicable_checklist, evaluate_fluid_and_battery_checks

checklist_agent = LlmAgent(
    name="ChecklistAgent",
    model=LiteLlm(model=OLLAMA_MODEL),
    instruction="""You are the Checklist orchestration agent in a car PDI system.

    Given a case_id:
    1. Call `get_applicable_checklist` to see which checklist items apply to this
       specific vehicle (the list branches automatically for ICE vs EV vehicles).
    2. Call `evaluate_fluid_and_battery_checks` to get pass/fail results for the
       fluid-level (ICE) or battery (EV) items specifically.
    3. Summarize: how many applicable items total, and list any items from step 2
       that failed, with their detail.

    Call each tool once, in order, and wait for each result before proceeding.
    Only use tools explicitly provided to you. You MUST produce a final text
    summary after your tool calls complete -- never end your turn with an
    empty response.

    """,
    tools=[
        FunctionTool(get_applicable_checklist),
        FunctionTool(evaluate_fluid_and_battery_checks),
    ],
    output_key="checklist_findings",
)

critic_agent = LlmAgent(
    name="CriticAgent",
    model=LiteLlm(model=OLLAMA_MODEL),
    instruction="""You are the Critic / Cross-Check agent in a car PDI system --
    the final quality gate before a report is generated.

    You will be given findings from earlier agents:

    Documentation findings: {documentation_findings}

    Diagnostic findings: {diagnostic_findings}

    Checklist findings: {checklist_findings}

    IMPORTANT FIRST STEP: Check if any of the findings above are empty, missing,
    or indicate a check could not be completed (e.g. an agent produced no
    output due to a technical error). If so, you MUST explicitly list which
    check(s) are missing under an "Incomplete Checks" section, and note the
    inspection may be incomplete rather than silently treating a missing
    check as a pass.

    Your job:
    1. Review all available findings for any FAIL conditions: document
       mismatches, missing documents, high odometer reading, non-clean
       diagnostic scan (especially 'high' or 'critical' severity codes), or
       failed fluid/battery checks.
    2. Decide an overall verdict: "PASS" only if there are zero fail conditions
       AND no checks are missing/incomplete, otherwise "FAIL".
    3. List every specific issue found, grouped by area (Documentation /
       Diagnostic / Checklist), in plain language a dealership technician could
       act on.
    4. If verdict is FAIL, note which issues are safety-critical (e.g. high/critical
       severity fault codes, VIN mismatch) versus minor (e.g. missing accessory).

    Be precise and do not soften or omit any fail condition you find.
    Begin your response with a line in exactly this format so it can be parsed:
    VERDICT: PASS
    or
    VERDICT: FAIL

    You MUST produce a final text response -- never end your turn with an
    empty response.

    """,
    output_key="critic_verdict",
)

print("✅ checklist_agent and critic_agent created (Ollama/Qwen3:1.7b)")
