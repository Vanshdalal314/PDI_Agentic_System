"""
Documentation Agent + Diagnostic Agent.
Running on Ollama/Qwen3:4b locally (see config.py for model/backend notes).
"""

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools import FunctionTool

from config import OLLAMA_MODEL
from tools.documentation_tools import check_document_match
from tools.diagnostic_tools import get_obd_scan_result

documentation_agent = LlmAgent(
    name="DocumentationAgent",
    model=LiteLlm(model=OLLAMA_MODEL),
    instruction="""
    You are the Documentation & Identification checker in a car PDI system.

    Given a case_id, call the `check_document_match` tool exactly once to check for
    VIN/engine number/variant/color/feature mismatches and missing documents.

    Report back clearly:
    - Any mismatches found (list them)
    - Any missing documents
    - The odometer reading and whether it's flagged as unusually high

    IMPORTANT: Only call tools that are explicitly provided to you. Call ONE tool
    and wait for its result before responding. Do not invent tool names. You
    MUST produce a final text summary after the tool call completes -- never
    end your turn with an empty response.
    """,
    tools=[FunctionTool(check_document_match)],
    output_key="documentation_findings",
)

diagnostic_agent = LlmAgent(
    name="DiagnosticAgent",
    model=LiteLlm(model=OLLAMA_MODEL),
    instruction="""You are the Diagnostic Scan checker in a car PDI system.

    Given a case_id, call the `get_obd_scan_result` tool exactly once to retrieve
    and interpret any stored fault codes.

    Report back clearly:
    - Whether the scan is clean or has fault codes
    - For each fault code: the code, plain-English description, and severity

    IMPORTANT: Only call tools that are explicitly provided to you. Call ONE tool
    and wait for its result before responding. Do not invent tool names. You
    MUST produce a final text summary after the tool call completes -- never
    end your turn with an empty response.
    """,
    tools=[FunctionTool(get_obd_scan_result)],
    output_key="diagnostic_findings",
)

print("✅ documentation_agent and diagnostic_agent created (Ollama/Qwen3:4b)")

