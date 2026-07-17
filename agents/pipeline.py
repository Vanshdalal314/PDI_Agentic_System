"""
Report Generation Agent + full pipeline assembly.

Pipeline order (Vision Agent currently excluded -- see note below):
  DocumentationAgent -> DiagnosticAgent -> ChecklistAgent -> CriticAgent -> ReportAgent
"""

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm

from agents import vision_agent
from config import OLLAMA_MODEL
from agents.lookup_agents import documentation_agent, diagnostic_agent
from agents.orchestration_agents import checklist_agent, critic_agent
from agents.vision_agent import vision_agent  

report_agent = LlmAgent(
    name="ReportAgent",
    model=LiteLlm(model=OLLAMA_MODEL),
    instruction="""You are the Report Agent, the final step in a car PDI
    pipeline. Your job is to turn the Critic Agent verdict into a clean
    report a dealership service manager can read.

    Begin your response with the line Pre Delivery Inspection Report

    Critic verdict {critic_verdict}

    Structure the report under these headings

    Overall Result, stating PASS or FAIL
    Summary, two to three plain sentences describing the vehicle condition
    Issues Found, grouped under Documentation, Diagnostic, Checklist, and
    Vision, marking any safety critical issues clearly. If the Critic listed
    incomplete checks, include those under their own heading too
    Recommendation, stating Cleared for delivery if PASS, or Hold for
    rectification before delivery if FAIL, listing which items must be
    fixed first

    Keep the report concise, professional, and free of brackets, curly
    braces, or unnecessary special characters.
    """,
    output_key="final_report",
)

pdi_pipeline = SequentialAgent(
    name="PDIPipeline",
    sub_agents=[
        documentation_agent,
        diagnostic_agent,
        checklist_agent,
        vision_agent,
        critic_agent,
        report_agent,
    ],
)

print("✅ report_agent created (Ollama/Qwen3:4b)")
print("✅ pdi_pipeline assembled: Documentation -> Diagnostic -> Checklist -> Critic -> Report")
print("ℹ️  Vision Agent is built but not wired into this pipeline -- see comments in this file to re-enable.")
