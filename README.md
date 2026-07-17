```markdown
# Agentic AI Car PDI (Pre-Delivery Inspection) System

A multi-agent system that automates the Pre-Delivery Inspection process for
vehicles at a dealership, running fully locally via Ollama + Qwen3.

## Architecture

Six agents run in a deterministic `SequentialAgent` pipeline (not LLM-driven
tool orchestration, by design -- see "Design Decisions" below), all on
**Ollama/Qwen3** (chosen for reliable tool calling on modest hardware,
4GB VRAM):

```
DocumentationAgent -> DiagnosticAgent -> ChecklistAgent -> VisionAgent -> CriticAgent -> ReportAgent
```

| Agent | Backend | Role |
|---|---|---|
| DocumentationAgent | Ollama (Qwen3) | VIN/order/document matching |
| DiagnosticAgent | Ollama (Qwen3) | OBD-II fault code interpretation |
| ChecklistAgent | Ollama (Qwen3) | Applies branching ICE/EV checklist, evaluates fluid/battery checks |
| VisionAgent | Ollama (Qwen3) + local YOLOv11n | Exterior damage detection from inspection photos |
| CriticAgent | Ollama (Qwen3) | Cross-references all four findings, issues PASS/FAIL verdict, flags incomplete checks |
| ReportAgent | Ollama (Qwen3) | Formats final structured report |

### Pipeline flow

```
User: "Run the full PDI process for case_id VEH-002"
        |
        v
(1) DocumentationAgent
    Tool: check_document_match(case_id)
    Reads: vehicles.json
    Checks: VIN match, engine number match, variant/color match,
            ordered vs delivered features, required documents present,
            odometer reading
    Output -> state["documentation_findings"]
        |
        v
(2) DiagnosticAgent
    Tool: get_obd_scan_result(case_id)
    Reads: vehicles.json (fault codes) + obd_codes.json (code -> meaning/severity)
    Checks: Are there any stored fault codes? What do they mean? How severe?
    Output -> state["diagnostic_findings"]
        |
        v
(3) ChecklistAgent
    Tool 1: get_applicable_checklist(case_id)
      Reads: checklist_schema.json + vehicles.json (vehicle_type)
      -> filters the full 9-category checklist down to only items that
         apply (branches ICE vs EV)
    Tool 2: evaluate_fluid_and_battery_checks(case_id)
      Reads: vehicles.json
      -> pass/fail on fluid levels (ICE) or battery SoC (EV)
    Output -> state["checklist_findings"]
        |
        v
(4) VisionAgent
    Tool: analyze_vehicle_images(case_id)
    Reads: data/sample_images/ (via CASE_IMAGE_MAP)
    Job: The YOLOv11n model performs the actual image analysis inside the
         tool -- the agent itself never "sees" the image, it only
         interprets the model's structured detections (damage type,
         confidence, bounding box) and reports them in plain language
    Checks: Visible exterior damage (dents, scratches, panel misalignment)
            against EXT-01 / EXT-02 / EXT-03
    Output -> state["vision_findings"]
        |
        v
(5) CriticAgent
    No tools -- pure reasoning step.
    Reads (via state injection): documentation_findings + diagnostic_findings
         + checklist_findings + vision_findings
    Job: Cross-reference all four, decide overall PASS/FAIL, classify each
         issue as safety-critical vs minor, flag any check that's
         missing/incomplete rather than silently treating it as a pass
    Output -> state["critic_verdict"] (starts with VERDICT X)
        |
        v
(6) ReportAgent
    No tools -- pure formatting step.
    Reads: critic_verdict
    Job: Produce the final structured report a technician would read --
         Overall Result, Summary, Issues Found (grouped by area, including
         Vision), Recommendation
    Output -> state["final_report"] <- shown to the user
```

```python
pdi_pipeline = SequentialAgent(sub_agents=[
    documentation_agent,   # step 1
    diagnostic_agent,      # step 2
    checklist_agent,       # step 3
    vision_agent,          # step 4 -- independent of steps 1-3, needs only case_id
    critic_agent,          # step 5 -- needs steps 1-4's state
    report_agent,          # step 6 -- needs step 5's state
])
```

## Folder Structure

```
pdi_project/
├── data/                     # Checklist schema, synthetic vehicles, OBD codes,
│                              # eval labels, sample_images/ for Vision
├── agents/                   # Agent definitions (lookup, orchestration, vision, pipeline)
├── tools/                    # Pure business-logic functions used as agent tools
├── evaluation/                # Accuracy evaluation harness + results
├── reports/                   # Generated PDI reports land here
├── pdi_agent/                 # Entry point for `adk web`
├── config.py                  # Central model name, paths, API key setup
├── run_pdi.py                 # CLI entry point to run one case
└── requirements.txt
```

## Setup (local / VSCode)

```bash
cd pdi_project
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# .env isn't required for Ollama (no API key needed), but keep it around --
# setup_api_keys() safely no-ops if the file/keys aren't present.
```

**Install and start Ollama:**
```bash
# Download from https://ollama.com, then:
ollama pull qwen3:4b
ollama serve   # skip if it's already running in the background
```

**Vision dependencies** (only needed since VisionAgent is now wired in):
```bash
pip install ultralytics huggingface_hub
```
First run downloads the YOLOv11n damage-detection weights automatically
(one-time, cached locally afterward).

## Running a single case

```bash
python run_pdi.py VEH-002
```

## Running the full evaluation (accuracy across all test cases)

```bash
python -m evaluation.run_evaluation
```

This prints a per-case predicted vs. ground-truth verdict and an overall
accuracy score, and saves full results to `evaluation/results/evaluation_results.json`.

## Test Cases (data/vehicles.json)

Synthetic vehicles (mix of ICE and EV) with injected defects, used both for
demoing the pipeline and for the accuracy evaluation. See
`data/evaluation_labels.json` for the ground-truth verdict on each.

## Vision Agent images (data/sample_images/)

`CASE_IMAGE_MAP` in `tools/vision_tools.py` maps each `case_id` to the photo
filename(s) captured for that inspection. If a case has no images mapped,
VisionAgent reports the visual check as skipped rather than guessing at the
vehicle's condition, and CriticAgent treats that as an incomplete check.

## VSCode notes
- Open the `pdi_project` folder as your VSCode workspace root (not a parent folder) so the relative imports (`from config import ...`, `from tools.xxx import ...`) resolve correctly.
- Select the `venv` interpreter via the Python extension's interpreter picker (bottom-right corner or `Ctrl+Shift+P` -> "Python: Select Interpreter").
- If you use the built-in VSCode terminal, make sure it's activated in the same `venv` (it usually auto-activates once the interpreter is selected).

## Known issue: occasional empty model responses
Qwen3 (like some other reasoning-capable local models) sometimes returns an
empty final response (`finish_reason=STOP` with no content) if its internal
"thinking" isn't properly separated from its final answer. Mitigations
already in place:
- `think=False` is set on every agent's `LiteLlm(...)` call to disable this
  reasoning mode where supported by your installed `litellm`/Ollama version.
- Every agent's instruction explicitly states it must produce a non-empty
  final response.
- `run_pdi.py` and `evaluation/run_evaluation.py` both retry automatically on
  this and other known transient errors (rate limits, malformed tool calls).
- `CriticAgent` explicitly checks for and flags any missing/empty upstream
  findings as an "Incomplete Checks" section, rather than silently treating
  a missing check as a pass -- so even if this issue slips through, it's
  visible in the final report rather than hidden.

## Known issue: small local models can bleed scope across agents
Smaller models occasionally generated a full end-to-end PDI summary (verdict,
recommendation, references to other agents' checks) even inside a single
narrowly-scoped agent, instead of staying within that agent's own job.
Mitigation: every scoped agent's instruction now opens with an explicit
statement of what it must and must not report (e.g. "Do not mention
Diagnostic, Checklist, or Vision results... those come from a later step you
are not part of"), and each response is required to open with a fixed
identifying line (e.g. "Documentation Agent Findings") so scope violations
are easy to spot when reviewing a trace.

## Design Decisions

**Why `SequentialAgent` instead of LLM-driven tool delegation (`AgentTool`)?**
Empirical testing during development showed both Groq-hosted and local Ollama
Llama/Qwen models were unreliable at deciding *which* tool/sub-agent to call
and in what order when given that freedom -- producing malformed tool calls,
hallucinated tool names, and premature parallel execution that broke
state-dependent instructions. `SequentialAgent` makes execution order a
framework guarantee rather than an LLM decision, eliminating this entire
class of failure.

**Why one checklist schema with an `applies_to` branch field, instead of
separate ICE/EV checklist files?**
Avoids duplicating ~20 shared checklist items across two files and having them
drift out of sync over time. `applies_to` values are `all`, `ice_only`, or
`ev_only`.

**Why Ollama/Qwen3 instead of a cloud API?**
Development testing surfaced meaningful reliability issues with cloud-hosted
free-tier models (rate limits, malformed tool calls) that risked disrupting a
live demo. Running fully locally removes rate-limit risk entirely, at the
cost of some reasoning quality compared to larger cloud models -- a tradeoff
made explicitly for demo reliability given hardware constraints (4GB VRAM).

**Why a dedicated YOLOv11n model for Vision instead of an LLM reading the
image directly?**
A purpose-trained object-detection model gives structured, bounding-box-level,
confidence-scored output that is more reliable and auditable than asking a
general-purpose vision-language model to describe damage in free text. The
LLM's role is limited to interpreting and reporting the detector's structured
output, not performing detection itself.

## Known Limitations

- Sandboxed code execution (used in an earlier prototype module for
  currency-style calculations, not part of this PDI pipeline) uses Python's
  `multiprocessing` with a restricted builtins set and timeout -- adequate
  for a demo, but not a substitute for real sandboxing in production.
- Synthetic data only -- no integration with a real dealership DMS or OBD-II
  hardware. All vehicle records are hand-crafted test cases.
- Vision Agent test images are a small hand-picked set, not a large labeled
  benchmark -- detection accuracy on this set is not a claim about
  real-world performance on arbitrary inspection photos.
- Running a small local model trades some reasoning quality (e.g. the
  Critic's severity judgments) for demo reliability and zero rate-limit risk;
  a larger cloud model would likely produce more nuanced reasoning at the
  cost of the reliability issues noted above.
```