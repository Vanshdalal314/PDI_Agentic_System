# Agentic AI Car PDI (Pre-Delivery Inspection) System

A multi-agent system that automates the Pre-Delivery Inspection process for
vehicles at a dealership, running fully locally via Ollama + Qwen3:4b.

## Architecture

Five agents run in a deterministic `SequentialAgent` pipeline (not LLM-driven
tool orchestration, by design -- see "Design Decisions" below), all on
**Ollama/Qwen3:4b** (chosen for reliable tool calling on modest hardware,
4GB VRAM):

```
DocumentationAgent -> DiagnosticAgent -> ChecklistAgent -> CriticAgent -> ReportAgent
```

| Agent | Backend | Role |
|---|---|---|
| DocumentationAgent | Ollama (qwen3:4b) | VIN/order/document matching |
| DiagnosticAgent | Ollama (qwen3:4b) | OBD-II fault code interpretation |
| ChecklistAgent | Ollama (qwen3:4b) | Applies branching ICE/EV checklist, evaluates fluid/battery checks |
| CriticAgent | Ollama (qwen3:4b) | Cross-references all findings, issues PASS/FAIL verdict, flags incomplete checks |
| ReportAgent | Ollama (qwen3:4b) | Formats final structured report |

**Vision Agent** (`agents/vision_agent.py` + `tools/vision_tools.py`, using a
lightweight pretrained YOLOv11n model for exterior damage detection) is built
and works standalone, but is **not currently wired into the main pipeline**
while validating the core text pipeline on local hardware. See comments in
`agents/pipeline.py` for how to re-enable it.

## Folder Structure

```
pdi_project/
├── data/                     # Checklist schema, synthetic vehicles, OBD codes, eval labels, sample images
├── agents/                   # Agent definitions (lookup, orchestration, pipeline, vision)
├── tools/                    # Pure business-logic functions used as agent tools
├── evaluation/               # Accuracy evaluation harness + results
├── reports/                  # Generated PDI reports land here
├── pdi_agent/                # Entry point for `adk web`
├── config.py                 # Central model name, paths, API key setup
├── run_pdi.py                # CLI entry point to run one case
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

## VSCode notes
- Open the `pdi_project` folder as your VSCode workspace root (not a parent folder) so the relative imports (`from config import ...`, `from tools.xxx import ...`) resolve correctly.
- Select the `venv` interpreter via the Python extension's interpreter picker (bottom-right corner or `Ctrl+Shift+P` → "Python: Select Interpreter").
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

**Why Ollama/Qwen3:4b instead of a cloud API?**
Development testing surfaced meaningful reliability issues with cloud-hosted
free-tier models (rate limits, malformed tool calls) that risked disrupting a
live demo. Running fully locally removes rate-limit risk entirely, at the
cost of some reasoning quality compared to larger cloud models -- a tradeoff
made explicitly for demo reliability given hardware constraints (4GB VRAM).

## Known Limitations

- **Vision-based defect detection is built but not wired into the main
  pipeline** (see Architecture section above).
- Sandboxed code execution (used in an earlier prototype module for
  currency-style calculations, not part of this PDI pipeline) uses Python's
  `multiprocessing` with a restricted builtins set and timeout -- adequate
  for a demo, but not a substitute for real sandboxing in production.
- Synthetic data only -- no integration with a real dealership DMS or OBD-II
  hardware. All vehicle records are hand-crafted test cases.
- Running a 4B-parameter local model trades some reasoning quality (e.g. the
  Critic's severity judgments) for demo reliability and zero rate-limit risk;
  a larger cloud model would likely produce more nuanced reasoning at the
  cost of the reliability issues noted above.
