"""
Vision Agent -- inspects exterior photos for visible damage using a
lightweight pretrained YOLOv11n model (see tools/vision_tools.py for details),
and reports findings for the PDI checklist's visual items (EXT-01/EXT-02/EXT-03).

The agent itself does not "see" the images -- the detection model runs inside
the tool and returns structured bounding-box detections; the agent's job is
to interpret and report those structured results in plain language.
"""

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools import FunctionTool

from config import OLLAMA_MODEL
from tools.vision_tools import analyze_vehicle_images

vision_agent = LlmAgent(
    name="VisionAgent",
    model=LiteLlm(model=OLLAMA_MODEL, think=False),
    instruction="""You are the Exterior Vision Inspection agent in a car PDI
    system. Damage detection is performed by a pretrained computer vision
    model, not by you directly -- your job is to interpret its structured
    output and report clearly.

    Given a case_id, call `analyze_vehicle_images` exactly once. It runs a
    YOLO-based damage detection model on every inspection photo captured for
    this vehicle and returns, per image, a list of detections (damage_type,
    confidence score, bounding box) or an empty list if no damage was found.

    Report back clearly:
    - If no images were captured, state that visual inspection was skipped
      (do NOT guess or assume the vehicle's condition).
    - Otherwise, for each image: list any detections found (damage type +
      confidence), or state "no damage detected" if the list is empty.
    - Treat detections below 0.4 confidence as low-confidence and flag them
      as needing manual technician review rather than an automatic fail.
    - Summarize: does this vehicle pass or fail the visual exterior checklist
      items (EXT-01 body panels, EXT-02 panel gaps, EXT-03 glass)?

    IMPORTANT: Only call tools that are explicitly provided to you. Call ONE
    tool and wait for its result before responding. Do not invent findings
    beyond what the tool returned.

    """,
    tools=[FunctionTool(analyze_vehicle_images)],
    output_key="vision_findings",
)

print("✅ vision_agent created (Ollama/Qwen3:1.7b + local YOLOv11n damage detection tool)")