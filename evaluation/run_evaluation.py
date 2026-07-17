"""
Evaluation harness -- runs the PDI pipeline against every synthetic test case
and scores the Critic's verdict against ground-truth labels.
"""

import sys
import os
import json
import asyncio
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import setup_api_keys, VEHICLES_PATH, EVAL_LABELS_PATH, EVAL_RESULTS_DIR
setup_api_keys()

from google.genai import types
from google.adk.runners import InMemoryRunner
from agents.pipeline import pdi_pipeline

RETRYABLE_ERROR_SNIPPETS = (
    "rate_limit",
    "429",
    "tool_use_failed",
    "MODEL_RETURNED_NO_CONTENT",
    "empty parts",
)


def extract_verdict(text: str) -> str:
    """Pulls PASS/FAIL out of the critic's response text."""
    match = re.search(r"VERDICT:\s*(PASS|FAIL)", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    if "FAIL" in text.upper():
        return "FAIL"
    if "PASS" in text.upper():
        return "PASS"
    return "UNKNOWN"


async def run_single_case(case_id: str, max_retries: int = 5) -> dict:
    runner = InMemoryRunner(agent=pdi_pipeline)
    session = await runner.session_service.create_session(app_name=runner.app_name, user_id="eval_user")

    for attempt in range(max_retries):
        try:
            async for event in runner.run_async(
                user_id="eval_user",
                session_id=session.id,
                new_message=types.Content(
                    role="user",
                    parts=[types.Part(text=f"Run the full PDI process for case_id {case_id}")],
                ),
            ):
                pass
            break
        except Exception as e:
            if attempt < max_retries - 1 and any(s in str(e) for s in RETRYABLE_ERROR_SNIPPETS):
                print(f"   ⏳ Transient error ({type(e).__name__}), retrying ({attempt + 1}/{max_retries})...")
                await asyncio.sleep(3)
                continue
            return {"case_id": case_id, "predicted_verdict": "ERROR", "error": str(e)}

    updated_session = await runner.session_service.get_session(
        app_name=runner.app_name, user_id="eval_user", session_id=session.id
    )
    final_state = updated_session.state

    critic_text = final_state.get("critic_verdict", "")
    if not critic_text:
        return {"case_id": case_id, "predicted_verdict": "ERROR", "error": "critic_verdict missing from final state"}

    predicted = extract_verdict(critic_text)
    return {"case_id": case_id, "predicted_verdict": predicted, "raw_critic_output": critic_text}


async def main():
    with open(VEHICLES_PATH) as f:
        vehicles = json.load(f)["vehicles"]
    with open(EVAL_LABELS_PATH) as f:
        labels = {l["case_id"]: l["ground_truth_verdict"] for l in json.load(f)["labels"]}

    results = []
    correct = 0

    for v in vehicles:
        case_id = v["case_id"]
        print(f"\n▶ Running {case_id} ({v['vehicle_type'].upper()})...")
        result = await run_single_case(case_id)
        ground_truth = labels.get(case_id, "UNKNOWN")
        result["ground_truth_verdict"] = ground_truth
        result["is_correct"] = result["predicted_verdict"] == ground_truth
        if result["is_correct"]:
            correct += 1
        results.append(result)
        print(f"   Predicted: {result['predicted_verdict']} | Ground truth: {ground_truth} | "
              f"{'✅ MATCH' if result['is_correct'] else '❌ MISMATCH'}")

    accuracy = correct / len(vehicles) if vehicles else 0
    print(f"\n{'=' * 50}")
    print(f"ACCURACY: {correct}/{len(vehicles)} = {accuracy:.1%}")
    print(f"{'=' * 50}")

    os.makedirs(EVAL_RESULTS_DIR, exist_ok=True)
    output_path = os.path.join(EVAL_RESULTS_DIR, "evaluation_results.json")
    with open(output_path, "w") as f:
        json.dump({"accuracy": accuracy, "correct": correct, "total": len(vehicles), "results": results}, f, indent=2)
    print(f"\n📄 Full results saved to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
