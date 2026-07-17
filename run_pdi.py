"""
Main entry point -- run the full PDI pipeline for a single case_id.
"""

import sys
import asyncio

from config import setup_api_keys
setup_api_keys()  # loads .env if present; harmless no-op for local Ollama use

from google.adk.runners import InMemoryRunner
from agents.pipeline import pdi_pipeline

RETRYABLE_ERROR_SNIPPETS = (
    "rate_limit",
    "429",
    "tool_use_failed",
    "MODEL_RETURNED_NO_CONTENT",
    "empty parts",
)


async def run_with_retry(runner, message, max_retries=5):
    for attempt in range(max_retries):
        try:
            return await runner.run_debug(message)
        except Exception as e:
            if attempt < max_retries - 1 and any(s in str(e) for s in RETRYABLE_ERROR_SNIPPETS):
                print(f"⏳ Transient error ({type(e).__name__}), retrying ({attempt + 1}/{max_retries})...")
                await asyncio.sleep(3)
                continue
            raise


async def main(case_id: str):
    runner = InMemoryRunner(agent=pdi_pipeline)
    await run_with_retry(runner, f"Run the full PDI process for case_id {case_id}")


if __name__ == "__main__":
    case_id = sys.argv[1] if len(sys.argv) > 1 else "VEH-002"
    asyncio.run(main(case_id))
