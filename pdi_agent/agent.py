"""
Entry point for `adk web` / `adk api_server`.
ADK's dev server auto-discovers any folder containing an agent.py that
exposes a `root_agent` variable -- this just re-exports our existing pipeline.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import setup_api_keys
setup_api_keys()

from agents.pipeline import pdi_pipeline

root_agent = pdi_pipeline
