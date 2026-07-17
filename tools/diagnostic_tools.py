"""Tools for the Diagnostic Agent -- OBD-II fault code retrieval and interpretation."""

import json
from config import VEHICLES_PATH, OBD_CODES_PATH

with open(VEHICLES_PATH) as f:
    VEHICLES = {v["case_id"]: v for v in json.load(f)["vehicles"]}

with open(OBD_CODES_PATH) as f:
    OBD_CODES = json.load(f)["codes"]


def get_obd_scan_result(case_id: str) -> dict:
    """Retrieves the stored OBD-II / diagnostic fault codes for the given case
    and looks up their plain-English meaning and severity.

    Args:
        case_id: The case identifier, e.g. "VEH-001".

    Returns:
        dict with status and a list of interpreted fault codes (empty if clean).
    """
    record = VEHICLES.get(case_id)
    if record is None:
        return {"status": "error", "error_message": f"No vehicle record found for case_id '{case_id}'."}

    raw_codes = record.get("obd_fault_codes", [])
    interpreted = []
    for raw in raw_codes:
        code = raw.split(" - ")[0].strip()
        info = OBD_CODES.get(code, {"description": "Unknown code", "severity": "unknown", "system": "unknown"})
        interpreted.append({
            "code": code,
            "description": info["description"],
            "severity": info["severity"],
            "system": info["system"],
        })

    return {"status": "success", "case_id": case_id, "fault_codes": interpreted, "clean": len(interpreted) == 0}
