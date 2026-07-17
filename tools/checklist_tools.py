"""Tools for the Checklist Agent -- applicable-item resolution (branches ICE/EV)
and fluid/battery check evaluation."""

import json
from config import CHECKLIST_SCHEMA_PATH, VEHICLES_PATH

with open(CHECKLIST_SCHEMA_PATH) as f:
    CHECKLIST = json.load(f)

with open(VEHICLES_PATH) as f:
    VEHICLES = {v["case_id"]: v for v in json.load(f)["vehicles"]}


def get_applicable_checklist(case_id: str) -> dict:
    """Returns the PDI checklist items that apply to a given vehicle, branching
    by vehicle_type (ice vs ev) -- items marked 'all' always apply, 'ice_only'
    items apply only to ICE vehicles, 'ev_only' items apply only to EVs.

    Args:
        case_id: The case identifier, e.g. "VEH-001".

    Returns:
        dict with status and a flat list of applicable checklist items.
    """
    record = VEHICLES.get(case_id)
    if record is None:
        return {"status": "error", "error_message": f"No vehicle record found for case_id '{case_id}'."}

    vehicle_type = record["vehicle_type"]  # "ice" or "ev"
    applicable_items = []
    for category in CHECKLIST["categories"]:
        for item in category["items"]:
            applies = item["applies_to"]
            if applies == "all" or applies == f"{vehicle_type}_only":
                applicable_items.append({
                    "category": category["category_name"],
                    "item_id": item["item_id"],
                    "description": item["description"],
                    "check_type": item["check_type"],
                })

    return {
        "status": "success",
        "case_id": case_id,
        "vehicle_type": vehicle_type,
        "applicable_item_count": len(applicable_items),
        "items": applicable_items,
    }


def evaluate_fluid_and_battery_checks(case_id: str) -> dict:
    """Evaluates fluid-level (ICE) or battery state-of-charge (EV) checklist
    items against the vehicle record's actual recorded values.

    Args:
        case_id: The case identifier, e.g. "VEH-001".

    Returns:
        dict with status and a list of {item, result, detail} for each relevant check.
    """
    record = VEHICLES.get(case_id)
    if record is None:
        return {"status": "error", "error_message": f"No vehicle record found for case_id '{case_id}'."}

    results = []
    if record["vehicle_type"] == "ice":
        fluids = record.get("fluid_levels", {})
        for fluid_name, level in fluids.items():
            results.append({
                "item": f"{fluid_name}_level",
                "result": "pass" if level == "correct" else "fail",
                "detail": f"{fluid_name} reading: {level}",
            })
        results.append({
            "item": "battery_12v",
            "result": "pass" if record.get("battery_12v_ok") else "fail",
            "detail": "12V battery status check",
        })
    else:  # ev
        soc = record.get("battery_soc_percent", 0)
        results.append({
            "item": "battery_soc",
            "result": "pass" if soc >= 40 else "fail",
            "detail": f"Battery state of charge: {soc}% (minimum acceptable for delivery: 40%)",
        })
        results.append({
            "item": "charging_port",
            "result": "pass" if record.get("charging_port_ok") else "fail",
            "detail": "Charging port and cap functional check",
        })

    return {"status": "success", "case_id": case_id, "results": results}
