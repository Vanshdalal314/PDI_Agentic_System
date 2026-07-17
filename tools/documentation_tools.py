"""Tools for the Documentation Agent -- VIN/order matching, document presence."""

import json
from config import VEHICLES_PATH

with open(VEHICLES_PATH) as f:
    VEHICLES = {v["case_id"]: v for v in json.load(f)["vehicles"]}


def get_vehicle_record(case_id: str) -> dict:
    """Fetch the full vehicle/order record for a given PDI case ID.

    Args:
        case_id: The case identifier, e.g. "VEH-001".

    Returns:
        dict with status and the vehicle record, or an error if not found.
    """
    record = VEHICLES.get(case_id)
    if record is None:
        return {"status": "error", "error_message": f"No vehicle record found for case_id '{case_id}'."}
    return {"status": "success", "record": record}


def check_document_match(case_id: str) -> dict:
    """Compares VIN, engine number, variant/color/features between invoice and
    physical/delivered vehicle for the given case, and checks required documents
    are present.

    Args:
        case_id: The case identifier, e.g. "VEH-001".

    Returns:
        dict with status, a list of mismatches found (empty if all match), and
        a list of missing required documents.
    """
    record = VEHICLES.get(case_id)
    if record is None:
        return {"status": "error", "error_message": f"No vehicle record found for case_id '{case_id}'."}

    mismatches = []
    if record["vin_invoice"] != record["vin_physical"]:
        mismatches.append(f"VIN mismatch: invoice={record['vin_invoice']} physical={record['vin_physical']}")
    if record["engine_number_invoice"] != record["engine_number_physical"]:
        mismatches.append("Engine/motor number mismatch between invoice and physical vehicle")
    if record["ordered_variant"] != record["delivered_variant"]:
        mismatches.append(f"Variant mismatch: ordered={record['ordered_variant']} delivered={record['delivered_variant']}")
    if record["ordered_color"] != record["delivered_color"]:
        mismatches.append(f"Color mismatch: ordered={record['ordered_color']} delivered={record['delivered_color']}")

    missing_features = set(record["ordered_features"]) - set(record["delivered_features"])
    for feat in missing_features:
        mismatches.append(f"Missing ordered feature: {feat}")

    required_docs = {"owners_manual", "warranty_card", "service_booklet", "spare_key"}
    present_docs = set(record["documents_present"])
    missing_docs = list(required_docs - present_docs)

    return {
        "status": "success",
        "case_id": case_id,
        "mismatches": mismatches,
        "missing_documents": missing_docs,
        "odometer_km": record["odometer_km"],
        "odometer_flag": "high" if record["odometer_km"] > 50 else "normal",
    }
