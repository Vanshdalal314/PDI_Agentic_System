"""Tools for the Vision Agent -- exterior damage detection from images.

Uses a lightweight pretrained YOLOv11n model fine-tuned specifically for car
damage detection (vineetsarpal/yolov11n-car-damage on Hugging Face), run
locally via ultralytics.

Model card: https://huggingface.co/vineetsarpal/yolov11n-car-damage
"""

import os
from config import DATA_DIR

SAMPLE_IMAGES_DIR = os.path.join(DATA_DIR, "sample_images")

# Maps a case_id to the image file(s) captured for that inspection.
CASE_IMAGE_MAP = {
    "VEH-001": ["veh001_photo1.jpg", "veh001_photo2.jpg"],
    "VEH-002": ["veh002_photo1.jpg", "veh002_photo2.jpg"],
    "VEH-003": ["veh003_photo1.jpg", "veh003_photo2.jpg"],
    "VEH-004": ["veh004_photo1.jpg", "veh004_photo2.jpg"],
    "VEH-005": ["veh005_photo1.jpg", "veh005_photo2.jpg"],
}

_model = None  # lazy-loaded singleton so the model weights load only once


def _get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        from huggingface_hub import hf_hub_download

        weights_path = hf_hub_download(
            repo_id="vineetsarpal/yolov11n-car-damage",
            filename="best.pt",
        )
        _model = YOLO(weights_path)
    return _model


def analyze_vehicle_images(case_id: str, confidence_threshold: float = 0.25) -> dict:
    """Runs a lightweight pretrained YOLOv11n damage-detection model on every
    photo captured for a given case, and returns structured detections
    (damage type, confidence, bounding box) per image.

    Args:
        case_id: The case identifier, e.g. "VEH-002".
        confidence_threshold: Minimum detection confidence to report (0-1).

    Returns:
        dict with status and a list of {image_file, detections, damage_found}
        per photo, or a note if no images were captured for this case.
    """
    filenames = CASE_IMAGE_MAP.get(case_id, [])
    if not filenames:
        return {
            "status": "success",
            "case_id": case_id,
            "images_analyzed": 0,
            "results": [],
            "note": "No inspection photos were captured for this case -- visual exterior check skipped.",
        }

    model = _get_model()
    results_out = []

    for fname in filenames:
        full_path = os.path.join(SAMPLE_IMAGES_DIR, fname)
        if not os.path.exists(full_path):
            results_out.append({
                "image_file": fname,
                "error": f"File not found at {full_path}",
                "damage_found": None,
            })
            continue

        try:
            predictions = model(full_path, conf=confidence_threshold, verbose=False)
            detections = []
            for pred in predictions:
                names = pred.names
                boxes = pred.boxes
                if boxes is None:
                    continue
                for box in boxes:
                    cls_id = int(box.cls[0])
                    detections.append({
                        "damage_type": names[cls_id],
                        "confidence": round(float(box.conf[0]), 3),
                        "bounding_box_xyxy": [round(x, 1) for x in box.xyxy[0].tolist()],
                    })

            results_out.append({
                "image_file": fname,
                "detections": detections,
                "damage_found": len(detections) > 0,
            })
        except Exception as e:
            results_out.append({
                "image_file": fname,
                "error": f"Inference failed: {e}",
                "damage_found": None,
            })

    return {
        "status": "success",
        "case_id": case_id,
        "images_analyzed": len(results_out),
        "results": results_out,
    }