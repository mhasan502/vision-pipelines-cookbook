from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Results
from ultralytics.utils.downloads import attempt_download_asset


MODEL_NAME = "yolo26n.pt"
WEIGHTS_DIR = Path.home() / ".cache" / "vision-pipelines-cookbook" / "weights"


@dataclass
class ModelResources:
    """Loaded model and device reused across requests."""

    model: YOLO
    device: torch.device


def load_model_resources() -> ModelResources:
    """Load the pretrained YOLO model once at startup."""

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = attempt_download_asset(WEIGHTS_DIR / MODEL_NAME)
    model = YOLO(model_path)
    return ModelResources(model=model, device=device)


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into a BGR NumPy array."""

    image_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image")
    return image


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Convert uploaded bytes into an OpenCV image for YOLO."""

    return decode_image(image_bytes)


def run_inference(model: YOLO, image: np.ndarray, device: str) -> list[Results]:
    """Run YOLO inference on the decoded image."""

    return model.predict(image, device=device, verbose=False)


def postprocess_result(results: list[Results]) -> list[dict[str, float | str | list[float]]]:
    """Convert YOLO results into simple JSON-friendly detections."""

    detections = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls.item())
            detections.append(
                {
                    "class_name": result.names[class_id],
                    "confidence": round(float(box.conf.item()), 3),
                    "box": [round(float(value), 1) for value in box.xyxy[0].tolist()],
                }
            )
    return detections
