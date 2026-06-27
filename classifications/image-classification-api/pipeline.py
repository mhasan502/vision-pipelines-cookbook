from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.hub import load_state_dict_from_url
from torchvision.models import ResNet18_Weights, resnet18

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RESIZE_SIZE = 256
IMAGE_SIZE = 224
TOP_PREDICTIONS = 3
WEIGHTS_DIR = Path.home() / ".cache" / "vision-pipelines-cookbook" / "weights"

@dataclass
class ModelResources:
    """Loaded model and label metadata reused across requests."""

    weights: ResNet18_Weights
    model: torch.nn.Module
    device: torch.device


def load_model_resources() -> ModelResources:
    """Load the pretrained ResNet18 model once at startup."""

    weights = ResNet18_Weights.DEFAULT
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    model = resnet18(weights=None).to(device)
    state_dict = load_state_dict_from_url(
        weights.url,
        model_dir=str(WEIGHTS_DIR),
        check_hash=True,
        file_name=Path(weights.url).name,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return ModelResources(weights=weights, model=model, device=device)


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an RGB NumPy array."""

    image_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_image(image: np.ndarray) -> np.ndarray:
    """Resize so the shortest side is 256 pixels."""

    height = int(image.shape[0])
    width = int(image.shape[1])
    scale = RESIZE_SIZE / min(height, width)
    new_height = int(height * scale)
    new_width = int(width * scale)
    return cv2.resize(image, (new_width, new_height))


def center_crop_image(image: np.ndarray) -> np.ndarray:
    """Take the center 224x224 crop expected by ResNet18."""

    height = int(image.shape[0])
    width = int(image.shape[1])
    top = (height - IMAGE_SIZE) // 2
    left = (width - IMAGE_SIZE) // 2
    return image[top: top + IMAGE_SIZE, left: left + IMAGE_SIZE]


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Scale pixels to 0-1 and apply ImageNet normalization."""

    image = image.astype(np.float32) / 255.0
    return (image - IMAGENET_MEAN) / IMAGENET_STD


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """Convert uploaded bytes into a batched tensor for inference."""

    image = decode_image(image_bytes)
    image = resize_image(image)
    image = center_crop_image(image)
    image = normalize_image(image)
    image = image.transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0)


def run_inference(model: torch.nn.Module, input_tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Run the model without tracking gradients."""

    input_tensor = input_tensor.to(device)
    with torch.no_grad():
        return model(input_tensor)


def postprocess_result(output: torch.Tensor, weights: ResNet18_Weights) -> list[dict[str, float | str]]:
    """Convert logits into the top predicted ImageNet classes."""

    probabilities = F.softmax(output[0], dim=0)
    top_probabilities, top_category_ids = torch.topk(probabilities, TOP_PREDICTIONS)

    predictions = []
    for probability, category_id in zip(top_probabilities, top_category_ids):
        predictions.append(
            {
                "class_name": weights.meta["categories"][category_id],
                "probability": round(float(probability), 3),
            }
        )
    return predictions
