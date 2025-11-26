from contextlib import asynccontextmanager
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, UploadFile, Request
from torchvision.models import resnet18, ResNet18_Weights


@asynccontextmanager
async def lifespan(lifespan_app: FastAPI):
    # Load model and weights on startup and store in lifespan_app.state

    @dataclass
    class ModelState:
        weights: ResNet18_Weights = ResNet18_Weights.DEFAULT
        model: torch.nn.Module = resnet18(weights=weights)

    lifespan_app.state = ModelState()
    lifespan_app.state.model.eval()

    yield


app = FastAPI(lifespan=lifespan)


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    # Preprocess the image

    # 1. Decode the image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 2. Resize (scale shortest side to 224)
    h, w = img.shape[:2]
    scale = 224 / min(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    img = cv2.resize(img, (new_w, new_h))

    # 3. Normalize
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = img.astype(np.float32) / 255.0
    img = (img - mean) / std

    # 4. Swap (height, width, channels) → (channels, height, width)
    img = img.transpose(2, 0, 1)

    # Add batch dimension
    return torch.from_numpy(img).unsqueeze(0)


def run_inference(model: torch.nn.Module, input_tensor: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(input_tensor)


def postprocess_result(output: torch.Tensor, weights: ResNet18_Weights) -> list:
    probabilities = F.softmax(output[0], dim=0)
    top3_prob, top3_catid = torch.topk(probabilities, 3)

    results = []
    for i in range(top3_prob.size(0)):
        results.append(
            {
                "class_name": weights.meta["categories"][top3_catid[i]],
                "probability": round(float(top3_prob[i]), 3),
            }
        )
    return results


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    contents = await file.read()

    try:
        input_tensor = preprocess_image(contents)
    except ValueError:
        return {"error": "Invalid image"}

    output = run_inference(request.app.state.model, input_tensor)
    predictions = postprocess_result(output, request.app.state.weights)

    return {"predictions": predictions}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
