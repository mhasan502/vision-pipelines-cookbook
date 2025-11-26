# ResNet18 REST API

This script provides a simple REST API for image classification using a pre-trained ResNet18 model from PyTorch.

![Sample Image](https://github.com/EliSchwartz/imagenet-sample-images/blob/master/n02950826_cannon.JPEG?raw=true)

## Features
- **Model**: ResNet18 (ImageNet pre-trained)
- **Framework**: FastAPI
- **Preprocessing**: OpenCV & Numpy (No PIL dependency)
- **Performance**: Lifespan management for efficient model loading

## Setup

1. **Install Dependencies**
   Ensure you have `uv` installed, then sync dependencies:
   ```bash
   uv sync
   ```

2. **Run the Server**
   ```bash
   uv run python classification/rest-api-resnet18-torch.py
   ```
   The server will start at `http://0.0.0.0:8000`.

## Usage

You can send an image to the `/predict` endpoint using `curl`.

**Example:**

1. **Download a sample image:**
   ```bash
   wget -O cannon.jpeg "https://github.com/EliSchwartz/imagenet-sample-images/blob/master/n02950826_cannon.JPEG?raw=true"
   ```

2. **Send the request:**
   ```bash
   curl -X POST -F "file=@cannon.jpeg" http://localhost:8000/predict
   ```

**Response:**

```json
{
  "predictions": [
    {
      "class_name": "cannon",
      "probability": 0.99
    },
    {
      "class_name": "projectile",
      "probability": 0.003
    },
    {
      "class_name": "missile",
      "probability": 0.001
    }
  ]
}
```
