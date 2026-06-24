# Image Classification API

Back to [Classification Pipelines](../README.md).

This pipeline exposes a FastAPI `/predict` endpoint for ImageNet image classification using a pretrained ResNet18 model. It keeps a simple OpenCV and NumPy preprocessing flow and returns the top 3 predictions.

## Setup

From the repo root:

```bash
cd classifications
```

Install dependencies. By default, this uses the `gpu` dependency group from `classifications/pyproject.toml`:

```bash
uv sync
```

For CPU instead:

```bash
uv sync --no-default-groups --group cpu
```

## Run

Start the API from `classifications/`:

```bash
uv run uvicorn app:app --app-dir image-classification-api --host 0.0.0.0 --port 8000
```

## Test

```bash
bash image-classification-api/sample_request.sh
```

Without arguments, the script downloads a sample image and posts it to the API.

Pass an existing image path if needed. For example, after the first test run:

```bash
bash image-classification-api/sample_request.sh /tmp/image-classification-api-sample.jpeg
```

You can also call the API directly:

```bash
curl -X POST -F "file=@/tmp/image-classification-api-sample.jpeg" http://localhost:8000/predict
```

## Example Response

```json
{
  "predictions": [
    {
      "class_name": "cannon",
      "probability": 0.998
    },
    {
      "class_name": "projectile",
      "probability": 0.001
    },
    {
      "class_name": "missile",
      "probability": 0.0
    }
  ]
}
```
