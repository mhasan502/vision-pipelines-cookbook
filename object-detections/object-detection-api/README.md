# Object Detection API

Back to [Object Detection Pipelines](../README.md).

This pipeline exposes a FastAPI `/predict` endpoint for object detection using a pretrained YOLO model. It accepts an uploaded image and returns detected objects with confidence scores and bounding boxes in `[x1, y1, x2, y2]` format.

## Run

From `object-detections/object-detection-api/`, start the API:

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 8000
```

The first run downloads the pretrained model weights if they are not already cached.

## Test

From `object-detections/object-detection-api/`:

```bash
bash sample_request.sh
```

Without arguments, the script downloads a sample image and posts it to the API.

Pass an existing image path if needed. For example, after the first test run:

```bash
bash sample_request.sh /tmp/object-detection-api-sample.jpg
```

You can also call the API directly:

```bash
curl -X POST -F "file=@/tmp/object-detection-api-sample.jpg" http://localhost:8000/predict
```

## Example Response

```json
{
  "detections": [
    {
      "class_name": "bus",
      "confidence": 0.924,
      "box": [0.0, 229.4, 806.1, 757.1]
    },
    {
      "class_name": "person",
      "confidence": 0.913,
      "box": [222.5, 404.9, 345.4, 861.6]
    }
  ]
}
```
