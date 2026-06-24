from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse

from pipeline import (
    load_model_resources,
    postprocess_result,
    preprocess_image,
    run_inference,
)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Load model resources once when the API starts."""

    app_instance.state.resources = load_model_resources()
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    """Accept an uploaded image and return the top predictions."""

    image_bytes = await file.read()
    resources = request.app.state.resources

    try:
        input_tensor = preprocess_image(image_bytes)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    output = run_inference(resources.model, input_tensor, resources.device)
    predictions = postprocess_result(output, resources.weights)
    return {"predictions": predictions}
