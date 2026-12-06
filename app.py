import pickle
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from common import FEATURES, MODEL_PATH, MODEL_VERSION, to_frame


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title="Airbnb Price API", lifespan=lifespan)


class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    latitude: float
    longitude: float
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


class BatchInput(BaseModel):
    rows: list[ListingInput] = Field(min_length=1, max_length=100)


class PredictionOutput(BaseModel):
    predicted_price: float
    model_version: str


class BatchOutput(BaseModel):
    predictions: list[float]
    count: int
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": getattr(app.state, "model", None) is not None}


@app.get("/ready")
def ready():
    if getattr(app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready"}


@app.get("/model")
def model_info():
    return {"version": MODEL_VERSION, "features": FEATURES}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: ListingInput):
    result = app.state.model.predict(to_frame([data.model_dump()]))
    return {"predicted_price": round(float(result[0]), 2), "model_version": MODEL_VERSION}


@app.post("/predict-batch", response_model=BatchOutput)
def predict_batch(data: BatchInput):
    rows = to_frame([row.model_dump() for row in data.rows])
    predictions = [round(float(value), 2) for value in app.state.model.predict(rows)]
    return {"predictions": predictions, "count": len(predictions), "model_version": MODEL_VERSION}
