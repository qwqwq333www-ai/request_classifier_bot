from contextlib import asynccontextmanager
from pathlib import Path
import joblib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_CATEGORY_PATH = "model_category.pkl"
MODEL_PRIORITY_PATH = "model_priority.pkl"

model_category = None
model_priority = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_category, model_priority

    if not Path(MODEL_CATEGORY_PATH).exists():
        raise RuntimeError(f"Файл модели не найден: {MODEL_CATEGORY_PATH}")
    if not Path(MODEL_PRIORITY_PATH).exists():
        raise RuntimeError(f"Файл модели не найден: {MODEL_PRIORITY_PATH}")

    model_category = joblib.load(MODEL_CATEGORY_PATH)
    model_priority = joblib.load(MODEL_PRIORITY_PATH)

    yield

    model_category = None
    model_priority = None


app = FastAPI(
    title="Request Classifier API",
    version="1.0.0",
    lifespan=lifespan
)


class PredictRequest(BaseModel):
    text: str


@app.get("/")
def root():
    return {"message": "API работает"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": model_category is not None and model_priority is not None
    }


@app.post("/predict")
def predict(request: PredictRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="Поле text не должно быть пустым")
    if len(text) < 3:
        raise HTTPException(status_code=400, detail="Текст слишком короткий")

    category = model_category.predict([text])[0]
    priority = model_priority.predict([text])[0]

    return {
        "text": text,
        "category": category,
        "priority": priority
    }