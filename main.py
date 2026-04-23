from contextlib import asynccontextmanager
from pathlib import Path
import os
import joblib
import requests

from fastapi import FastAPI, HTTPException, Header, Request
from pydantic import BaseModel

MODEL_CATEGORY_PATH = "model_category.pkl"
MODEL_PRIORITY_PATH = "model_priority.pkl"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_WEBHOOK_SECRET = os.getenv("TELEGRAM_WEBHOOK_SECRET", "")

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


def classify_text(text: str) -> tuple[str, str]:
    category = model_category.predict([text])[0]
    priority = model_priority.predict([text])[0]
    return category, priority


def telegram_api(method: str, payload: dict) -> dict:
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("Не задан TELEGRAM_BOT_TOKEN")

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}"
    response = requests.post(url, json=payload, timeout=20)
    response.raise_for_status()
    return response.json()


def send_telegram_message(chat_id: int, text: str) -> None:
    telegram_api("sendMessage", {
        "chat_id": chat_id,
        "text": text
    })


@app.get("/")
def root():
    return {
        "message": "API работает",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "telegram_webhook": "/telegram/webhook"
        }
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": model_category is not None and model_priority is not None,
        "telegram_token_configured": bool(TELEGRAM_BOT_TOKEN),
        "telegram_secret_configured": bool(TELEGRAM_WEBHOOK_SECRET),
    }


@app.post("/predict")
def predict(request: PredictRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="Поле text не должно быть пустым")
    if len(text) < 3:
        raise HTTPException(status_code=400, detail="Текст слишком короткий")

    category, priority = classify_text(text)

    return {
        "text": text,
        "category": category,
        "priority": priority
    }


@app.post("/telegram/webhook")
async def telegram_webhook(
    request: Request,
    x_telegram_bot_api_secret_token: str | None = Header(default=None)
):
    if TELEGRAM_WEBHOOK_SECRET:
        if x_telegram_bot_api_secret_token != TELEGRAM_WEBHOOK_SECRET:
            raise HTTPException(status_code=403, detail="Invalid Telegram secret token")

    update = await request.json()

    message = update.get("message")
    if not message:
        return {"ok": True}

    chat = message.get("chat", {})
    chat_id = chat.get("id")
    text = (message.get("text") or "").strip()

    if not chat_id:
        return {"ok": True}

    if not text:
        send_telegram_message(chat_id, "Я умею обрабатывать только текстовые сообщения.")
        return {"ok": True}

    if text == "/start":
        send_telegram_message(
            chat_id,
            "Привет! Я классификатор обращений.\n\n"
            "Пришли мне текст обращения, и я верну:\n"
            "• категорию\n"
            "• приоритет"
        )
        return {"ok": True}

    if text == "/help":
        send_telegram_message(
            chat_id,
            "Примеры:\n"
            "• У меня дважды списались деньги\n"
            "• Не могу войти в аккаунт, код не приходит\n"
            "• Курьер опаздывает уже на два часа"
        )
        return {"ok": True}

    try:
        category, priority = classify_text(text)
        send_telegram_message(
            chat_id,
            f"Категория: {category}\nПриоритет: {priority}"
        )
    except Exception as e:
        send_telegram_message(chat_id, f"Ошибка обработки: {e}")

    return {"ok": True}