from fastapi import FastAPI

from src.assistant.router import router as assistant_router
from src.config import get_settings
from src.health.router import router as health_router

settings = get_settings()

app = FastAPI(title="Qur'an Assistant Backend", version="0.1.0")

app.include_router(health_router)
app.include_router(assistant_router)
