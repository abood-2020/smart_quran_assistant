from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.assistant.router import router as assistant_router
from src.config import get_settings
from src.health.router import router as health_router
from src.quran_pages_router import router as quran_pages_router
from src.security.http_middleware import MaxBodySizeMiddleware, SecurityHeadersMiddleware
from src.tafsir_router import router as tafsir_router

settings = get_settings()

app = FastAPI(title="Qur'an Assistant Backend", version="0.1.0")

# Request-security hardening task, Part 25. No CORS/security-header/body-size
# middleware existed in this app before this task -- everything below is new.
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(MaxBodySizeMiddleware, max_bytes=settings.request_max_body_bytes)

# CORS is opt-in: an empty CORS_ALLOWED_ORIGINS means no browser cross-origin
# access at all (the middleware is simply never added), rather than defaulting
# to a permissive wildcard. Never combine allow_credentials=True with a
# wildcard origin (Part 25: "do not set permissive production CORS such as
# unrestricted origins with credentials") -- CORSMiddleware itself refuses
# that combination, but we also never construct it that way here.
_cors_origins = [origin.strip() for origin in settings.cors_allowed_origins.split(",") if origin.strip()]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

app.include_router(health_router)
app.include_router(assistant_router)
app.include_router(tafsir_router)
app.include_router(quran_pages_router)
