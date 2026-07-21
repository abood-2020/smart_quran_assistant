from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from src.config import get_settings
from src.db.session import async_session_factory
from src.middleware.rate_limiter import get_redis

router = APIRouter(prefix="/v1/health", tags=["health"])


@router.get("")
async def health() -> dict:
    return {"status": "ok"}


@router.get("/ready")
async def ready() -> JSONResponse:
    """Readiness check (request-security hardening task, Part 27): verifies
    database and Redis connectivity with cheap pings, and that a provider is
    at least configured -- never makes a real embedding/generation provider
    call (expensive, slow, and not what "ready to accept traffic" needs).
    Returns 503 (not 200) when any required dependency is unreachable, so
    orchestration (e.g. a Kubernetes readiness probe) can act on it. Exposes
    only booleans -- no connection strings, stack traces, or credentials."""
    settings = get_settings()
    checks: dict[str, bool] = {}

    try:
        async with async_session_factory() as session:
            await session.execute(text("SELECT 1"))
        checks["database"] = True
    except Exception:  # noqa: BLE001 — any DB failure means "not ready", detail is irrelevant here
        checks["database"] = False

    try:
        await get_redis().ping()
        checks["redis"] = True
    except Exception:  # noqa: BLE001 — any Redis failure means "not ready"
        checks["redis"] = False

    checks["embedding_provider_configured"] = bool(settings.embedding_provider)
    checks["generation_provider_configured"] = bool(settings.tafsir_generation_provider)

    overall_ready = checks["database"] and checks["redis"]
    return JSONResponse(
        status_code=200 if overall_ready else 503,
        content={"status": "ready" if overall_ready else "not_ready", "checks": checks},
    )
