"""Unit tests for Part 5's request-size/shape limits: MaxBodySizeMiddleware
(src/security/http_middleware.py) and TafsirQuestionRequest's configurable
book_ids/top_k bounds (src/tafsir_router.py) -- no DB/Redis needed for either."""

import asyncio

import pytest
from pydantic import ValidationError

from src.security.http_middleware import MaxBodySizeMiddleware
from src.tafsir_router import TafsirQuestionRequest


# --- MaxBodySizeMiddleware ---------------------------------------------------------------


def _run(coro):
    return asyncio.run(coro)


async def _app_that_should_not_be_reached(scope, receive, send):
    raise AssertionError("downstream app must not run for an oversized request")


def _http_scope(content_length: int) -> dict:
    return {
        "type": "http",
        "headers": [(b"content-length", str(content_length).encode())],
    }


def test_oversized_body_is_rejected_before_reaching_the_app():
    middleware = MaxBodySizeMiddleware(_app_that_should_not_be_reached, max_bytes=1000)
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        raise AssertionError("body must never be read for a rejected request")

    _run(middleware(_http_scope(2000), receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 413


@pytest.mark.asyncio
async def test_body_within_limit_reaches_the_app():
    called = []

    async def inner_app(scope, receive, send):
        called.append(True)

    middleware = MaxBodySizeMiddleware(inner_app, max_bytes=1000)

    async def send(message):
        pass

    async def receive():
        return {"type": "http.request", "body": b""}

    await middleware(_http_scope(500), receive, send)
    assert called == [True]


@pytest.mark.asyncio
async def test_missing_content_length_passes_through():
    """Chunked-transfer requests without Content-Length can't be cheaply
    rejected upfront -- documented limitation, not a bypass most clients hit."""
    called = []

    async def inner_app(scope, receive, send):
        called.append(True)

    middleware = MaxBodySizeMiddleware(inner_app, max_bytes=1000)

    async def send(message):
        pass

    async def receive():
        return {"type": "http.request", "body": b""}

    await middleware({"type": "http", "headers": []}, receive, send)
    assert called == [True]


@pytest.mark.asyncio
async def test_non_http_scope_passes_through_untouched():
    called = []

    async def inner_app(scope, receive, send):
        called.append(scope["type"])

    middleware = MaxBodySizeMiddleware(inner_app, max_bytes=1000)
    await middleware({"type": "lifespan"}, lambda: None, lambda m: None)
    assert called == ["lifespan"]


# --- TafsirQuestionRequest configurable book_ids/top_k bounds ------------------------------


def test_valid_request_is_accepted():
    request = TafsirQuestionRequest(question="ما فضل آية الكرسي؟", book_ids=[49], top_k=8)
    assert request.top_k == 8


def test_too_many_book_ids_rejected(monkeypatch):
    from src import config

    settings = config.Settings(request_max_book_ids=2, _env_file=None)
    monkeypatch.setattr("src.tafsir_router.get_settings", lambda: settings)
    with pytest.raises(ValidationError, match="book_ids"):
        TafsirQuestionRequest(question="سؤال", book_ids=[1, 2, 3])


def test_book_ids_within_configured_limit_accepted(monkeypatch):
    from src import config

    settings = config.Settings(request_max_book_ids=5, _env_file=None)
    monkeypatch.setattr("src.tafsir_router.get_settings", lambda: settings)
    request = TafsirQuestionRequest(question="سؤال", book_ids=[1, 2, 3])
    assert request.book_ids == [1, 2, 3]


def test_excessive_top_k_rejected(monkeypatch):
    from src import config

    settings = config.Settings(request_max_top_k=10, _env_file=None)
    monkeypatch.setattr("src.tafsir_router.get_settings", lambda: settings)
    with pytest.raises(ValidationError, match="top_k"):
        TafsirQuestionRequest(question="سؤال", top_k=15)


def test_top_k_within_configured_limit_accepted(monkeypatch):
    from src import config

    settings = config.Settings(request_max_top_k=10, _env_file=None)
    monkeypatch.setattr("src.tafsir_router.get_settings", lambda: settings)
    request = TafsirQuestionRequest(question="سؤال", top_k=10)
    assert request.top_k == 10


def test_question_over_max_length_still_rejected_by_static_field_bound():
    with pytest.raises(ValidationError):
        TafsirQuestionRequest(question="س" * 1001)
