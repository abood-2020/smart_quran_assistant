"""Read-only, deterministic Quran page-image metadata endpoints.

Returns only Cloud CDN image URLs — never downloads, streams, or proxies
image bytes, and never makes a network call to check the CDN (see
src/quran_pages.py's module docstring for why). The frontend loads the
actual image directly from Cloud CDN.

Unauthenticated by default, matching the existing precedent of the other
read-only endpoint at /v1/tafsir/search — this project has no admin-auth
convention yet (see src/tafsir_router.py's module docstring), and these
endpoints only ever return deterministic, non-sensitive URL strings.
"""

from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel, Field

from src.config import get_settings
from src.quran_pages import (
    QuranPageNotFoundError,
    QuranPagesNotConfiguredError,
    get_quran_page,
    get_quran_pages_metadata,
)

router = APIRouter(prefix="/api/quran", tags=["quran-pages"])


class QuranPageResponse(BaseModel):
    page_number: int = Field(..., description="1-indexed Quran page number.")
    total_pages: int = Field(..., description="Total number of pages in the configured Mushaf.")
    image_url: str = Field(..., description="Public Google Cloud CDN URL of this page's image.")
    previous_page: int | None = Field(None, description="Previous page number, or null on the first page.")
    next_page: int | None = Field(None, description="Next page number, or null on the last page.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "page_number": 50, "total_pages": 604,
                    "image_url": "https://CDN_DOMAIN/pages/page-0050.webp",
                    "previous_page": 49, "next_page": 51,
                }
            ]
        }
    }


class QuranPagesMetadataResponse(BaseModel):
    total_pages: int = Field(..., description="Total number of Quran page images available.")
    first_page: int = Field(..., description="Number of the first page (always 1).")
    last_page: int = Field(..., description="Number of the last page (equal to total_pages).")
    image_format: str = Field(..., description="Image file extension/format served by the CDN.")
    page_url_pattern: str = Field(
        ...,
        description="URL template for building a page image URL. page_number must be zero-padded to 4 digits.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "total_pages": 604, "first_page": 1, "last_page": 604, "image_format": "webp",
                    "page_url_pattern": "https://CDN_DOMAIN/pages/page-{page_number:04d}.webp",
                }
            ]
        }
    }


def _cdn_base_url() -> str:
    return get_settings().quran_pages_cdn_base_url


@router.get(
    "/pages",
    response_model=QuranPagesMetadataResponse,
    summary="Get Quran page image metadata",
    description=(
        "Returns the total page count, page number range, image format, and the CDN URL pattern. "
        "Does not return any page image itself — see GET /api/quran/pages/{page_number} for a single page's URL."
    ),
    responses={500: {"description": "QURAN_PAGES_CDN_BASE_URL is not configured on the server."}},
)
async def get_pages_metadata() -> QuranPagesMetadataResponse:
    settings = get_settings()
    try:
        info = get_quran_pages_metadata(total_pages=settings.quran_total_pages, cdn_base_url=_cdn_base_url())
    except QuranPagesNotConfiguredError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return QuranPagesMetadataResponse(**info.__dict__)


# Declared after /pages: with a typed `int` path converter, Starlette only
# matches this route for a numeric final segment, so it can never shadow the
# static /pages route above regardless of declaration order — this ordering
# is kept anyway as the clearer, conventional static-before-dynamic layout.
@router.get(
    "/pages/{page_number}",
    response_model=QuranPageResponse,
    summary="Get a single Quran page image URL",
    description=(
        "Returns the Google Cloud CDN image URL for one Quran page, plus the previous/next page "
        "numbers for navigation (null at the first/last page)."
    ),
    responses={
        404: {"description": "page_number exceeds the configured total page count."},
        422: {"description": "page_number is less than 1."},
        500: {"description": "QURAN_PAGES_CDN_BASE_URL is not configured on the server."},
    },
)
async def get_page(
    page_number: int = Path(..., ge=1, description="1-indexed Quran page number to retrieve."),
) -> QuranPageResponse:
    settings = get_settings()
    try:
        info = get_quran_page(page_number, total_pages=settings.quran_total_pages, cdn_base_url=_cdn_base_url())
    except QuranPagesNotConfiguredError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except QuranPageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return QuranPageResponse(**info.__dict__)
