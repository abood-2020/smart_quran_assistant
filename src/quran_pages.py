"""Deterministic Quran page-image URL builder over a Google Cloud CDN.

Page images are pre-generated and stored externally (Google Cloud Storage,
served through Google Cloud CDN) — this module never downloads, streams, or
proxies image bytes, and never makes a network call to verify an image
exists. Page numbers are contiguous (1..total_pages), so every URL is a pure
function of (page_number, cdn_base_url, image format). See
src/quran_pages_router.py for the HTTP layer.

page-0001.webp is the first actual Mushaf page after the introductory PDF
pages were excluded from the source scan — page_number 1 here is not
necessarily folio 1 of the original physical/PDF document.
"""

from dataclasses import dataclass

IMAGE_FORMAT = "webp"
# Matches the real filenames in the GCS bucket (page-0001.webp .. page-0604.webp),
# confirmed against the live bucket -- NOT 3 digits as an earlier draft assumed.
PAGE_NUMBER_WIDTH = 4


class QuranPageNotFoundError(ValueError):
    """page_number exceeds the configured total_pages. page_number < 1 is
    rejected at the FastAPI path-parameter level (Path(..., ge=1)) before
    this module is ever reached — matching this project's existing
    convention of Pydantic-level range validation (see
    src/tafsir_router.py's ge=1 fields) rather than duplicating that check
    here."""


class QuranPagesNotConfiguredError(RuntimeError):
    """QURAN_PAGES_CDN_BASE_URL is unset — a server misconfiguration to
    surface as HTTP 500, not a client input error."""


def format_page_filename(page_number: int) -> str:
    """Zero-pads to PAGE_NUMBER_WIDTH digits: 1 -> page-0001.webp, 100 -> page-0100.webp."""
    return f"page-{page_number:0{PAGE_NUMBER_WIDTH}d}.{IMAGE_FORMAT}"


def build_page_image_url(cdn_base_url: str, page_number: int) -> str:
    """`cdn_base_url` must already be trailing-slash-normalized (enforced by
    Settings, see src/config.py) — this stays a cheap, single-purpose
    string join rather than re-normalizing on every call."""
    return f"{cdn_base_url}/{format_page_filename(page_number)}"


@dataclass(frozen=True)
class QuranPageInfo:
    page_number: int
    total_pages: int
    image_url: str
    previous_page: int | None
    next_page: int | None


def get_quran_page(page_number: int, *, total_pages: int, cdn_base_url: str) -> QuranPageInfo:
    """`page_number` is assumed already validated as >= 1 by the caller
    (the FastAPI path parameter). Raises QuranPagesNotConfiguredError if no
    CDN base URL is configured, or QuranPageNotFoundError if page_number
    exceeds total_pages."""
    if not cdn_base_url:
        raise QuranPagesNotConfiguredError("QURAN_PAGES_CDN_BASE_URL is not configured")
    if page_number > total_pages:
        raise QuranPageNotFoundError(
            f"Quran page {page_number} does not exist. Valid pages are from 1 to {total_pages}."
        )
    return QuranPageInfo(
        page_number=page_number,
        total_pages=total_pages,
        image_url=build_page_image_url(cdn_base_url, page_number),
        previous_page=page_number - 1 if page_number > 1 else None,
        next_page=page_number + 1 if page_number < total_pages else None,
    )


@dataclass(frozen=True)
class QuranPagesMetadataInfo:
    total_pages: int
    first_page: int
    last_page: int
    image_format: str
    page_url_pattern: str


def get_quran_pages_metadata(*, total_pages: int, cdn_base_url: str) -> QuranPagesMetadataInfo:
    if not cdn_base_url:
        raise QuranPagesNotConfiguredError("QURAN_PAGES_CDN_BASE_URL is not configured")
    return QuranPagesMetadataInfo(
        total_pages=total_pages,
        first_page=1,
        last_page=total_pages,
        image_format=IMAGE_FORMAT,
        page_url_pattern=f"{cdn_base_url}/page-{{page_number:0{PAGE_NUMBER_WIDTH}d}}.{IMAGE_FORMAT}",
    )
