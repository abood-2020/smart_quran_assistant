"""Unit tests for src/quran_pages.py — pure, deterministic, no network/DB."""

import pytest

from src.quran_pages import (
    QuranPageNotFoundError,
    QuranPagesNotConfiguredError,
    build_page_image_url,
    format_page_filename,
    get_quran_page,
    get_quran_pages_metadata,
)

CDN_BASE = "https://cdn.example.com/pages"


# --- format_page_filename: zero-padding -------------------------------------------------


@pytest.mark.parametrize(
    "page_number,expected",
    [(1, "page-0001.webp"), (9, "page-0009.webp"), (10, "page-0010.webp"), (50, "page-0050.webp"), (100, "page-0100.webp"), (604, "page-0604.webp")],
)
def test_format_page_filename_zero_pads_to_four_digits(page_number, expected):
    assert format_page_filename(page_number) == expected


# --- build_page_image_url ----------------------------------------------------------------


def test_build_page_image_url_joins_base_and_filename():
    assert build_page_image_url(CDN_BASE, 1) == f"{CDN_BASE}/page-0001.webp"


def test_build_page_image_url_produces_no_double_slash_when_base_has_no_trailing_slash():
    url = build_page_image_url("https://cdn.example.com/pages", 50)
    assert "//pages/page" not in url.replace("https://", "")
    assert url == "https://cdn.example.com/pages/page-0050.webp"


# --- get_quran_page: first/middle/last pages ---------------------------------------------


def test_get_quran_page_one_returns_correct_url_and_navigation():
    info = get_quran_page(1, total_pages=604, cdn_base_url=CDN_BASE)
    assert info.image_url == f"{CDN_BASE}/page-0001.webp"
    assert info.page_number == 1
    assert info.total_pages == 604
    assert info.previous_page is None
    assert info.next_page == 2


def test_get_quran_page_nine_returns_zero_padded_url():
    info = get_quran_page(9, total_pages=604, cdn_base_url=CDN_BASE)
    assert info.image_url == f"{CDN_BASE}/page-0009.webp"


def test_get_quran_page_fifty_returns_correct_url_and_navigation():
    info = get_quran_page(50, total_pages=604, cdn_base_url=CDN_BASE)
    assert info.image_url == f"{CDN_BASE}/page-0050.webp"
    assert info.previous_page == 49
    assert info.next_page == 51


def test_get_quran_page_last_returns_correct_url_and_null_next():
    info = get_quran_page(604, total_pages=604, cdn_base_url=CDN_BASE)
    assert info.image_url == f"{CDN_BASE}/page-0604.webp"
    assert info.previous_page == 603
    assert info.next_page is None


# --- get_quran_page: out-of-range and misconfiguration ------------------------------------


def test_get_quran_page_beyond_total_raises_not_found_with_clear_message():
    with pytest.raises(QuranPageNotFoundError, match="Quran page 700 does not exist. Valid pages are from 1 to 604."):
        get_quran_page(700, total_pages=604, cdn_base_url=CDN_BASE)


def test_get_quran_page_missing_cdn_config_raises_not_configured():
    with pytest.raises(QuranPagesNotConfiguredError):
        get_quran_page(1, total_pages=604, cdn_base_url="")


def test_get_quran_page_respects_custom_total_pages():
    info = get_quran_page(10, total_pages=10, cdn_base_url=CDN_BASE)
    assert info.total_pages == 10
    assert info.next_page is None  # page 10 is now the last page

    with pytest.raises(QuranPageNotFoundError, match="Valid pages are from 1 to 10"):
        get_quran_page(11, total_pages=10, cdn_base_url=CDN_BASE)


# --- get_quran_pages_metadata --------------------------------------------------------------


def test_get_quran_pages_metadata_returns_expected_fields():
    info = get_quran_pages_metadata(total_pages=604, cdn_base_url=CDN_BASE)
    assert info.total_pages == 604
    assert info.first_page == 1
    assert info.last_page == 604
    assert info.image_format == "webp"
    assert info.page_url_pattern == f"{CDN_BASE}/page-{{page_number:04d}}.webp"


def test_get_quran_pages_metadata_missing_cdn_config_raises_not_configured():
    with pytest.raises(QuranPagesNotConfiguredError):
        get_quran_pages_metadata(total_pages=604, cdn_base_url="")
