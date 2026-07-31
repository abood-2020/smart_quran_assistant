# Quran page images (Google Cloud CDN)

Read-only, deterministic endpoints that return Google Cloud CDN image URLs
for Mushaf page images. The backend **only ever returns a URL** — it never
downloads, streams, or proxies image bytes, and never makes a network call
to verify an image exists. The frontend loads the image directly from Cloud
CDN using the returned URL.

`page-0001.webp` is the **first actual Mushaf page** after the introductory
PDF pages were excluded from the source scan — page 1 here is not
necessarily folio/page 1 of the original physical or PDF document.

## Configuration

Two settings (`src/config.py`), both read via `get_settings()` — never
`os.getenv` directly, matching this project's existing convention:

```
QURAN_PAGES_CDN_BASE_URL=https://cdn.example.com/pages
QURAN_TOTAL_PAGES=604
```

- `QURAN_PAGES_CDN_BASE_URL` — base URL the page filename is appended to. Any
  trailing slash is stripped automatically, so both
  `https://cdn.example.com/pages` and `https://cdn.example.com/pages/`
  produce the same URLs (never a double slash).
- `QURAN_TOTAL_PAGES` — total page count (default `604`); must be a positive
  integer.
- Left empty (the default), both endpoints below return **HTTP 500** rather
  than a broken/partial URL — matching this project's existing pattern for
  every other optionally-configured provider (e.g. `GOOGLE_CLOUD_PROJECT`).
- In production (`ENV=production`), a non-empty `QURAN_PAGES_CDN_BASE_URL`
  must start with `https://` — enforced at startup.

## Image filename format

```
page-{page_number:04d}.webp
```
Zero-padded to 4 digits: `page-0001.webp`, `page-0009.webp`, `page-0050.webp`,
`page-0604.webp`.

## Endpoints

### `GET /api/quran/pages`

Metadata only — total page count, page range, image format, and the URL
pattern. Does not return any single page's URL.

```json
{
  "total_pages": 604,
  "first_page": 1,
  "last_page": 604,
  "image_format": "webp",
  "page_url_pattern": "https://cdn.example.com/pages/page-{page_number:04d}.webp"
}
```

### `GET /api/quran/pages/{page_number}`

```json
{
  "page_number": 50,
  "total_pages": 604,
  "image_url": "https://cdn.example.com/pages/page-0050.webp",
  "previous_page": 49,
  "next_page": 51
}
```

`previous_page`/`next_page` are `null` at the first/last page respectively.

**Errors:**
- `422` — `page_number < 1`.
- `404` — `page_number` exceeds `QURAN_TOTAL_PAGES`, e.g.:
  ```json
  {"detail": "Quran page 700 does not exist. Valid pages are from 1 to 604."}
  ```
- `500` — `QURAN_PAGES_CDN_BASE_URL` is not configured.

## CORS

These endpoints are served under the existing `CORSMiddleware` configuration
(`CORS_ALLOWED_ORIGINS`, already allows the `GET` method) — no CORS change
was needed for the backend itself.

The **image request** goes directly from the browser to Cloud CDN, not
through this backend, so Cloud Storage/Cloud CDN must separately allow
public read access (and a CORS policy on the bucket, if the frontend loads
the image via `<img crossorigin>` or `fetch()` rather than a plain `<img
src>` tag) — that configuration lives on the GCS bucket, not in this API.
