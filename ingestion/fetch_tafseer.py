import asyncio
import json
from pathlib import Path

import httpx

from src.config import get_settings

RAW_DIR = Path(__file__).parent / "raw"

TAFSEER_BOOKS = {
    49: "تفسير ابن كثير",
}

TOTAL_SURAHS = 114
REWAYA_ID = 1
REQUEST_DELAY_SECONDS = 0.5


async def fetch_surah_tafseer(client: httpx.AsyncClient, book_no: int, sora_no: int) -> list[dict]:
    settings = get_settings()
    response = await client.get(
        settings.islamweb_api_base,
        params={
            "serviceName": "getTafseerInfoJSONArray",
            "bookNo": book_no,
            "soraNo": sora_no,
            "rewayaId": REWAYA_ID,
        },
        headers={"Api-Key": settings.islamweb_api_key},
    )
    response.raise_for_status()
    payload = response.json()
    return payload["response"]


async def fetch_book(book_no: int, book_name: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    failures: list[int] = []

    async with httpx.AsyncClient(timeout=60) as client:
        for sora_no in range(1, TOTAL_SURAHS + 1):
            print(f"[{book_name}] fetching surah {sora_no}/{TOTAL_SURAHS}...")
            try:
                surah_entries = await fetch_surah_tafseer(client, book_no, sora_no)
                entries.extend(surah_entries)
            except Exception as exc:
                print(f"  ! failed surah {sora_no}: {exc}")
                failures.append(sora_no)
            await asyncio.sleep(REQUEST_DELAY_SECONDS)

    out_path = RAW_DIR / f"tafseer_{book_no}.json"
    out_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(entries)} tafseer entries to {out_path}")
    if failures:
        print(f"Failed surahs (retry these): {failures}")
    return out_path


async def main() -> None:
    for book_no, book_name in TAFSEER_BOOKS.items():
        await fetch_book(book_no, book_name)


if __name__ == "__main__":
    asyncio.run(main())
