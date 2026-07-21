"""Local development usage-report script (Part 34).

Displays today's (or a given date's) per-client daily usage aggregates from
usage_daily_aggregates (src/db/models.py::UsageDailyAggregate) -- request,
search, and generation counts, token usage, and (if USAGE_COST_TRACKING_ENABLED
and prices are configured) an estimated cost. Never displays a full API key or
any personal identifier -- only the client_key_hash prefix already stored
(itself a hash, not a raw IP/key -- see src/security/client_identity.py).

Requires a reachable PostgreSQL database (the same one /v1/tafsir/ask writes
to). This is a local CLI script, not an HTTP endpoint -- if a usage-report API
route is ever added, it must be protected the same way as
/v1/assistant/debug-retrieval (src.security.api_keys.require_api_key), never
exposed unauthenticated.

Usage:
    python -m scripts.show_usage
    python -m scripts.show_usage --date 2026-07-17
    python -m scripts.show_usage --limit 20
"""

import argparse
import asyncio
from datetime import date, datetime
from decimal import Decimal

from src.config import get_settings
from src.db.session import async_session_factory
from src.security.usage_repository import UsageRepository

HASH_PREFIX_DISPLAY_LENGTH = 10


def _estimate_cost(row, settings) -> Decimal | None:
    if not settings.usage_cost_tracking_enabled:
        return None
    if settings.generation_input_cost_per_million is None or settings.generation_output_cost_per_million is None:
        return None
    input_cost = Decimal(row.input_tokens) * Decimal(str(settings.generation_input_cost_per_million)) / Decimal(1_000_000)
    output_cost = Decimal(row.output_tokens) * Decimal(str(settings.generation_output_cost_per_million)) / Decimal(1_000_000)
    return input_cost + output_cost


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", type=str, default=None, help="YYYY-MM-DD, defaults to today")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    usage_date = datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else date.today()
    settings = get_settings()
    repository = UsageRepository()

    async with async_session_factory() as session:
        rows = await repository.list_usage_for_date(session, usage_date=usage_date, limit=args.limit)

    print(f"Usage for {usage_date} (top {args.limit} by request_count)\n")
    if not rows:
        print("No usage recorded for this date.")
        return

    header = (
        f"{'client_key_hash':14s} {'identity_type':16s} {'requests':>9s} {'searches':>9s} "
        f"{'generations':>11s} {'input_tok':>10s} {'output_tok':>11s}"
    )
    if settings.usage_cost_tracking_enabled:
        header += f" {'est_cost':>10s}"
    print(header)

    for row in rows:
        line = (
            f"{row.client_key_hash[:HASH_PREFIX_DISPLAY_LENGTH]:14s} {row.identity_type:16s} "
            f"{row.request_count:9d} {row.search_count:9d} {row.generation_count:11d} "
            f"{row.input_tokens:10d} {row.output_tokens:11d}"
        )
        cost = _estimate_cost(row, settings)
        if settings.usage_cost_tracking_enabled:
            line += f" {(f'${cost:.4f}' if cost is not None else 'n/a'):>10s}"
        print(line)

    if settings.usage_cost_tracking_enabled and (
        settings.generation_input_cost_per_million is None or settings.generation_output_cost_per_million is None
    ):
        print(
            "\nNote: USAGE_COST_TRACKING_ENABLED=true but GENERATION_INPUT_COST_PER_MILLION / "
            "GENERATION_OUTPUT_COST_PER_MILLION are not set -- cost estimates are unavailable, not zero."
        )


if __name__ == "__main__":
    asyncio.run(main())
