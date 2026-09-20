from __future__ import annotations

from datetime import datetime
from functools import lru_cache

from bakeoff.domain.errors import InvalidConfigurationError


@lru_cache(maxsize=4096)
def parse_zoned_instant(text: str) -> datetime:
    """Reads an ISO-8601 timestamp that names its own zone; a bare local time is refused.

    Cached because a predicate is evaluated against every event of a rung and its bounds do not
    change between them.
    """
    try:
        instant = datetime.fromisoformat(text)
    except ValueError as malformed:
        raise InvalidConfigurationError(f"{text!r} is not an ISO-8601 timestamp") from malformed
    if instant.tzinfo is None:
        raise InvalidConfigurationError(f"timestamp {text!r} names no zone; write it as ...Z")
    return instant
