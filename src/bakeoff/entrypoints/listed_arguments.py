"""How every command reads a comma-separated option, so `a,b,` means the same everywhere."""

from __future__ import annotations


def comma_separated(listed: str) -> tuple[str, ...]:
    """The items in order, stripped; an empty item, as a trailing comma leaves, is dropped."""
    return tuple(item.strip() for item in listed.split(",") if item.strip())
