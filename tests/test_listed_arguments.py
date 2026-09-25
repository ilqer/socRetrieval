from __future__ import annotations

from bakeoff.entrypoints.listed_arguments import comma_separated


def test_items_are_stripped_and_kept_in_order() -> None:
    assert comma_separated(" a4_rerank, a1_bm25 ") == ("a4_rerank", "a1_bm25")


def test_a_trailing_comma_or_an_empty_item_adds_nothing() -> None:
    assert comma_separated("10000,") == ("10000",)
    assert comma_separated("PL-0164,,PL-0075") == ("PL-0164", "PL-0075")
    assert comma_separated("") == ()
