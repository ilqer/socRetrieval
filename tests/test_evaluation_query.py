"""A query carries exactly the evidence its class is defined by (ARCHITECTURE.md section 5.2)."""

from __future__ import annotations

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import QueryClass, SeedIncident
from query_builders import equals_predicate, make_query

SEED = SeedIncident(run_id="r1", event_ids=("e1",), step_labels=("T1",))


def test_a_point_lookup_with_a_predicate_and_no_seed_is_accepted() -> None:
    assert make_query("PL-1", QueryClass.POINT_LOOKUP).seed is None


@pytest.mark.parametrize("query_class", [QueryClass.PRECEDENT, QueryClass.CHAIN])
def test_a_seeded_class_with_no_predicate_is_accepted(query_class: QueryClass) -> None:
    assert make_query("Q-1", query_class).predicate is None


def test_a_point_lookup_carrying_a_seed_is_refused() -> None:
    """Gold ignores the seed but bedrock pins its events, so the stray seed would not be inert."""
    with pytest.raises(InvalidConfigurationError, match="seed"):
        make_query("PL-1", QueryClass.POINT_LOOKUP, seed=SEED)


@pytest.mark.parametrize("query_class", [QueryClass.PRECEDENT, QueryClass.CHAIN])
def test_a_seeded_class_carrying_a_predicate_is_refused(query_class: QueryClass) -> None:
    """Gold ignores the predicate, so a leftover one would mislead its author about the answer."""
    with pytest.raises(InvalidConfigurationError, match="predicate"):
        make_query("Q-1", query_class, predicate=equals_predicate("user_name", "alice"))
