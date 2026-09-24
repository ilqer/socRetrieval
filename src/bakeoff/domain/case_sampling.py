"""Mode E's stratified subset of a cell's reporting split (ARCHITECTURE 6.2, BUILD-PLAN risks).

Every mode-E case costs a generation, so mode E runs on a subset while every mode-R sweep stays
complete. The subset keeps each stratum's share of the cell, and never loses a stratum the cell
holds: the verdict scorer refuses a cell with no attack to miss or nothing to cry wolf at, and a
subset that drew one out would read as that refusal rather than as a sample.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from enum import Enum

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.verdicts import VerdictClassification


class CaseStratum(Enum):
    ANSWERABLE_MALICIOUS = "answerable_malicious"
    ANSWERABLE_BENIGN = "answerable_benign"
    NULL = "null"


def stratum_of(query: EvaluationQuery) -> CaseStratum:
    if query.expected.should_abstain:
        return CaseStratum.NULL
    if query.expected.classification is VerdictClassification.MALICIOUS:
        return CaseStratum.ANSWERABLE_MALICIOUS
    return CaseStratum.ANSWERABLE_BENIGN


def draw_stratified_cases(
    queries: Sequence[EvaluationQuery], case_count: int, seed: int, draw_name: str
) -> tuple[EvaluationQuery, ...]:
    """At most `case_count` queries, in identifier order, drawn per stratum with a named seed.

    Each stratum takes its share by largest remainder, after one case for every stratum present,
    so a small stratum survives a small draw. The generator is seeded from `seed` and `draw_name`
    (the cell), so one cell's draw does not move when another cell's does.
    """
    if case_count < 1:
        raise InvalidConfigurationError("a mode-E subset holds at least one case")
    ordered = sorted(queries, key=lambda query: query.query_id)
    if case_count >= len(ordered):
        return tuple(ordered)
    by_stratum = {
        stratum: [query for query in ordered if stratum_of(query) is stratum]
        for stratum in CaseStratum
    }
    present = [stratum for stratum in CaseStratum if by_stratum[stratum]]
    if case_count < len(present):
        raise InvalidConfigurationError(
            f"{draw_name}: {case_count} cases cannot hold one of each of {len(present)} strata"
        )
    counts = _allocate(
        {stratum: len(by_stratum[stratum]) for stratum in present}, case_count, len(ordered)
    )
    drawn: list[EvaluationQuery] = []
    for stratum in present:
        members = list(by_stratum[stratum])
        random.Random(f"{seed}/{draw_name}/{stratum.value}").shuffle(members)
        drawn += members[: counts[stratum]]
    return tuple(sorted(drawn, key=lambda query: query.query_id))


def _allocate(
    size_by_stratum: dict[CaseStratum, int], case_count: int, total: int
) -> dict[CaseStratum, int]:
    counts = dict.fromkeys(size_by_stratum, 1)
    remaining = case_count - len(counts)
    shares = {
        stratum: max(0.0, case_count * size / total - 1)
        for stratum, size in size_by_stratum.items()
    }
    for stratum, share in shares.items():
        extra = min(int(share), size_by_stratum[stratum] - counts[stratum], remaining)
        counts[stratum] += extra
        remaining -= extra
    by_remainder = sorted(shares, key=lambda stratum: (-(shares[stratum] % 1), stratum.value))
    while remaining > 0:
        grew = False
        for stratum in by_remainder:
            if remaining > 0 and counts[stratum] < size_by_stratum[stratum]:
                counts[stratum] += 1
                remaining -= 1
                grew = True
        if not grew:
            break
    return counts
