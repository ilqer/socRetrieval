"""S3 of control C3: does one normalised field give the attack label away on its own?

A field above the protocol's threshold is contaminated, and any control fed that field is
measuring the corpus's bookkeeping rather than detection (protocol
`shortcut_check.single_field_accuracy_flag`). Flagged fields are reported, never deleted: every
table reports with and without the flagged stratum (`shortcut_check.flagged_queries_are_deleted`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

from bakeoff.domain.events import NORMALISED_FIELD_NAMES, NormalizedEvent, field_value_of
from bakeoff.domain.protocol import ProtocolConstants

SINGLE_FIELD_ACCURACY_PATH = "shortcut_check.single_field_accuracy_flag"


def single_field_accuracy(events: Sequence[NormalizedEvent], field_name: str) -> float:
    """How often the dumbest possible classifier on this field alone gets the label right.

    It predicts, for each value of the field, whichever label that value carries most often. A
    stronger model could only do better, so this is a floor on how much the field leaks: above the
    threshold the field is contaminated whatever model is put on top of it.
    """
    if not events:
        return 0.0
    labels_by_value: dict[str, Counter[bool]] = defaultdict(Counter)
    for event in events:
        labels_by_value[field_value_of(event, field_name)][event.is_attack_labelled] += 1
    correct = sum(counts.most_common(1)[0][1] for counts in labels_by_value.values())
    return correct / len(events)


def contaminated_field_names(
    events: Sequence[NormalizedEvent], protocol: ProtocolConstants
) -> tuple[str, ...]:
    """Every normalised field that predicts the label better than the protocol allows.

    A rung holding one label only is not probed: there every field predicts perfectly and none of
    that is evidence about any field.
    """
    if len({event.is_attack_labelled for event in events}) < 2:
        return ()
    threshold = protocol.require_decimal(SINGLE_FIELD_ACCURACY_PATH)
    return tuple(
        field_name
        for field_name in NORMALISED_FIELD_NAMES
        if single_field_accuracy(events, field_name) > threshold
    )
