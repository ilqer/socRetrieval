"""C3's two checks on the ground truth: what the corpus and the queries give away before any arm
runs (protocol 4.3, `shortcut_check.*`).

S1 and S2 rank the rung and sit with the arms (`adapters/shortcut_arms.py`). These two rank
nothing and have no Recall@10 to hold against the best arm's, so they are not arms:

- **S3, single-field classifier.** Does one normalised field give the attack label away on its
  own? A field above `shortcut_check.single_field_accuracy_flag` is contaminated, and any control
  fed it is measuring the corpus's bookkeeping rather than detection.
- **S4, attack-only tokens.** Does a query's text hold a term that only attack-labelled events
  hold, such as a testbed's fixed attacker address? The protocol sets no threshold: it reports
  the fraction and scores those queries as a stratum of their own.

Unlike S1 and S2, both read the attack labels, because the labels are what they check. Flagged
fields and flagged queries are reported, never deleted: every table reports with and without the
flagged stratum (`shortcut_check.flagged_queries_are_deleted`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import (
    NORMALISED_FIELD_NAMES,
    CorpusSlice,
    NormalizedEvent,
    field_value_of,
)
from bakeoff.domain.lexical_tokenising import TokenisingOptions, tokenise
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.rendering import RenderProfile, render_event
from bakeoff.domain.session_features import chronological_cut, chronological_train_share

SINGLE_FIELD_ACCURACY_PATH = "shortcut_check.single_field_accuracy_flag"


@dataclass(frozen=True, slots=True)
class SingleFieldProbe:
    """S3 measured on one rung: how often each normalised field alone gets an event's attack label
    right on the rung's later events, having been fitted on its earlier ones.

    Each field's classifier is the dumbest there is: every value answers the label it carried most
    often while fitting. A stronger model could only do better, so this is a floor on how much a
    field leaks. A value never seen while fitting answers the no-field label, which is why a field
    unique to each event scores exactly what no field scores rather than a perfect 1.0.
    """

    train_share: float
    judged_event_count: int
    no_field_accuracy: float
    """The same classifier with its field taken away: the fitted side's commoner label, answered
    for every judged event. What the class balance of the later events scores on its own."""
    accuracy_by_field_name: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class SingleFieldCheck:
    """S3 against the protocol's flag (`shortcut_check.single_field_accuracy_flag`)."""

    probe: SingleFieldProbe
    accuracy_flag: float

    @classmethod
    def of(cls, events: Sequence[NormalizedEvent], protocol: ProtocolConstants) -> SingleFieldCheck:
        return cls(
            probe=probe_single_fields(events, chronological_train_share(protocol)),
            accuracy_flag=protocol.require_decimal(SINGLE_FIELD_ACCURACY_PATH),
        )

    @property
    def contaminated_field_names(self) -> tuple[str, ...]:
        """Every field above the flag that also beats answering with no field at all.

        Accuracy alone would flag every field of an imbalanced rung: where 87% of the judged
        events are benign, answering benign for each of them clears 70% having read nothing. The
        survey the flag is taken from warns of exactly that base rate [2502.06688, section 6.3],
        so a field is contaminated only where it knows more than the class balance does. A rung
        holding one label is the extreme case: every field scores 1.0, and so does no field.
        """
        return tuple(
            field_name
            for field_name, accuracy in self.probe.accuracy_by_field_name.items()
            if accuracy > self.accuracy_flag and accuracy > self.probe.no_field_accuracy
        )


def probe_single_fields(events: Sequence[NormalizedEvent], train_share: float) -> SingleFieldProbe:
    """Every normalised field's classifier, fitted on the earlier events and judged on the later.

    Chronological, as S3 is written: judged on the events it was fitted on, a field whose value is
    unique to each event (its identifier, its raw line, its timestamp) memorises every label and
    scores 1.0 while predicting nothing about any event it has not seen.
    """
    in_time_order = sorted(events, key=lambda event: (event.timestamp_utc, event.event_id))
    cut = chronological_cut(len(in_time_order), train_share, "event")
    fitted_on, judged_on = in_time_order[:cut], in_time_order[cut:]
    # An evenly split fitted side answers benign, the verdict C1 gives when it has nothing to go on.
    no_field_label = _commoner_label(
        Counter(event.is_attack_labelled for event in fitted_on), on_a_tie=False
    )
    return SingleFieldProbe(
        train_share=train_share,
        judged_event_count=len(judged_on),
        no_field_accuracy=_accuracy(judged_on, lambda _event: no_field_label),
        accuracy_by_field_name={
            field_name: _accuracy(
                judged_on, _field_classifier(fitted_on, field_name, no_field_label)
            )
            for field_name in NORMALISED_FIELD_NAMES
        },
    )


def attack_only_terms(
    events: Iterable[NormalizedEvent], profile: RenderProfile, tokenising: TokenisingOptions
) -> frozenset[str]:
    """Every term that some attack-labelled event of the rung holds and no benign event does.

    Terms of the text an index is built from, rendered by the protocol's profile and cut by its
    tokeniser, because that is where a leaked term pays off: a query term only attack lines hold
    sends a lexical arm straight to the attack, whatever else the query says. Read per rung, since
    a term only attacks hold at 1k can turn up in a benign line at 100k.
    """
    attack_terms: set[str] = set()
    benign_terms: set[str] = set()
    for event in events:
        holder = attack_terms if event.is_attack_labelled else benign_terms
        holder.update(tokenise(render_event(event, profile), tokenising))
    return frozenset(attack_terms - benign_terms)


def leaked_terms(
    query_text: str, attack_only: frozenset[str], tokenising: TokenisingOptions
) -> tuple[str, ...]:
    """The attack-only terms a query's text holds, sorted; none means it leaks none.

    Every one counts, `and` as much as an attacker's address: whether a term was meant as a clue
    is nothing a tokeniser can know, and a lexical arm scores both alike. The terms are kept so
    that a reader can judge each one.
    """
    return tuple(sorted(set(tokenise(query_text, tokenising)) & attack_only))


@dataclass(frozen=True, slots=True)
class RungShortcutCheck:
    """S3 and S4 on one stored rung."""

    corpus_slice: CorpusSlice
    single_field_probe: SingleFieldProbe
    leaked_terms_by_query_id: Mapping[str, tuple[str, ...]]
    """Every query used at this rung, one that leaks nothing with no terms, so that a query the
    check never read is told apart from one it cleared."""

    @property
    def rung_size(self) -> int:
        return self.corpus_slice.rung_size


@dataclass(frozen=True, slots=True)
class GroundTruthShortcutCheck:
    """S3 and S4 on the stored rungs of one corpus, taken before any arm runs."""

    corpus_id: str
    protocol_version: str
    rungs: tuple[RungShortcutCheck, ...]

    def __post_init__(self) -> None:
        if not self.rungs:
            raise InvalidConfigurationError(
                f"{self.corpus_id}: a shortcut check covers at least one rung"
            )
        other_corpora = sorted(
            {rung.corpus_slice.corpus_id for rung in self.rungs} - {self.corpus_id}
        )
        if other_corpora:
            raise InvalidConfigurationError(
                f"the shortcut check of {self.corpus_id} holds rungs of {other_corpora}"
            )
        rung_sizes = [rung.rung_size for rung in self.rungs]
        if len(set(rung_sizes)) != len(rung_sizes):
            raise InvalidConfigurationError(
                f"the shortcut check of {self.corpus_id} holds a rung twice: {sorted(rung_sizes)}"
            )

    def at_rung(self, rung_size: int) -> RungShortcutCheck:
        for rung in self.rungs:
            if rung.rung_size == rung_size:
                return rung
        raise InvalidConfigurationError(
            f"the shortcut check of {self.corpus_id} covers rungs "
            f"{sorted(rung.rung_size for rung in self.rungs)}, not {rung_size}; take it again "
            "with `gold shortcuts` over every rung the runs measured"
        )


def _field_classifier(
    fitted_on: Sequence[NormalizedEvent], field_name: str, no_field_label: bool
) -> Callable[[NormalizedEvent], bool]:
    labels_by_value: dict[str, Counter[bool]] = defaultdict(Counter)
    for event in fitted_on:
        labels_by_value[field_value_of(event, field_name)][event.is_attack_labelled] += 1
    label_by_value = {
        value: _commoner_label(counts, on_a_tie=no_field_label)
        for value, counts in labels_by_value.items()
    }
    return lambda event: label_by_value.get(field_value_of(event, field_name), no_field_label)


def _commoner_label(counts: Counter[bool], *, on_a_tie: bool) -> bool:
    """Whether attack is the commoner label. A tie says nothing either way, so it answers what
    the caller answers when it knows nothing."""
    if counts[True] == counts[False]:
        return on_a_tie
    return counts[True] > counts[False]


def _accuracy(
    judged_on: Sequence[NormalizedEvent], classify: Callable[[NormalizedEvent], bool]
) -> float:
    return sum(classify(event) == event.is_attack_labelled for event in judged_on) / len(judged_on)
