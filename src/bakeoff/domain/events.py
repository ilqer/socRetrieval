from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime
from typing import Final

from bakeoff.domain.errors import InvalidConfigurationError


@dataclass(frozen=True, slots=True)
class EventEntities:
    host_name: str
    user_name: str
    process_name: str
    source_ip: str
    destination_ip: str
    file_hash: str


@dataclass(frozen=True, slots=True)
class EventLabels:
    """Present only on attack-labelled events, so its absence is the benign case."""

    run_id: str
    step_label: str


@dataclass(frozen=True, slots=True)
class EventTemplate:
    """The mined template behind an event's identifier, and the values masked out of the line.

    Carried on the event rather than in a table keyed by template identifier: the no-op miner of
    the Drain3 ablation gives every message the same identifier and its own text, so that mapping
    is not a function and a side table would collapse the control arm into one template.
    """

    text: str
    parameters: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TemplateAssignment:
    template_id: str
    template: str
    parameters: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NormalizedEvent:
    event_id: str
    timestamp_utc: datetime
    source_system: str
    severity: str
    message: str
    raw_line: str
    entities: EventEntities
    template_id: str | None = None
    labels: EventLabels | None = None
    template: EventTemplate | None = None

    def __post_init__(self) -> None:
        if not self.event_id:
            raise InvalidConfigurationError("an event needs an identifier")
        if self.timestamp_utc.tzinfo is None:
            raise InvalidConfigurationError(f"{self.event_id}: timestamp carries no timezone")
        # An identifier whose text is absent renders as the empty string and is indistinguishable
        # from an event nobody mined, so the two are written and read together or not at all.
        if (self.template is None) != (self.template_id is None):
            raise InvalidConfigurationError(
                f"{self.event_id}: a template identifier and its text are stored together"
            )

    @property
    def is_attack_labelled(self) -> bool:
        return self.labels is not None


def _queryable_field_names() -> tuple[str, ...]:
    structural = {"entities", "labels", "template"}
    own = tuple(field.name for field in fields(NormalizedEvent) if field.name not in structural)
    entity = tuple(field.name for field in fields(EventEntities))
    return own + entity


TIMESTAMP_FIELD_NAME: Final = "timestamp_utc"

NORMALISED_FIELD_NAMES: Final[tuple[str, ...]] = _queryable_field_names()
"""The one field list. The normalizer, the predicate evaluator, the text renderer, the event store
schema and the single-field shortcut classifier all read it from here rather than restating it."""

ENTITY_FIELD_NAMES: Final = frozenset(field.name for field in fields(EventEntities))


def field_value_of(event: NormalizedEvent, field_name: str) -> str:
    """One normalised field, as text. The one reader, for the same reason as the one field list.

    An absent value is the empty string, which is how the store and the entity fields already
    spell it, so a missing template identifier equals "" and differs from everything else.
    """
    if field_name == TIMESTAMP_FIELD_NAME:
        return event.timestamp_utc.isoformat()
    if field_name in ENTITY_FIELD_NAMES:
        return str(getattr(event.entities, field_name))
    return str(getattr(event, field_name) or "")


@dataclass(frozen=True, slots=True)
class CorpusSlice:
    """One immutable rung of one corpus, identified by everything that makes it reproducible."""

    corpus_id: str
    rung_size: int
    subsample_seed: int
    manifest_hash: str
    event_count: int

    def __post_init__(self) -> None:
        if self.rung_size <= 0:
            raise InvalidConfigurationError(f"{self.corpus_id}: rung size must be positive")
        if self.event_count > self.rung_size:
            raise InvalidConfigurationError(
                f"{self.corpus_id}: {self.event_count} events exceed the {self.rung_size} rung"
            )

    @property
    def slice_id(self) -> str:
        return f"{self.corpus_id}@{self.rung_size}#{self.subsample_seed}"
