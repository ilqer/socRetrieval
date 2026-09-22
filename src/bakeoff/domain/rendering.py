"""The one renderer. Every arm that needs event text calls this and none writes its own.

Two protocol knobs decide what a document says, and they are orthogonal, so the profile carries
both rather than flattening them into one enumeration (ARCHITECTURE.md section 19):

    serialisation.event_rendering   whether the normalised fields precede the text
    template_mining.index_use       what the text is made of: the P5 ablation ladder

An arm that rendered its own text would make the ladder mean something different for each arm,
which is exactly the confound the ladder exists to measure.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Final

from bakeoff.domain.chunking import ChunkingOptions, split_into_chunks
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import (
    NORMALISED_FIELD_NAMES,
    NormalizedEvent,
    field_value_of,
)
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.retrieval import IndexedDocument

TEXT_FIELD_NAMES: Final = ("message", "raw_line")
"""The two fields the ladder replaces. Rendering them inside the field block as well would leave
the raw text in place under `template_only`, and the ablation would measure nothing."""

RENDERED_FIELD_NAMES: Final[tuple[str, ...]] = tuple(
    name for name in NORMALISED_FIELD_NAMES if name not in TEXT_FIELD_NAMES
)
"""Derived from the one field list, so a renamed field cannot make the renderer and the store
disagree about what a document holds."""


class FieldStyle(Enum):
    RAW_ONLY = "raw_only"
    NORMALISED_FIELDS_THEN_RAW = "normalised_fields_then_raw"


class TemplateUse(Enum):
    """The P5 ablation ladder, spelled as `template_mining.index_use` sweeps it."""

    RAW = "raw"
    RAW_PLUS_TEMPLATE = "raw_plus_template"
    TEMPLATE_PLUS_PARAMS = "template_plus_params"
    TEMPLATE_ONLY = "template_only"


_FIELD_STYLE_BY_PROTOCOL_VALUE: Final[dict[str, FieldStyle]] = {
    style.value: style for style in FieldStyle
} | {
    # The frozen value spells out the choice its own sweep set names in short. One choice, two
    # spellings, so both are read here rather than becoming two enum members that mean one thing.
    "key_value_fields_in_fixed_order_then_raw_line": FieldStyle.NORMALISED_FIELDS_THEN_RAW
}

_TEMPLATE_USE_BY_PROTOCOL_VALUE: Final[dict[str, TemplateUse]] = {
    use.value: use for use in TemplateUse
} | {
    # template_mining.index_use is frozen at a value that is not in its own sweep set. It states
    # the ladder's invariant - never replace the raw text - rather than naming a rung, so it reads
    # as the first rung. Whether it also means the masked parameters belong in the field block is
    # an open question; today they do not, and only the ladder carries template material.
    "add_template_id_and_params_as_fields": TemplateUse.RAW
}


@dataclass(frozen=True, slots=True)
class RenderProfile:
    field_style: FieldStyle
    template_use: TemplateUse

    @classmethod
    def from_protocol(
        cls,
        protocol: ProtocolConstants,
        field_style: FieldStyle | None = None,
        template_use: TemplateUse | None = None,
    ) -> RenderProfile:
        return cls(
            field_style=field_style
            or _require_known(
                _FIELD_STYLE_BY_PROTOCOL_VALUE,
                protocol.require_text("serialisation.event_rendering"),
                "serialisation.event_rendering",
            ),
            template_use=template_use
            or _require_known(
                _TEMPLATE_USE_BY_PROTOCOL_VALUE,
                protocol.require_text("template_mining.index_use"),
                "template_mining.index_use",
            ),
        )


@dataclass(frozen=True, slots=True)
class RenderedDocument:
    """One indexed document and the events it stands for, in time order."""

    document_id: str
    event_ids: tuple[str, ...]
    text: str

    def as_indexed_document(self) -> IndexedDocument:
        return IndexedDocument(document_id=self.document_id, text=self.text)


@dataclass(frozen=True, slots=True)
class RenderedRung:
    """A rung rendered once, in the three shapes every index-building arm needs it in.

    A1 through A4 differ in what they index, never in what they index *over*: the same chunks,
    the same rendering, the same expansion back to events. Holding that here keeps the difference
    between two arms to the index each one builds, which is what makes their comparison a
    measurement rather than a diff of two programs.
    """

    documents: tuple[RenderedDocument, ...]
    event_ids_by_document: Mapping[str, tuple[str, ...]]
    rendered_text_by_event_id: Mapping[str, str]

    @classmethod
    def of(
        cls,
        events: Sequence[NormalizedEvent],
        profile: RenderProfile,
        chunking: ChunkingOptions,
    ) -> RenderedRung:
        documents = render_documents(events, profile, chunking)
        return cls(
            documents=documents,
            event_ids_by_document={
                document.document_id: document.event_ids for document in documents
            },
            # Kept per event, not per document: the evidence block cites events, and a chunk
            # covering forty of them would hand the generator the same forty lines forty times.
            rendered_text_by_event_id={
                event.event_id: render_event(event, profile) for event in events
            },
        )

    @property
    def is_empty(self) -> bool:
        return not self.documents

    @property
    def texts(self) -> list[str]:
        return [document.text for document in self.documents]

    @property
    def document_ids(self) -> list[str]:
        return [document.document_id for document in self.documents]

    def indexed_documents(self) -> list[IndexedDocument]:
        return [document.as_indexed_document() for document in self.documents]

    def text_of(self, event_id: str) -> str:
        return self.rendered_text_by_event_id.get(event_id, "")


def render_documents(
    events: Iterable[NormalizedEvent], profile: RenderProfile, chunking: ChunkingOptions
) -> tuple[RenderedDocument, ...]:
    """Cuts a rung into chunks and renders each one, in the order the chunks open."""
    return tuple(
        RenderedDocument(
            document_id=chunk.document_id,
            event_ids=chunk.event_ids,
            text="\n".join(render_event(event, profile) for event in chunk.events),
        )
        for chunk in split_into_chunks(events, chunking)
    )


def render_event(event: NormalizedEvent, profile: RenderProfile) -> str:
    """One event as the text an index sees."""
    body = _render_text(event, profile.template_use)
    if profile.field_style is FieldStyle.RAW_ONLY:
        return body
    fields = _render_field_block(event)
    return f"{fields}\n{body}" if fields else body


def _render_field_block(event: NormalizedEvent) -> str:
    """The normalised fields an event actually has, in the one frozen order.

    An absent value is the empty string in the store; rendering `user_name=` would add a token
    that says only that the field exists, in every document that lacks it.
    """
    return " ".join(
        f"{name}={value}" for name in RENDERED_FIELD_NAMES if (value := field_value_of(event, name))
    )


def _render_text(event: NormalizedEvent, use: TemplateUse) -> str:
    if use is TemplateUse.RAW:
        return event.raw_line
    template = event.template
    if template is None:
        raise InvalidConfigurationError(
            f"{event.event_id}: the {use.value} profile needs a template and this event was "
            "never mined; rebuild the slice with a template miner"
        )
    if use is TemplateUse.RAW_PLUS_TEMPLATE:
        return f"{event.raw_line}\n{template.text}"
    if use is TemplateUse.TEMPLATE_PLUS_PARAMS:
        parameters = " ".join(template.parameters)
        return f"{template.text}\n{parameters}" if parameters else template.text
    return template.text


def _require_known[T](known: dict[str, T], value: str, path: str) -> T:
    try:
        return known[value]
    except KeyError as unknown:
        raise InvalidConfigurationError(
            f"{path} is {value!r}, which names no rendering choice; the choices are {sorted(known)}"
        ) from unknown
