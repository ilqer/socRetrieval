"""One renderer, four profiles, three chunk units. Every arm that needs text calls this.

The render profile is the P5 ablation ladder: an arm that rendered its own text would make the
ladder mean something different for each arm, which is the confound the shared renderer exists to
remove.
"""

from __future__ import annotations

import pytest

from bakeoff.domain.chunking import ChunkingOptions, ChunkUnit, split_into_chunks
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.rendering import (
    FieldStyle,
    RenderProfile,
    TemplateUse,
    render_documents,
    render_event,
)
from bakeoff.domain.retrieval import ScoredDocument, event_ranking_from_documents
from event_builders import make_event

RAW_ONLY = RenderProfile(field_style=FieldStyle.RAW_ONLY, template_use=TemplateUse.RAW)


def test_the_raw_profile_is_the_raw_line_and_nothing_else() -> None:
    event = make_event("auth:1", message="Accepted password for alice from 10.1.0.15")

    assert render_event(event, RAW_ONLY) == "Accepted password for alice from 10.1.0.15"


def test_the_field_block_names_its_fields_and_precedes_the_raw_line() -> None:
    event = make_event("auth:1", user="alice", process="sshd", source_ip="10.1.0.15")
    profile = RenderProfile(
        field_style=FieldStyle.NORMALISED_FIELDS_THEN_RAW, template_use=TemplateUse.RAW
    )

    rendered = render_event(event, profile)

    assert "host_name=intranet" in rendered
    assert "user_name=alice" in rendered
    assert "source_ip=10.1.0.15" in rendered
    assert rendered.endswith("message")


def test_the_field_block_leaves_out_what_the_event_does_not_have() -> None:
    """An absent value is the empty string in the store; rendering it adds a token that says so."""
    event = make_event("auth:1", user="", process="")
    profile = RenderProfile(
        field_style=FieldStyle.NORMALISED_FIELDS_THEN_RAW, template_use=TemplateUse.RAW
    )

    rendered = render_event(event, profile)

    assert "user_name=" not in rendered
    assert "process_name=" not in rendered


def test_the_field_block_carries_no_message_or_raw_line_of_its_own() -> None:
    """Those two are the text the template-use axis replaces, or the ladder is not an ablation."""
    event = make_event(
        "auth:1",
        message="Accepted password",
        template_id="t1",
        template_text="Accepted <*>",
    )
    profile = RenderProfile(
        field_style=FieldStyle.NORMALISED_FIELDS_THEN_RAW, template_use=TemplateUse.TEMPLATE_ONLY
    )

    rendered = render_event(event, profile)

    assert "Accepted password" not in rendered
    assert "template_id=t1" in rendered


def test_the_ladder_adds_the_template_then_drops_the_raw_line() -> None:
    event = make_event(
        "auth:1",
        message="Accepted password for alice",
        template_id="t1",
        template_text="Accepted password for <*>",
        template_parameters=("alice",),
    )

    def rendered(use: TemplateUse) -> str:
        return render_event(event, RenderProfile(field_style=FieldStyle.RAW_ONLY, template_use=use))

    assert rendered(TemplateUse.RAW) == "Accepted password for alice"
    assert rendered(TemplateUse.RAW_PLUS_TEMPLATE) == (
        "Accepted password for alice\nAccepted password for <*>"
    )
    assert rendered(TemplateUse.TEMPLATE_PLUS_PARAMS) == "Accepted password for <*>\nalice"
    assert rendered(TemplateUse.TEMPLATE_ONLY) == "Accepted password for <*>"


def test_a_template_profile_on_an_unmined_event_is_refused() -> None:
    """Rendering it as the empty string would make a whole arm quietly index nothing."""
    event = make_event("auth:1", message="Accepted password for alice")
    profile = RenderProfile(field_style=FieldStyle.RAW_ONLY, template_use=TemplateUse.TEMPLATE_ONLY)

    with pytest.raises(InvalidConfigurationError, match="template"):
        render_event(event, profile)


def test_the_profile_and_the_chunk_unit_come_from_the_protocol(
    protocol: ProtocolConstants,
) -> None:
    profile = RenderProfile.from_protocol(protocol)
    chunking = ChunkingOptions.from_protocol(protocol)

    assert profile.template_use is TemplateUse.RAW
    assert profile.field_style is FieldStyle.NORMALISED_FIELDS_THEN_RAW
    assert chunking.unit is ChunkUnit.NORMALISED_EVENT
    assert chunking.fixed_window_lines == protocol.require_integer("chunking.fixed_window_lines")


def test_one_event_per_chunk_makes_the_document_the_event(protocol: ProtocolConstants) -> None:
    events = [make_event(f"auth:{index}", f"09:0{index}:00") for index in range(3)]

    chunks = split_into_chunks(events, ChunkingOptions.from_protocol(protocol))

    assert [chunk.document_id for chunk in chunks] == ["auth:0", "auth:1", "auth:2"]
    assert [chunk.event_ids for chunk in chunks] == [("auth:0",), ("auth:1",), ("auth:2",)]


def test_a_session_window_chunk_holds_every_event_of_the_window(
    protocol: ProtocolConstants,
) -> None:
    same_session = [
        make_event("auth:1", "09:00:00", user="alice", process="sshd"),
        make_event("auth:2", "09:01:00", user="alice", process="sshd"),
    ]
    after_the_gap = [make_event("auth:3", "09:30:00", user="alice", process="sshd")]
    elsewhere = [make_event("web:1", "09:00:30", host="web", user="bob", process="nginx")]

    chunks = split_into_chunks(
        same_session + after_the_gap + elsewhere,
        ChunkingOptions.from_protocol(protocol, unit=ChunkUnit.ENTITY_SESSION_WINDOW),
    )

    grouped = {chunk.document_id: chunk.event_ids for chunk in chunks}
    assert ("auth:1", "auth:2") in grouped.values()
    assert ("auth:3",) in grouped.values()
    assert ("web:1",) in grouped.values()


def test_a_session_window_chunk_never_reads_the_attack_label(
    protocol: ProtocolConstants,
) -> None:
    """Chunking on labels would hand the retriever the answer: one attack step, one document."""
    events = [
        make_event("auth:1", "09:00:00", user="alice", process="sshd"),
        make_event(
            "auth:2", "09:01:00", user="alice", process="sshd", run_id="r1", step_label="T1110"
        ),
        make_event("auth:3", "09:02:00", user="alice", process="sshd"),
    ]

    chunks = split_into_chunks(
        events, ChunkingOptions.from_protocol(protocol, unit=ChunkUnit.ENTITY_SESSION_WINDOW)
    )

    assert len(chunks) == 1
    assert chunks[0].event_ids == ("auth:1", "auth:2", "auth:3")


def test_fixed_windows_overlap_by_the_protocol_number_of_lines(
    protocol: ProtocolConstants,
) -> None:
    events = [make_event(f"auth:{index:02d}", f"09:{index:02d}:00") for index in range(30)]
    options = ChunkingOptions.from_protocol(protocol, unit=ChunkUnit.FIXED_LINE_WINDOW)

    chunks = split_into_chunks(events, options)

    assert len(chunks[0].event_ids) == options.fixed_window_lines
    assert chunks[0].event_ids[0] == "auth:00"
    # The second window starts `overlap` lines before the first one ended, so a chain that
    # straddles a boundary is not cut in half by the windowing alone.
    assert (
        chunks[1].event_ids[0]
        == f"auth:{options.fixed_window_lines - options.fixed_window_overlap_lines:02d}"
    )
    assert {event_id for chunk in chunks for event_id in chunk.event_ids} == {
        event.event_id for event in events
    }


def test_a_document_hit_expands_into_every_event_the_document_holds() -> None:
    """Gold is event identifiers, so a chunk that scores has to name the events it stands for."""
    event_ids_by_document = {"d1": ("auth:1", "auth:2"), "d2": ("auth:3",)}
    scored = (ScoredDocument("d2", 9.0), ScoredDocument("d1", 4.0))

    ranked = event_ranking_from_documents(scored, event_ids_by_document)

    assert [item.event_id for item in ranked] == ["auth:3", "auth:1", "auth:2"]
    assert [item.score for item in ranked] == [9.0, 4.0, 4.0]


def test_an_event_reached_by_two_documents_keeps_its_best_rank() -> None:
    event_ids_by_document = {"d1": ("auth:1", "auth:2"), "d2": ("auth:2", "auth:9")}
    scored = (ScoredDocument("d1", 9.0), ScoredDocument("d2", 4.0))

    ranked = event_ranking_from_documents(scored, event_ids_by_document)

    assert [item.event_id for item in ranked] == ["auth:1", "auth:2", "auth:9"]


def test_rendering_documents_joins_the_events_of_a_chunk(protocol: ProtocolConstants) -> None:
    events = [
        make_event("auth:1", "09:00:00", message="first", user="alice", process="sshd"),
        make_event("auth:2", "09:01:00", message="second", user="alice", process="sshd"),
    ]

    documents = render_documents(
        events,
        RAW_ONLY,
        ChunkingOptions.from_protocol(protocol, unit=ChunkUnit.ENTITY_SESSION_WINDOW),
    )

    assert len(documents) == 1
    assert documents[0].text == "first\nsecond"
    assert documents[0].event_ids == ("auth:1", "auth:2")
    assert documents[0].as_indexed_document().text == documents[0].text
