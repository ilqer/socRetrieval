"""Both miners sit behind one port, because the with-and-without ablation is the point."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from bakeoff.adapters.drain3_template_miner import Drain3Options, Drain3TemplateMiner
from bakeoff.adapters.fixture_corpus_loader import FixtureCorpusLoader
from bakeoff.adapters.no_op_template_miner import NO_TEMPLATE_ID, NoOpTemplateMiner
from bakeoff.application.ports import TemplateMiner
from bakeoff.application.template_annotation import annotate_with_templates
from bakeoff.domain.protocol import ProtocolConstants

ALICE = "Accepted password for alice from 10.1.0.15 port 51102 ssh2"
BOB = "Accepted password for bob from 10.1.0.22 port 49220 ssh2"
CAROL = "Accepted publickey for carol from 10.1.0.31 port 52880 ssh2"
FAILED = "Failed password for invalid user admin from 203.0.113.44 port 40122 ssh2"


@pytest.fixture
def drain_options(protocol: ProtocolConstants) -> Drain3Options:
    return Drain3Options.from_protocol(protocol)


def trained(miner: TemplateMiner, *messages: str) -> TemplateMiner:
    for message in messages:
        miner.mine(message)
    return miner


def test_no_op_returns_the_message_as_its_own_template() -> None:
    assignment = NoOpTemplateMiner().mine(ALICE)

    assert assignment.template == ALICE
    assert assignment.template_id == NO_TEMPLATE_ID
    assert assignment.parameters == ()


def test_lines_of_one_shape_share_a_template_once_the_miner_has_seen_them_all(
    protocol: ProtocolConstants, drain_options: Drain3Options
) -> None:
    miner = trained(Drain3TemplateMiner(drain_options, protocol.template_masks), ALICE, BOB)

    alice = miner.mine(ALICE)
    bob = miner.mine(BOB)

    assert alice.template_id == bob.template_id
    assert alice.template == "Accepted password for <*> from <IP> port <NUM> ssh2"


def test_the_varying_token_is_reported_as_a_parameter(
    protocol: ProtocolConstants, drain_options: Drain3Options
) -> None:
    miner = trained(Drain3TemplateMiner(drain_options, protocol.template_masks), ALICE, BOB)

    assert miner.mine(BOB).parameters == ("bob",)


def test_lines_of_a_different_shape_get_a_different_template(
    protocol: ProtocolConstants, drain_options: Drain3Options
) -> None:
    miner = trained(Drain3TemplateMiner(drain_options, protocol.template_masks), ALICE, BOB, FAILED)

    assert miner.mine(FAILED).template_id != miner.mine(ALICE).template_id


def test_template_identifiers_do_not_depend_on_the_order_lines_arrived(
    protocol: ProtocolConstants, drain_options: Drain3Options
) -> None:
    forward = trained(
        Drain3TemplateMiner(drain_options, protocol.template_masks), ALICE, BOB, FAILED
    )
    backward = trained(
        Drain3TemplateMiner(drain_options, protocol.template_masks), FAILED, BOB, ALICE
    )

    assert forward.mine(ALICE).template_id == backward.mine(ALICE).template_id
    assert forward.mine(FAILED).template_id == backward.mine(FAILED).template_id


def test_the_configuration_hash_is_stable_and_tracks_every_setting(
    protocol: ProtocolConstants, drain_options: Drain3Options
) -> None:
    baseline = Drain3TemplateMiner(drain_options, protocol.template_masks)
    same = Drain3TemplateMiner(drain_options, protocol.template_masks)
    stricter = Drain3TemplateMiner(
        replace(drain_options, similarity_threshold=0.5), protocol.template_masks
    )
    deeper = Drain3TemplateMiner(replace(drain_options, tree_depth=5), protocol.template_masks)
    reordered = Drain3TemplateMiner(drain_options, tuple(reversed(protocol.template_masks)))

    assert baseline.configuration_hash == same.configuration_hash
    hashes = {
        baseline.configuration_hash,
        stricter.configuration_hash,
        deeper.configuration_hash,
        reordered.configuration_hash,
        NoOpTemplateMiner().configuration_hash,
    }
    assert len(hashes) == 5


def test_options_start_from_the_frozen_protocol_values(
    protocol: ProtocolConstants, drain_options: Drain3Options
) -> None:
    assert drain_options.similarity_threshold == protocol.require_decimal(
        "template_mining.similarity_threshold"
    )
    assert drain_options.tree_depth == protocol.require_integer("template_mining.tree_depth")
    assert drain_options.max_children == protocol.require_integer("template_mining.max_children")


def test_annotation_adds_a_template_field_and_never_touches_the_raw_text(
    fixture_root: Path, protocol: ProtocolConstants, drain_options: Drain3Options
) -> None:
    events = tuple(FixtureCorpusLoader().load(fixture_root / "corpus"))

    annotated = annotate_with_templates(
        events, Drain3TemplateMiner(drain_options, protocol.template_masks)
    )

    assert len(annotated) == len(events)
    for before, after in zip(events, annotated, strict=True):
        assert after.raw_line == before.raw_line
        assert after.message == before.message
        assert after.template_id is not None
    assert len({event.template_id for event in annotated}) < len(events)


def test_annotation_gives_every_login_of_one_shape_the_same_final_template(
    fixture_root: Path, protocol: ProtocolConstants, drain_options: Drain3Options
) -> None:
    """The first login is seen before the miner has generalised, so one pass would mislabel it."""
    events = tuple(FixtureCorpusLoader().load(fixture_root / "corpus"))

    annotated = annotate_with_templates(
        events, Drain3TemplateMiner(drain_options, protocol.template_masks)
    )

    password_logins = {
        event.template_id
        for event in annotated
        if event.source_system == "auth" and event.message.startswith("Accepted password")
    }
    assert len(password_logins) == 1


def test_annotation_with_the_no_op_miner_keeps_every_event_distinguishable_by_text(
    fixture_root: Path,
) -> None:
    events = tuple(FixtureCorpusLoader().load(fixture_root / "corpus"))

    annotated = annotate_with_templates(events, NoOpTemplateMiner())

    assert {event.template_id for event in annotated} == {NO_TEMPLATE_ID}
    assert all(
        event.raw_line == original.raw_line
        for event, original in zip(annotated, events, strict=True)
    )
    # Every message is its own template under the no-op miner, so identifier-to-text is not a
    # function: the text has to live on the event or this ablation arm renders as one template.
    assert len({event.template.text for event in annotated if event.template}) == len(
        {event.message for event in events}
    )


def test_annotation_keeps_the_template_text_and_the_parameters_it_masked(
    fixture_root: Path, protocol: ProtocolConstants, drain_options: Drain3Options
) -> None:
    """The template_plus_params and template_only render profiles are made of exactly this."""
    events = tuple(FixtureCorpusLoader().load(fixture_root / "corpus"))

    annotated = annotate_with_templates(
        events, Drain3TemplateMiner(drain_options, protocol.template_masks)
    )

    logins = [event for event in annotated if event.message.startswith("Accepted password")]
    assert logins
    for login in logins:
        assert login.template is not None
        assert "<*>" in login.template.text or "<" in login.template.text
        assert login.template.parameters
