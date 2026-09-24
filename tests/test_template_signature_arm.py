"""A7 end to end: a rung in the store, an anchor in, a ranked list of event ids out.

Against the fixture corpus mined by the real Drain3 miner, because a signature is made of the
templates it mines. The fixture holds one run, so every precedent in it is a null query; the
precedent the arm exists for is shown on two runs written by hand at the end.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from bakeoff.adapters.drain3_template_miner import Drain3Options, Drain3TemplateMiner
from bakeoff.adapters.fixture_corpus_loader import FixtureCorpusLoader
from bakeoff.adapters.in_memory_event_store import InMemoryEventStore
from bakeoff.adapters.sweep_plan_file import read_sweep_plan
from bakeoff.adapters.system_clock import SystemClock
from bakeoff.adapters.template_signature_arm import ARM_ID, TemplateSignatureArm
from bakeoff.application.arm_registry import ArmDependencies, build_arm, is_registered
from bakeoff.application.ports import LexicalIndex, VectorIndex
from bakeoff.application.template_annotation import annotate_with_templates
from bakeoff.domain.chunking import ChunkUnit
from bakeoff.domain.errors import IndexBuildError, InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice, NormalizedEvent
from bakeoff.domain.gold import compute_gold
from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import EvaluationQuery, QueryClass, SeedIncident
from event_builders import make_event
from fake_embedding_model import FakeEmbeddingModel
from fake_reranker import FakeReranker
from fake_token_counter import FakeTokenCounter
from query_builders import make_query

# The nine lines Drain3 mines into `Accepted <*> for <*> from <IP> port <NUM> ssh2`, in time order.
# auth:21 and auth:23 are the attacker's, and both name svc_backup.
ACCEPTED_LOGINS = (
    "auth:1",
    "auth:3",
    "auth:5",
    "auth:8",
    "auth:21",
    "auth:23",
    "auth:11",
    "auth:14",
    "auth:16",
)
EVENT_ALONE: dict[str, ProtocolValue] = {"example_scope": "anchor_event"}


def no_index(_options: Mapping[str, ProtocolValue]) -> LexicalIndex:
    raise AssertionError("A7 builds its own index over signatures; it asks for no lexical one")


def no_vector_index(_options: Mapping[str, ProtocolValue]) -> VectorIndex:
    raise AssertionError("A7 builds its own index over signatures; it asks for no vector one")


@pytest.fixture(scope="module")
def fixture_events(fixture_root: Path, protocol: ProtocolConstants) -> tuple[NormalizedEvent, ...]:
    miner = Drain3TemplateMiner(Drain3Options.from_protocol(protocol), protocol.template_masks)
    return annotate_with_templates(FixtureCorpusLoader().load(fixture_root / "corpus"), miner)


def slice_of(events: tuple[NormalizedEvent, ...]) -> CorpusSlice:
    return CorpusSlice(
        corpus_id="fixture",
        rung_size=max(len(events), 1),
        subsample_seed=1,
        manifest_hash="abc",
        event_count=len(events),
    )


def dependencies_of(
    protocol: ProtocolConstants, events: tuple[NormalizedEvent, ...]
) -> ArmDependencies:
    store = InMemoryEventStore()
    store.write(slice_of(events), events)
    return ArmDependencies(
        protocol=protocol,
        event_store=store,
        clock=SystemClock(),
        new_lexical_index=no_index,
        new_vector_index=no_vector_index,
        new_embedding_model=FakeEmbeddingModel,
        new_reranker=FakeReranker,
        new_token_counter=FakeTokenCounter,
    )


def indexed_arm(
    protocol: ProtocolConstants,
    events: tuple[NormalizedEvent, ...],
    options: Mapping[str, ProtocolValue],
) -> TemplateSignatureArm:
    arm = TemplateSignatureArm(dependencies_of(protocol, events), options)
    arm.index(slice_of(events))
    return arm


def anchored_on(event_id: str, query_class: QueryClass = QueryClass.PRECEDENT) -> EvaluationQuery:
    return make_query("q1", query_class, anchor_event_id=event_id)


def test_the_arm_is_registered_under_its_identifier() -> None:
    assert is_registered(ARM_ID)


def test_the_registry_builds_it_from_an_identifier_and_options(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    arm = build_arm(ARM_ID, dependencies_of(protocol, fixture_events), EVENT_ALONE)

    assert arm.arm_id == ARM_ID


def test_an_event_alone_finds_every_line_of_its_shape_and_lists_ties_in_time_order(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    arm = indexed_arm(protocol, fixture_events, EVENT_ALONE | {"exclude": "nothing"})

    result = arm.retrieve(anchored_on("auth:21"), depth=100)

    assert result.ranked_event_ids == ACCEPTED_LOGINS
    assert all(evidence.score == pytest.approx(1.0) for evidence in result.evidence)


def test_the_anchor_s_own_session_window_is_left_out_by_default(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    arm = indexed_arm(protocol, fixture_events, EVENT_ALONE)

    result = arm.retrieve(anchored_on("auth:21"), depth=100)

    assert result.ranked_event_ids == tuple(
        event_id for event_id in ACCEPTED_LOGINS if event_id != "auth:21"
    )


def test_the_session_window_lends_the_example_the_lines_around_the_anchor(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    """svc_backup's sudo (auth:22) and the process it started (process:5) share a session window.

    No other line has the sudo's shape, so the anchor alone finds only its own window, which is
    left out. The window's process line has the shape of process:6, the attacker's next hop.
    """
    alone = indexed_arm(protocol, fixture_events, EVENT_ALONE)
    with_its_window = indexed_arm(protocol, fixture_events, {})

    assert alone.retrieve(anchored_on("auth:22"), depth=100).ranked_event_ids == ()
    assert with_its_window.retrieve(anchored_on("auth:22"), depth=100).ranked_event_ids == (
        "process:6",
    )


def test_shared_parameters_pull_up_the_lines_of_the_same_incident(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    """auth:21 and auth:23 both name svc_backup, which two lines name and `password` six do."""
    arm = indexed_arm(protocol, fixture_events, EVENT_ALONE | {"include_parameters": True})

    result = arm.retrieve(anchored_on("auth:21"), depth=100)

    assert result.ranked_event_ids[0] == "auth:23"
    assert set(result.ranked_event_ids) == set(ACCEPTED_LOGINS) - {"auth:21"}


def test_an_example_nothing_else_resembles_finds_nothing_rather_than_the_rest_of_the_rung(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    """The exfiltration (auth:24) is the only line of its shape. Padding the list with the rest of
    the rung would let a gold event count as found on no signal whatever."""
    arm = indexed_arm(protocol, fixture_events, EVENT_ALONE | {"exclude": "nothing"})

    assert arm.retrieve(anchored_on("auth:24"), depth=100).ranked_event_ids == ("auth:24",)


def test_a_window_that_matched_names_every_event_inside_it(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    """Thirty-six events make two 25-line windows, and only the first holds auth:24's shape."""
    options = EVENT_ALONE | {"exclude": "nothing", "chunk_unit": ChunkUnit.FIXED_LINE_WINDOW.value}
    arm = indexed_arm(protocol, fixture_events, options)

    result = arm.retrieve(anchored_on("auth:24"), depth=100)

    first_window = sorted(fixture_events, key=lambda event: (event.timestamp_utc, event.event_id))
    assert result.ranked_event_ids == tuple(event.event_id for event in first_window[:25])


def test_a_document_is_what_the_chunk_unit_says_it_is(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    """Two of the fixture's session windows hold two events (a sudo and the process it started),
    so thirty-six events make thirty-four windows."""
    arm = TemplateSignatureArm(
        dependencies_of(protocol, fixture_events),
        {"chunk_unit": ChunkUnit.ENTITY_SESSION_WINDOW.value},
    )

    assert arm.index(slice_of(fixture_events)).document_count == 34


def test_it_never_reads_a_label(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    """The same rung with every label stripped must rank exactly as it did with them."""
    unlabelled = tuple(replace(event, labels=None) for event in fixture_events)
    for options in ({}, EVENT_ALONE | {"include_parameters": True, "exclude": "nothing"}):
        labelled_arm = indexed_arm(protocol, fixture_events, options)
        unlabelled_arm = indexed_arm(protocol, unlabelled, options)
        for anchor in ("auth:21", "auth:22", "process:6"):
            assert (
                labelled_arm.retrieve(anchored_on(anchor), depth=100).evidence
                == unlabelled_arm.retrieve(anchored_on(anchor), depth=100).evidence
            )


def test_an_anchor_the_rung_does_not_hold_retrieves_nothing(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    """Below its minimum rung a query's anchor may be absent; inventing a ranking would be worse."""
    arm = indexed_arm(protocol, fixture_events, {})

    assert arm.retrieve(anchored_on("auth:99"), depth=10).evidence == ()


def test_the_evidence_carries_each_event_s_own_rendered_text(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    arm = indexed_arm(protocol, fixture_events, EVENT_ALONE)

    result = arm.retrieve(anchored_on("auth:21"), depth=1)

    assert "Accepted password for alice from 10.1.0.15" in result.evidence[0].rendered_text


def test_the_list_is_ranked_from_one_and_cut_to_the_depth_asked_for(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    arm = indexed_arm(protocol, fixture_events, EVENT_ALONE)

    result = arm.retrieve(anchored_on("auth:21"), depth=3)

    assert [evidence.rank for evidence in result.evidence] == [1, 2, 3]


# Two hosts, one template: the anchor's own host holds a1 and a2, an hour apart, and b1 is
# elsewhere.
TWO_HOSTS = (
    make_event("a1", "09:00:00", host="web", process="sshd", template_id="accepted"),
    make_event("b1", "09:30:00", host="mail", process="sshd", template_id="accepted"),
    make_event("a2", "10:00:00", host="web", process="sshd", template_id="accepted"),
)


def test_leaving_out_the_anchor_s_host_leaves_out_everything_on_it(
    protocol: ProtocolConstants,
) -> None:
    by_session = indexed_arm(protocol, TWO_HOSTS, EVENT_ALONE)
    by_host = indexed_arm(protocol, TWO_HOSTS, EVENT_ALONE | {"exclude": "anchor_host"})

    assert by_session.retrieve(anchored_on("a1"), depth=10).ranked_event_ids == ("b1", "a2")
    assert by_host.retrieve(anchored_on("a1"), depth=10).ranked_event_ids == ("b1",)


def test_a_rare_template_in_the_example_outweighs_a_common_one(
    protocol: ProtocolConstants,
) -> None:
    """The anchor's window holds one line of a template the whole rung writes and one of a template
    only one other line writes. That other line is the closer match."""
    events = (
        make_event("x1", "09:00:00", process="cron", template_id="common"),
        make_event("x2", "09:01:00", process="cron", template_id="rare"),
        make_event("c1", "10:00:00", process="backup", template_id="common"),
        make_event("r1", "11:00:00", process="rsync", template_id="rare"),
        make_event("c2", "12:00:00", process="mailer", template_id="common"),
    )
    arm = indexed_arm(protocol, events, {})

    assert arm.retrieve(anchored_on("x1"), depth=10).ranked_event_ids == ("r1", "c1", "c2")


def test_an_unmined_rung_is_refused_by_name(protocol: ProtocolConstants) -> None:
    unmined = (make_event("e1", "09:00:00"),)
    arm = TemplateSignatureArm(dependencies_of(protocol, unmined), {})

    with pytest.raises(IndexBuildError, match="never mined"):
        arm.index(slice_of(unmined))


def test_an_empty_rung_is_refused_by_name(protocol: ProtocolConstants) -> None:
    arm = TemplateSignatureArm(dependencies_of(protocol, ()), {})

    with pytest.raises(IndexBuildError, match="holds no events"):
        arm.index(slice_of(()))


def test_retrieving_before_indexing_says_so(
    protocol: ProtocolConstants, fixture_events: tuple[NormalizedEvent, ...]
) -> None:
    arm = TemplateSignatureArm(dependencies_of(protocol, fixture_events), {})

    with pytest.raises(IndexBuildError, match="before index"):
        arm.retrieve(anchored_on("auth:21"), depth=5)


@pytest.mark.parametrize(
    ("options", "refusal"),
    [
        ({"chunk_unit": "per_paragraph"}, "chunk_unit"),
        ({"example_scope": "whole_run"}, "example_scope"),
        ({"exclude": "earlier_events"}, "exclude"),
        ({"include_parameters": "yes"}, "include_parameters"),
    ],
)
def test_an_option_set_to_something_that_is_not_a_choice_is_refused(
    protocol: ProtocolConstants,
    fixture_events: tuple[NormalizedEvent, ...],
    options: Mapping[str, ProtocolValue],
    refusal: str,
) -> None:
    with pytest.raises(InvalidConfigurationError, match=refusal):
        TemplateSignatureArm(dependencies_of(protocol, fixture_events), options)


def test_every_plan_running_the_arm_names_only_options_it_can_run_under(
    protocol: ProtocolConstants,
    config_directory: Path,
    fixture_events: tuple[NormalizedEvent, ...],
) -> None:
    options_in_plans = [
        options
        for plan_path in sorted((config_directory / "sweeps").glob("*.toml"))
        for arm in read_sweep_plan(plan_path).arms
        if arm.arm_id == ARM_ID
        for options in arm.options_to_try
    ]

    assert options_in_plans
    for options in options_in_plans:
        indexed_arm(protocol, fixture_events, options).retrieve(anchored_on("auth:21"), depth=10)


def guessing(event_id: str, clock: str, template_id: str, run_id: str) -> NormalizedEvent:
    """One line of a password-guessing run, labelled with its run and step."""
    return make_event(
        event_id, clock, process="sshd", template_id=template_id, run_id=run_id, step_label="T1110"
    )


def benign_login(event_id: str, clock: str, user: str) -> NormalizedEvent:
    return make_event(event_id, clock, process="sshd", user=user, template_id="accepted")


# Two runs of one technique on one host, four hours apart, and benign logins between them that
# write one of the technique's two shapes. The precedent of r1 is r2, and nothing else.
TWO_RUNS = (
    guessing("r1-fail-1", "09:00:00", "failed", "r1"),
    guessing("r1-fail-2", "09:00:05", "failed", "r1"),
    guessing("r1-accept", "09:00:09", "accepted", "r1"),
    benign_login("alice-accept", "10:00:00", "alice"),
    benign_login("bob-accept", "11:00:00", "bob"),
    benign_login("carol-accept", "12:00:00", "carol"),
    guessing("r2-fail-1", "13:00:00", "failed", "r2"),
    guessing("r2-fail-2", "13:00:04", "failed", "r2"),
    guessing("r2-accept", "13:00:07", "accepted", "r2"),
)


def test_a_precedent_in_another_run_ranks_above_the_benign_lines_sharing_its_shapes(
    protocol: ProtocolConstants,
) -> None:
    query = replace(
        make_query("PR-1", QueryClass.PRECEDENT, anchor_event_id="r1-fail-1"),
        seed=SeedIncident(run_id="r1", event_ids=("r1-fail-1",), step_labels=("T1110",)),
    )
    arm = indexed_arm(protocol, TWO_RUNS, {"chunk_unit": ChunkUnit.ENTITY_SESSION_WINDOW.value})

    result = arm.retrieve(query, depth=10)

    gold = compute_gold(query, TWO_RUNS)
    assert gold.event_ids == ("r2-fail-1", "r2-fail-2", "r2-accept")
    assert result.ranked_event_ids[:3] == gold.event_ids
    assert result.evidence[0].score == pytest.approx(1.0)
    assert set(result.ranked_event_ids[3:]) == {"alice-accept", "bob-accept", "carol-accept"}
