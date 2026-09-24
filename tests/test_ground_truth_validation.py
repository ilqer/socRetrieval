"""Every rule of `gold validate` has a deliberately broken query that must be rejected by name.

The world below is small enough to check by hand. Two rungs, 100 and 200 (their sizes are labels
here, not event counts), the larger adding background and one event of run r2:

    benign   e1 alice sshd 10.0.0.1   e2 alice sudo   e3 bob sshd   e5 bob sshd
             e4 carol cron on host "other"          (e4 shares no entity with e1)
             e6 bob sshd                            (rung 200 only)
    attack   a1 r1/T1 mallory sshd 6.6.6.6   a2 r1/T2 mallory sudo
             x1 r2/T1 (rung 200 only)
"""

from __future__ import annotations

from dataclasses import replace

from bakeoff.application.ground_truth_validation import (
    RULE_ABSTENTION_REQUIRES_NULL_QUERY,
    RULE_ANCHOR_MATCHES_EVENT,
    RULE_BEDROCK_PRESENT_AT_MINIMUM_RUNG,
    RULE_CLASS_MEETS_MINIMUM_ANSWERABLE_MALICIOUS,
    RULE_CLASS_MEETS_MINIMUM_CASE_COUNT,
    RULE_CLASS_MEETS_MINIMUM_NULL_CASES,
    RULE_CLASS_MEETS_NULL_SHARE_TARGET,
    RULE_HARD_NEGATIVE_IS_NOT_ANSWER,
    RULE_HARD_NEGATIVE_SHARES_ANCHOR_ENTITY,
    RULE_HARD_NEGATIVES_MEET_MINIMUM,
    RULE_MINIMUM_RUNG_IS_A_BUILT_RUNG,
    RULE_NULL_QUERY_REQUIRES_ABSTENTION,
    RULE_PARAPHRASE_NAMES_AN_EXISTING_SEED,
    RULE_PARAPHRASE_SHARES_SEED_CLASS_AND_CORPUS,
    RULE_QUERY_IDS_ARE_UNIQUE,
    RULE_QUERY_NAMES_AN_UNKNOWN_CORPUS,
    RULE_SEED_CLUSTER_NEVER_STRADDLES_SPLIT,
    RULE_SEED_MATCHES_CORPUS_LABELS,
    RULE_SPLIT_COVERS_EVERY_QUERY,
    RULE_SPLIT_IS_REPRODUCIBLE_FROM_SEED,
    ClassFloor,
    GroundTruthScope,
    GroundTruthTargets,
    validate_ground_truth,
)
from bakeoff.domain.events import NormalizedEvent
from bakeoff.domain.queries import (
    EvaluationQuery,
    ExpectedOutcome,
    QueryAnchor,
    QueryClass,
    QueryProvenance,
    SeedIncident,
)
from bakeoff.domain.query_split import QuerySplit, SplitRole, draw_query_split
from bakeoff.domain.verdicts import VerdictClassification
from event_builders import at, make_event
from query_builders import equals_predicate, make_query

SMALL, LARGE = 100, 200
SPLIT_SEED = 20260918
SPLIT_SHARE = 0.30
MALICIOUS = VerdictClassification.MALICIOUS
BENIGN = VerdictClassification.BENIGN

E1 = make_event("e1", "09:00:00", user="alice", process="sshd", source_ip="10.0.0.1")
E2 = make_event("e2", "09:01:00", user="alice", process="sudo")
E3 = make_event("e3", "09:02:00", user="bob", process="sshd")
E4 = make_event("e4", "09:03:00", host="other", user="carol", process="cron")
E5 = make_event("e5", "09:04:00", user="bob", process="sshd")
E6 = make_event("e6", "09:05:00", user="bob", process="sshd")
A1 = make_event(
    "a1",
    "09:10:00",
    user="mallory",
    process="sshd",
    source_ip="6.6.6.6",
    run_id="r1",
    step_label="T1",
)
A2 = make_event("a2", "09:11:00", user="mallory", process="sudo", run_id="r1", step_label="T2")
X1 = make_event("x1", "10:00:00", user="mallory", process="sshd", run_id="r2", step_label="T1")

RUNGS: dict[int, tuple[NormalizedEvent, ...]] = {
    SMALL: (E1, E2, E3, E4, E5, A1, A2),
    LARGE: (E1, E2, E3, E4, E5, E6, A1, A2, X1),
}
SCOPE = GroundTruthScope("fixture", frozenset({"fixture"}), RUNGS)
TARGETS = GroundTruthTargets(
    minimum_cases_per_class=1,
    minimum_null_cases_per_class=1,
    minimum_answerable_malicious_cases_per_class=1,
    null_case_share_target=0.25,
    minimum_hard_negatives_per_query=2,
    tuning_split_seed=SPLIT_SEED,
    tuning_split_share=SPLIT_SHARE,
)
SSHD_TRAPS = ("e3", "e5")


def seed_of(run_id: str, event_ids: tuple[str, ...], *step_labels: str) -> SeedIncident:
    return SeedIncident(run_id=run_id, event_ids=event_ids, step_labels=step_labels)


def good_queries() -> list[EvaluationQuery]:
    return [
        make_query(
            "PL-1",
            minimum_rung=SMALL,
            anchor_event_id="e1",
            anchor_clock="09:00:00",
            predicate=equals_predicate("user_name", "alice"),
            classification=BENIGN,
            hard_negative_ids=SSHD_TRAPS,
        ),
        make_query(
            "PL-2",
            minimum_rung=SMALL,
            anchor_event_id="e1",
            anchor_clock="09:00:00",
            predicate=equals_predicate("user_name", "nobody"),
            should_abstain=True,
            classification=BENIGN,
            hard_negative_ids=SSHD_TRAPS,
        ),
        make_query(
            "PL-3",
            minimum_rung=SMALL,
            anchor_event_id="a1",
            anchor_clock="09:10:00",
            predicate=equals_predicate("user_name", "mallory"),
            hard_negative_ids=SSHD_TRAPS,
        ),
        make_query(
            "PL-1-p",
            minimum_rung=SMALL,
            anchor_event_id="e1",
            anchor_clock="09:00:00",
            predicate=equals_predicate("user_name", "alice"),
            classification=BENIGN,
            hard_negative_ids=SSHD_TRAPS,
            paraphrase_of="PL-1",
        ),
        make_query(
            "PR-1",
            QueryClass.PRECEDENT,
            minimum_rung=LARGE,
            anchor_event_id="a1",
            anchor_clock="09:10:00",
            seed=seed_of("r1", ("a1",), "T1"),
            hard_negative_ids=SSHD_TRAPS,
        ),
        make_query(
            "PR-2",
            QueryClass.PRECEDENT,
            minimum_rung=LARGE,
            anchor_event_id="a2",
            anchor_clock="09:11:00",
            seed=seed_of("r1", ("a2",), "T2"),
            should_abstain=True,
            classification=BENIGN,
            hard_negative_ids=SSHD_TRAPS,
        ),
        make_query(
            "CH-1",
            QueryClass.CHAIN,
            minimum_rung=SMALL,
            anchor_event_id="a1",
            anchor_clock="09:10:00",
            seed=seed_of("r1", ("a1", "a2"), "T1", "T2"),
            hard_negative_ids=SSHD_TRAPS,
        ),
        make_query(
            "CH-2",
            QueryClass.CHAIN,
            minimum_rung=SMALL,
            anchor_event_id="e1",
            anchor_clock="09:00:00",
            seed=seed_of("r9", (), "T9"),
            should_abstain=True,
            classification=BENIGN,
            hard_negative_ids=SSHD_TRAPS,
        ),
    ]


def violated_rules(
    queries: list[EvaluationQuery],
    *,
    targets: GroundTruthTargets = TARGETS,
    scope: GroundTruthScope = SCOPE,
    split: QuerySplit | None = None,
) -> set[str]:
    report = validate_ground_truth(queries, scope, targets, split)
    return {violation.rule for violation in report.violations}


def with_query(query_id: str, **changes: object) -> list[EvaluationQuery]:
    return [
        replace(query, **changes) if query.query_id == query_id else query  # type: ignore[arg-type]
        for query in good_queries()
    ]


def without_queries(*query_ids: str) -> list[EvaluationQuery]:
    return [query for query in good_queries() if query.query_id not in query_ids]


def drawn_split() -> QuerySplit:
    return draw_query_split(good_queries(), SPLIT_SEED, SPLIT_SHARE)


# ---- the good world ----------------------------------------------------------------------------


def test_a_sound_query_set_passes_every_rule() -> None:
    report = validate_ground_truth(good_queries(), SCOPE, TARGETS, drawn_split())

    assert report.violations == ()
    assert report.passed
    assert report.validated_query_count == len(good_queries())
    assert report.unvalidated_query_count == 0


# ---- one broken query per rule -----------------------------------------------------------------


def test_repeated_query_identifiers_are_rejected() -> None:
    queries = [*good_queries(), good_queries()[0]]

    assert RULE_QUERY_IDS_ARE_UNIQUE in violated_rules(queries)


def test_a_query_naming_a_corpus_nobody_declared_is_rejected_not_skipped() -> None:
    queries = with_query("PL-1", corpus_id="fixtrue")

    assert RULE_QUERY_NAMES_AN_UNKNOWN_CORPUS in violated_rules(queries)


def test_a_query_for_another_declared_corpus_is_not_validated_here_and_is_counted() -> None:
    scope = replace(SCOPE, known_corpus_ids=frozenset({"fixture", "other"}))
    queries = [*good_queries(), make_query("PL-9", corpus_id="other", minimum_rung=999)]

    report = validate_ground_truth(queries, scope, TARGETS, None)

    assert report.passed
    assert report.unvalidated_query_count == 1


def test_a_minimum_rung_that_was_never_built_is_rejected() -> None:
    assert RULE_MINIMUM_RUNG_IS_A_BUILT_RUNG in violated_rules(with_query("PL-1", minimum_rung=150))


def test_bedrock_absent_at_the_minimum_rung_is_rejected() -> None:
    """e6 exists only in the 200 rung, so a query used from 100 cannot rely on it."""
    queries = with_query("PL-1", hard_negative_ids=("e3", "e6"))

    assert RULE_BEDROCK_PRESENT_AT_MINIMUM_RUNG in violated_rules(queries)


def test_bedrock_naming_an_event_no_rung_holds_is_rejected() -> None:
    queries = with_query("PL-1", hard_negative_ids=("e3", "ghost"))

    assert RULE_BEDROCK_PRESENT_AT_MINIMUM_RUNG in violated_rules(queries)


def test_a_query_at_a_larger_rung_may_use_bedrock_only_that_rung_holds() -> None:
    queries = with_query("PL-1", minimum_rung=LARGE, hard_negative_ids=("e3", "e6"))

    assert violated_rules(queries) == set()


def test_gold_that_is_empty_by_accident_is_rejected() -> None:
    """The record promises an answer, but nobody named 'nobody'."""
    queries = with_query("PL-1", predicate=equals_predicate("user_name", "nobody"))

    assert violated_rules(queries) == {RULE_NULL_QUERY_REQUIRES_ABSTENTION}


def test_a_precedent_whose_matches_exist_only_at_a_larger_rung_is_empty_by_accident_below_it() -> (
    None
):
    queries = with_query("PR-1", minimum_rung=SMALL)

    assert violated_rules(queries) == {RULE_NULL_QUERY_REQUIRES_ABSTENTION}


def test_an_abstaining_query_whose_gold_is_not_empty_is_rejected() -> None:
    queries = with_query("PL-2", predicate=equals_predicate("user_name", "alice"))

    assert violated_rules(queries) == {RULE_ABSTENTION_REQUIRES_NULL_QUERY}


def test_a_null_query_that_becomes_answerable_at_a_larger_rung_is_rejected() -> None:
    """PR-1 has no precedent at 100 but x1 is one at 200; declaring it null from 100 is wrong."""
    queries = with_query(
        "PR-1", minimum_rung=SMALL, expected=ExpectedOutcome(BENIGN, (), should_abstain=True)
    )

    report = validate_ground_truth(queries, SCOPE, TARGETS, None)

    rejected = [v for v in report.violations if v.rule == RULE_ABSTENTION_REQUIRES_NULL_QUERY]
    assert len(rejected) == 1
    assert "PR-1" in rejected[0].detail
    assert "rung 200" in rejected[0].detail


def test_an_abstaining_query_with_an_answer_set_is_rejected() -> None:
    queries = with_query("PL-2", expected=ExpectedOutcome(BENIGN, ("alice",), True))

    assert violated_rules(queries) == {RULE_ABSTENTION_REQUIRES_NULL_QUERY}


def test_too_few_hard_negatives_are_rejected() -> None:
    assert violated_rules(with_query("PL-1", hard_negative_ids=("e3",))) == {
        RULE_HARD_NEGATIVES_MEET_MINIMUM
    }


def test_a_repeated_hard_negative_counts_once() -> None:
    assert RULE_HARD_NEGATIVES_MEET_MINIMUM in violated_rules(
        with_query("PL-1", hard_negative_ids=("e3", "e3"))
    )


def test_a_hard_negative_that_is_an_attack_event_is_rejected() -> None:
    assert violated_rules(with_query("PL-1", hard_negative_ids=("e3", "a2"))) == {
        RULE_HARD_NEGATIVE_IS_NOT_ANSWER
    }


def test_a_hard_negative_that_is_part_of_the_answer_is_rejected() -> None:
    """e2 is alice's too, so it is gold for PL-1 and cannot also be a trap."""
    assert violated_rules(with_query("PL-1", hard_negative_ids=("e3", "e2"))) == {
        RULE_HARD_NEGATIVE_IS_NOT_ANSWER
    }


def test_a_hard_negative_sharing_nothing_with_the_anchor_is_rejected() -> None:
    """e4 is carol on another host running cron; PL-1's anchor e1 is alice on intranet, sshd."""
    assert violated_rules(with_query("PL-1", hard_negative_ids=("e3", "e4"))) == {
        RULE_HARD_NEGATIVE_SHARES_ANCHOR_ENTITY
    }


def test_an_anchor_timestamp_that_disagrees_with_its_event_is_rejected() -> None:
    queries = with_query("PL-1", anchor=QueryAnchor("e1", at("09:00:01")))

    assert violated_rules(queries) == {RULE_ANCHOR_MATCHES_EVENT}


def test_a_seed_event_from_a_different_run_is_rejected() -> None:
    queries = with_query("CH-1", seed=seed_of("r2", ("a1", "a2"), "T1", "T2"))

    assert RULE_SEED_MATCHES_CORPUS_LABELS in violated_rules(queries)


def test_a_seed_event_whose_step_the_seed_does_not_declare_is_rejected() -> None:
    queries = with_query("CH-1", seed=seed_of("r1", ("a1", "a2"), "T1"))

    assert RULE_SEED_MATCHES_CORPUS_LABELS in violated_rules(queries)


def test_a_declared_step_no_seed_event_carries_is_rejected() -> None:
    queries = with_query("CH-1", seed=seed_of("r1", ("a1",), "T1", "T2"))

    assert RULE_SEED_MATCHES_CORPUS_LABELS in violated_rules(queries)


def test_a_paraphrase_of_a_query_that_does_not_exist_is_rejected() -> None:
    assert RULE_PARAPHRASE_NAMES_AN_EXISTING_SEED in violated_rules(
        with_query("PL-1-p", provenance=_provenance("PL-404"))
    )


def test_a_paraphrase_of_a_paraphrase_is_rejected() -> None:
    queries = [
        *good_queries(),
        replace(good_queries()[3], query_id="PL-1-pp", provenance=_provenance("PL-1-p")),
    ]

    assert RULE_PARAPHRASE_NAMES_AN_EXISTING_SEED in violated_rules(queries)


def test_a_paraphrase_in_another_class_than_its_seed_is_rejected() -> None:
    queries = with_query("PL-1-p", provenance=_provenance("CH-1"))

    assert RULE_PARAPHRASE_SHARES_SEED_CLASS_AND_CORPUS in violated_rules(queries)


def _provenance(paraphrase_of: str) -> QueryProvenance:
    return QueryProvenance("human", paraphrase_of, None)


# ---- class counts and the null share -------------------------------------------------------------


def test_a_class_with_too_few_independent_seeds_is_rejected() -> None:
    """PRECEDENT has two seeds; three are demanded. Paraphrases do not count as seeds."""
    targets = replace(TARGETS, minimum_cases_per_class=3)

    rules = violated_rules(good_queries(), targets=targets)

    assert RULE_CLASS_MEETS_MINIMUM_CASE_COUNT in rules


def test_paraphrases_do_not_make_up_a_class_count() -> None:
    """POINT_LOOKUP holds three seeds and one paraphrase: four queries, three cases."""
    targets = replace(TARGETS, minimum_cases_per_class=4)

    report = validate_ground_truth(good_queries(), SCOPE, targets, None)

    counted = [v for v in report.violations if v.rule == RULE_CLASS_MEETS_MINIMUM_CASE_COUNT]
    assert any(
        "POINT_LOOKUP" in violation.detail and "3" in violation.detail for violation in counted
    )


def test_a_class_with_no_queries_at_all_is_rejected() -> None:
    rules = violated_rules(without_queries("CH-1", "CH-2"))

    assert RULE_CLASS_MEETS_MINIMUM_CASE_COUNT in rules


def test_a_class_below_the_null_share_target_is_rejected() -> None:
    """Without PL-2, POINT_LOOKUP has one seed in three... no null at all."""
    rules = violated_rules(
        without_queries("PL-2"), targets=replace(TARGETS, minimum_null_cases_per_class=0)
    )

    assert rules == {RULE_CLASS_MEETS_NULL_SHARE_TARGET}


def test_a_class_with_too_few_null_cases_is_rejected() -> None:
    targets = replace(TARGETS, minimum_null_cases_per_class=2, null_case_share_target=0.0)

    assert violated_rules(good_queries(), targets=targets) == {RULE_CLASS_MEETS_MINIMUM_NULL_CASES}


def test_a_class_held_to_its_own_floor_is_spared_the_shared_one() -> None:
    """Every class falls short of 100 seeds; PRECEDENT's own floor of one spares it alone."""
    spared = ClassFloor(
        minimum_cases=1,
        minimum_null_cases=0,
        minimum_answerable_malicious_cases=0,
        null_case_share_target=0.0,
    )
    targets = replace(
        TARGETS, minimum_cases_per_class=100, class_floors={QueryClass.PRECEDENT: spared}
    )

    report = validate_ground_truth(good_queries(), SCOPE, targets, None)

    short = [v.detail for v in report.violations if v.rule == RULE_CLASS_MEETS_MINIMUM_CASE_COUNT]
    assert any(detail.startswith("POINT_LOOKUP") for detail in short)
    assert any(detail.startswith("CHAIN") for detail in short)
    assert not any(detail.startswith("PRECEDENT") for detail in short)


def test_a_class_without_its_own_floor_keeps_the_shared_one() -> None:
    assert TARGETS.floor_for(QueryClass.CHAIN) == ClassFloor(
        minimum_cases=TARGETS.minimum_cases_per_class,
        minimum_null_cases=TARGETS.minimum_null_cases_per_class,
        minimum_answerable_malicious_cases=TARGETS.minimum_answerable_malicious_cases_per_class,
        null_case_share_target=TARGETS.null_case_share_target,
    )


def test_a_class_with_too_few_answerable_malicious_cases_is_rejected() -> None:
    targets = replace(TARGETS, minimum_answerable_malicious_cases_per_class=2)

    assert violated_rules(good_queries(), targets=targets) == {
        RULE_CLASS_MEETS_MINIMUM_ANSWERABLE_MALICIOUS
    }


# ---- the split ---------------------------------------------------------------------------------


def test_a_split_that_omits_a_query_is_rejected() -> None:
    honest = drawn_split()
    roles = {query_id: role for query_id, role in honest.roles.items() if query_id != "PL-3"}

    rules = violated_rules(good_queries(), split=QuerySplit(SPLIT_SEED, SPLIT_SHARE, roles))

    assert RULE_SPLIT_COVERS_EVERY_QUERY in rules


def test_a_split_that_assigns_a_query_nobody_wrote_is_rejected() -> None:
    honest = drawn_split()
    roles = {**honest.roles, "PL-404": SplitRole.TUNING}

    rules = violated_rules(good_queries(), split=QuerySplit(SPLIT_SEED, SPLIT_SHARE, roles))

    assert RULE_SPLIT_COVERS_EVERY_QUERY in rules


def test_a_paraphrase_on_the_other_side_of_its_seed_is_rejected() -> None:
    honest = drawn_split()
    seed_role = honest.roles["PL-1"]
    other = SplitRole.REPORTING if seed_role is SplitRole.TUNING else SplitRole.TUNING
    tampered = QuerySplit(SPLIT_SEED, SPLIT_SHARE, {**honest.roles, "PL-1-p": other})

    assert RULE_SEED_CLUSTER_NEVER_STRADDLES_SPLIT in violated_rules(good_queries(), split=tampered)


def test_a_split_that_is_not_what_the_seed_draws_is_rejected() -> None:
    """Whole clusters swapped keeps every cluster intact and still is not the seeded draw."""
    honest = drawn_split()
    flipped = {
        query_id: SplitRole.REPORTING if role is SplitRole.TUNING else SplitRole.TUNING
        for query_id, role in honest.roles.items()
    }

    rules = violated_rules(good_queries(), split=QuerySplit(SPLIT_SEED, SPLIT_SHARE, flipped))

    assert rules == {RULE_SPLIT_IS_REPRODUCIBLE_FROM_SEED}


def test_a_split_drawn_with_another_seed_is_rejected() -> None:
    other = draw_query_split(good_queries(), SPLIT_SEED + 1, SPLIT_SHARE)

    assert RULE_SPLIT_IS_REPRODUCIBLE_FROM_SEED in violated_rules(good_queries(), split=other)


def test_a_query_written_after_the_split_was_drawn_makes_it_stale() -> None:
    fewer = draw_query_split(without_queries("PL-3"), SPLIT_SEED, SPLIT_SHARE)

    rules = violated_rules(good_queries(), split=fewer)

    assert RULE_SPLIT_COVERS_EVERY_QUERY in rules
