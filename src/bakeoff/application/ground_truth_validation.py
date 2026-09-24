"""`gold validate`: does the authored ground truth mean what it says, at every rung it is used at.

Every check is a named rule and every violation is reported with the rule that names it, never
dropped by a silent `continue` (ARCHITECTURE.md section 9). The rules are grouped by what they
need: the query set alone, one query against the rungs, one class against its targets, and the
split against the queries.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from bakeoff.application.rule_violation import RuleViolation
from bakeoff.domain.bedrock import bedrock_event_ids, shares_an_entity
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import NormalizedEvent
from bakeoff.domain.gold import GoldSet, compute_gold
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import EvaluationQuery, QueryClass
from bakeoff.domain.query_split import QuerySplit, draw_query_split, find_straddling_clusters
from bakeoff.domain.verdicts import VerdictClassification

RULE_QUERY_IDS_ARE_UNIQUE = "QueryIdsAreUnique"
RULE_QUERY_NAMES_AN_UNKNOWN_CORPUS = "QueryNamesAnUnknownCorpus"
RULE_PARAPHRASE_NAMES_AN_EXISTING_SEED = "ParaphraseNamesAnExistingSeed"
RULE_PARAPHRASE_SHARES_SEED_CLASS_AND_CORPUS = "ParaphraseSharesSeedClassAndCorpus"
RULE_MINIMUM_RUNG_IS_A_BUILT_RUNG = "MinimumRungIsABuiltRung"
RULE_BEDROCK_PRESENT_AT_MINIMUM_RUNG = "BedrockPresentAtMinimumRung"
RULE_ANCHOR_MATCHES_EVENT = "AnchorMatchesEvent"
RULE_SEED_MATCHES_CORPUS_LABELS = "SeedMatchesCorpusLabels"
RULE_NULL_QUERY_REQUIRES_ABSTENTION = "NullQueryRequiresAbstention"
RULE_ABSTENTION_REQUIRES_NULL_QUERY = "AbstentionRequiresNullQuery"
RULE_HARD_NEGATIVES_MEET_MINIMUM = "HardNegativesMeetMinimum"
RULE_HARD_NEGATIVE_IS_NOT_ANSWER = "HardNegativeIsNotAnswer"
RULE_HARD_NEGATIVE_SHARES_ANCHOR_ENTITY = "HardNegativeSharesAnchorEntity"
RULE_CLASS_MEETS_MINIMUM_CASE_COUNT = "ClassMeetsMinimumCaseCount"
RULE_CLASS_MEETS_MINIMUM_NULL_CASES = "ClassMeetsMinimumNullCases"
RULE_CLASS_MEETS_NULL_SHARE_TARGET = "ClassMeetsNullShareTarget"
RULE_CLASS_MEETS_MINIMUM_ANSWERABLE_MALICIOUS = "ClassMeetsMinimumAnswerableMalicious"
RULE_SPLIT_COVERS_EVERY_QUERY = "SplitCoversEveryQuery"
RULE_SEED_CLUSTER_NEVER_STRADDLES_SPLIT = "SeedClusterNeverStraddlesSplit"
RULE_SPLIT_IS_REPRODUCIBLE_FROM_SEED = "SplitIsReproducibleFromSeed"


@dataclass(frozen=True, slots=True)
class ClassFloor:
    """The counts one query class must reach. The protocol's floor, unless the command line lowers
    it for a class the corpus cannot supply; that cell is then reported as underpowered (4.4)."""

    minimum_cases: int
    minimum_null_cases: int
    minimum_answerable_malicious_cases: int
    null_case_share_target: float


@dataclass(frozen=True, slots=True)
class GroundTruthTargets:
    """What a query set must reach. Loaded from the protocol; the command line may lower the
    counts to fixture scale, for every class or for one, and nothing else may restate them."""

    minimum_cases_per_class: int
    minimum_null_cases_per_class: int
    minimum_answerable_malicious_cases_per_class: int
    null_case_share_target: float
    minimum_hard_negatives_per_query: int
    tuning_split_seed: int
    tuning_split_share: float
    class_floors: Mapping[QueryClass, ClassFloor] = field(default_factory=dict)

    def floor_for(self, query_class: QueryClass) -> ClassFloor:
        """A class's own floor when one was set, else the floor every class shares."""
        return self.class_floors.get(
            query_class,
            ClassFloor(
                minimum_cases=self.minimum_cases_per_class,
                minimum_null_cases=self.minimum_null_cases_per_class,
                minimum_answerable_malicious_cases=(
                    self.minimum_answerable_malicious_cases_per_class
                ),
                null_case_share_target=self.null_case_share_target,
            ),
        )

    @classmethod
    def from_protocol(cls, protocol: ProtocolConstants) -> GroundTruthTargets:
        return cls(
            minimum_cases_per_class=protocol.require_integer(
                "ground_truth.cases_per_class_per_corpus_minimum"
            ),
            minimum_null_cases_per_class=protocol.require_integer(
                "ground_truth.null_cases_minimum"
            ),
            minimum_answerable_malicious_cases_per_class=protocol.require_integer(
                "ground_truth.answerable_malicious_cases_minimum"
            ),
            null_case_share_target=protocol.require_decimal("ground_truth.null_case_share_target"),
            minimum_hard_negatives_per_query=protocol.require_integer(
                "ground_truth.hard_negatives_per_query_minimum"
            ),
            tuning_split_seed=protocol.require_integer("sweep.tuning_split_seed"),
            tuning_split_share=protocol.require_decimal("sweep.tuning_split_share"),
        )


@dataclass(frozen=True, slots=True)
class GroundTruthScope:
    """One corpus as built: the events each rung holds, and every corpus the project declares."""

    corpus_id: str
    known_corpus_ids: frozenset[str]
    events_by_rung: Mapping[int, Sequence[NormalizedEvent]]


@dataclass(frozen=True, slots=True)
class GroundTruthReport:
    validated_query_count: int
    unvalidated_query_count: int
    violations: tuple[RuleViolation, ...]

    @property
    def passed(self) -> bool:
        return not self.violations


def validate_ground_truth(
    queries: Sequence[EvaluationQuery],
    scope: GroundTruthScope,
    targets: GroundTruthTargets,
    split: QuerySplit | None = None,
) -> GroundTruthReport:
    """Checks every rule against the queries of one corpus and, when given, the split.

    A query naming another declared corpus is not validated here and is counted in the report; one
    naming a corpus nobody declared is a violation, so a misspelt corpus cannot skip validation.
    """
    in_scope = [query for query in queries if query.corpus_id == scope.corpus_id]
    for_another_corpus = [
        query
        for query in queries
        if query.corpus_id != scope.corpus_id and query.corpus_id in scope.known_corpus_ids
    ]
    violations: list[RuleViolation] = []
    violations.extend(_identifier_violations(queries))
    violations.extend(_corpus_violations(queries, scope))
    violations.extend(_paraphrase_violations(queries))
    rungs = {
        size: {event.event_id: event for event in events}
        for size, events in scope.events_by_rung.items()
    }
    for query in in_scope:
        violations.extend(_query_violations(query, scope, rungs, targets))
    violations.extend(_class_violations(in_scope, targets))
    if split is not None:
        violations.extend(_split_violations(queries, split, targets))
    return GroundTruthReport(
        validated_query_count=len(in_scope),
        unvalidated_query_count=len(for_another_corpus),
        violations=tuple(violations),
    )


def _identifier_violations(queries: Sequence[EvaluationQuery]) -> list[RuleViolation]:
    counts = Counter(query.query_id for query in queries)
    return [
        RuleViolation(RULE_QUERY_IDS_ARE_UNIQUE, f"{query_id} appears {count} times")
        for query_id, count in sorted(counts.items())
        if count > 1
    ]


def _corpus_violations(
    queries: Sequence[EvaluationQuery], scope: GroundTruthScope
) -> list[RuleViolation]:
    return [
        RuleViolation(
            RULE_QUERY_NAMES_AN_UNKNOWN_CORPUS,
            f"{query.query_id} names corpus {query.corpus_id!r}; the declared corpora are "
            f"{sorted(scope.known_corpus_ids)}",
        )
        for query in queries
        if query.corpus_id not in scope.known_corpus_ids
    ]


def _paraphrase_violations(queries: Sequence[EvaluationQuery]) -> list[RuleViolation]:
    by_id = {query.query_id: query for query in reversed(queries)}
    violations: list[RuleViolation] = []
    for query in queries:
        seed_id = query.provenance.paraphrase_of
        if seed_id is None:
            continue
        seed = by_id.get(seed_id)
        if seed is None or seed.provenance.is_paraphrase:
            reason = "does not exist" if seed is None else "is itself a paraphrase"
            violations.append(
                RuleViolation(
                    RULE_PARAPHRASE_NAMES_AN_EXISTING_SEED,
                    f"{query.query_id} is a paraphrase of {seed_id}, which {reason}",
                )
            )
        elif (seed.query_class, seed.corpus_id) != (query.query_class, query.corpus_id):
            violations.append(
                RuleViolation(
                    RULE_PARAPHRASE_SHARES_SEED_CLASS_AND_CORPUS,
                    f"{query.query_id} is {query.query_class.value} on {query.corpus_id} but "
                    f"its seed {seed_id} is {seed.query_class.value} on {seed.corpus_id}",
                )
            )
    return violations


def _query_violations(
    query: EvaluationQuery,
    scope: GroundTruthScope,
    rungs: Mapping[int, Mapping[str, NormalizedEvent]],
    targets: GroundTruthTargets,
) -> list[RuleViolation]:
    violations = _hard_negative_count_violations(query, targets)
    at_minimum = rungs.get(query.minimum_rung)
    if at_minimum is None:
        violations.append(
            RuleViolation(
                RULE_MINIMUM_RUNG_IS_A_BUILT_RUNG,
                f"{query.query_id} is used from rung {query.minimum_rung}; the built rungs are "
                f"{sorted(rungs)}",
            )
        )
        return violations
    missing = [event_id for event_id in bedrock_event_ids(query) if event_id not in at_minimum]
    if missing:
        violations.append(
            RuleViolation(
                RULE_BEDROCK_PRESENT_AT_MINIMUM_RUNG,
                f"{query.query_id} needs {missing} at rung {query.minimum_rung}, which lacks them",
            )
        )
    rungs_the_query_is_used_at = sorted(size for size in rungs if size >= query.minimum_rung)
    gold_by_rung_size = {
        rung_size: compute_gold(query, scope.events_by_rung[rung_size])
        for rung_size in rungs_the_query_is_used_at
    }
    violations.extend(_anchor_violations(query, at_minimum))
    violations.extend(_seed_violations(query, at_minimum))
    violations.extend(_abstention_violations(query, gold_by_rung_size))
    violations.extend(_hard_negative_content_violations(query, at_minimum, gold_by_rung_size))
    return violations


def _hard_negative_count_violations(
    query: EvaluationQuery, targets: GroundTruthTargets
) -> list[RuleViolation]:
    distinct_hard_negatives = len(set(query.hard_negative_ids))
    if distinct_hard_negatives >= targets.minimum_hard_negatives_per_query:
        return []
    return [
        RuleViolation(
            RULE_HARD_NEGATIVES_MEET_MINIMUM,
            f"{query.query_id} names {distinct_hard_negatives} distinct hard negatives; the "
            f"protocol needs "
            f"{targets.minimum_hard_negatives_per_query}",
        )
    ]


def _anchor_violations(
    query: EvaluationQuery, at_minimum: Mapping[str, NormalizedEvent]
) -> list[RuleViolation]:
    anchor_event = at_minimum.get(query.anchor.event_id)
    if anchor_event is None or anchor_event.timestamp_utc == query.anchor.timestamp_utc:
        return []
    return [
        RuleViolation(
            RULE_ANCHOR_MATCHES_EVENT,
            f"{query.query_id} anchors {query.anchor.event_id} at "
            f"{query.anchor.timestamp_utc.isoformat()}; the event is at "
            f"{anchor_event.timestamp_utc.isoformat()}",
        )
    ]


def _seed_violations(
    query: EvaluationQuery, at_minimum: Mapping[str, NormalizedEvent]
) -> list[RuleViolation]:
    seed = query.seed
    if seed is None:
        return []
    declared = set(seed.step_labels)
    covered: set[str] = set()
    violations: list[RuleViolation] = []
    for event_id in seed.event_ids:
        event = at_minimum.get(event_id)
        if event is None:
            continue
        labels = event.labels
        if labels is None or labels.run_id != seed.run_id or labels.step_label not in declared:
            found = "no attack label" if labels is None else f"{labels.run_id}/{labels.step_label}"
            violations.append(
                RuleViolation(
                    RULE_SEED_MATCHES_CORPUS_LABELS,
                    f"{query.query_id} lists seed event {event_id}, which carries {found}; the "
                    f"seed declares run {seed.run_id} and steps {list(seed.step_labels)}",
                )
            )
        else:
            covered.add(labels.step_label)
    if not query.expected.should_abstain and declared - covered:
        violations.append(
            RuleViolation(
                RULE_SEED_MATCHES_CORPUS_LABELS,
                f"{query.query_id} declares steps {sorted(declared - covered)} that no seed "
                "event carries",
            )
        )
    return violations


def _abstention_violations(
    query: EvaluationQuery, gold_by_rung_size: Mapping[int, GoldSet]
) -> list[RuleViolation]:
    if query.expected.should_abstain:
        return _abstaining_query_violations(query, gold_by_rung_size)
    rungs_with_empty_gold = [
        rung_size for rung_size, gold in gold_by_rung_size.items() if gold.is_null_query
    ]
    if not rungs_with_empty_gold:
        return []
    return [
        RuleViolation(
            RULE_NULL_QUERY_REQUIRES_ABSTENTION,
            f"{query.query_id} has an empty gold set at rung {rungs_with_empty_gold[0]} but "
            "expects an answer: "
            "empty by accident, not by design. Fix the query, or mark it as one that abstains",
        )
    ]


def _abstaining_query_violations(
    query: EvaluationQuery, gold_by_rung_size: Mapping[int, GoldSet]
) -> list[RuleViolation]:
    violations: list[RuleViolation] = []
    rungs_with_an_answer = [
        (rung_size, len(gold.event_ids))
        for rung_size, gold in gold_by_rung_size.items()
        if gold.event_ids
    ]
    if rungs_with_an_answer:
        rung_size, answer_count = rungs_with_an_answer[0]
        violations.append(
            RuleViolation(
                RULE_ABSTENTION_REQUIRES_NULL_QUERY,
                f"{query.query_id} expects abstention but its gold set holds "
                f"{answer_count} events at rung {rung_size}",
            )
        )
    if query.expected.answer_set:
        violations.append(
            RuleViolation(
                RULE_ABSTENTION_REQUIRES_NULL_QUERY,
                f"{query.query_id} expects abstention but carries an answer set",
            )
        )
    return violations


def _hard_negative_content_violations(
    query: EvaluationQuery,
    at_minimum: Mapping[str, NormalizedEvent],
    gold_by_rung_size: Mapping[int, GoldSet],
) -> list[RuleViolation]:
    anchor_event = at_minimum.get(query.anchor.event_id)
    gold_ids = {event_id for gold in gold_by_rung_size.values() for event_id in gold.event_ids}
    violations: list[RuleViolation] = []
    for event_id in dict.fromkeys(query.hard_negative_ids):
        event = at_minimum.get(event_id)
        if event is None:
            continue
        if event.labels is not None or event_id in gold_ids:
            reason = "is attack-labelled" if event.labels is not None else "is in the gold set"
            violations.append(
                RuleViolation(
                    RULE_HARD_NEGATIVE_IS_NOT_ANSWER,
                    f"{query.query_id}: hard negative {event_id} {reason}; a hard negative is "
                    "benign and not the answer",
                )
            )
        if anchor_event is not None and not shares_an_entity(event, anchor_event):
            violations.append(
                RuleViolation(
                    RULE_HARD_NEGATIVE_SHARES_ANCHOR_ENTITY,
                    f"{query.query_id}: hard negative {event_id} shares no host, user, process, "
                    f"address or template with the anchor {query.anchor.event_id}",
                )
            )
    return violations


def _class_violations(
    in_scope: Sequence[EvaluationQuery], targets: GroundTruthTargets
) -> list[RuleViolation]:
    """Counts independent seeds, not paraphrases: paraphrases of one seed are one case (4.4)."""
    violations: list[RuleViolation] = []
    for query_class in QueryClass:
        seeds = [
            query
            for query in in_scope
            if query.query_class is query_class and not query.provenance.is_paraphrase
        ]
        null_count = sum(query.expected.should_abstain for query in seeds)
        malicious_count = sum(
            not query.expected.should_abstain
            and query.expected.classification is VerdictClassification.MALICIOUS
            for query in seeds
        )
        name = query_class.value
        floor = targets.floor_for(query_class)
        if len(seeds) < floor.minimum_cases:
            violations.append(
                RuleViolation(
                    RULE_CLASS_MEETS_MINIMUM_CASE_COUNT,
                    f"{name} holds {len(seeds)} independent seeds; the floor is "
                    f"{floor.minimum_cases}",
                )
            )
        if null_count < floor.minimum_null_cases:
            violations.append(
                RuleViolation(
                    RULE_CLASS_MEETS_MINIMUM_NULL_CASES,
                    f"{name} holds {null_count} null cases; the floor is "
                    f"{floor.minimum_null_cases}",
                )
            )
        if seeds and null_count / len(seeds) < floor.null_case_share_target:
            violations.append(
                RuleViolation(
                    RULE_CLASS_MEETS_NULL_SHARE_TARGET,
                    f"{name}: {null_count} of {len(seeds)} seeds are null "
                    f"({null_count / len(seeds):.1%}); the target is "
                    f"{floor.null_case_share_target:.0%}",
                )
            )
        if malicious_count < floor.minimum_answerable_malicious_cases:
            violations.append(
                RuleViolation(
                    RULE_CLASS_MEETS_MINIMUM_ANSWERABLE_MALICIOUS,
                    f"{name} holds {malicious_count} answerable malicious cases; the floor is "
                    f"{floor.minimum_answerable_malicious_cases}",
                )
            )
    return violations


def _split_violations(
    queries: Sequence[EvaluationQuery], split: QuerySplit, targets: GroundTruthTargets
) -> list[RuleViolation]:
    violations: list[RuleViolation] = []
    written = {query.query_id for query in queries}
    unassigned = sorted(written - set(split.roles))
    unknown = sorted(set(split.roles) - written)
    if unassigned or unknown:
        violations.append(
            RuleViolation(
                RULE_SPLIT_COVERS_EVERY_QUERY,
                f"the split assigns no side to {unassigned[:5]} and assigns unknown queries "
                f"{unknown[:5]}; it was drawn from a different query set",
            )
        )
    covered = [query for query in queries if query.query_id in split.roles]
    straddling = find_straddling_clusters(covered, split)
    if straddling:
        violations.append(
            RuleViolation(
                RULE_SEED_CLUSTER_NEVER_STRADDLES_SPLIT,
                f"paraphrases sit on both sides of the split for clusters {list(straddling)[:5]}",
            )
        )
    violations.extend(_reproducibility_violations(queries, split, targets))
    return violations


def _reproducibility_violations(
    queries: Sequence[EvaluationQuery], split: QuerySplit, targets: GroundTruthTargets
) -> list[RuleViolation]:
    try:
        redrawn = draw_query_split(queries, targets.tuning_split_seed, targets.tuning_split_share)
    except InvalidConfigurationError:
        # Repeated identifiers and cross-class paraphrases are reported by their own rules; a
        # split cannot be redrawn from a query set that has no consistent clusters.
        return []
    if (
        split.seed == redrawn.seed
        and split.tuning_share == redrawn.tuning_share
        and dict(split.roles) == dict(redrawn.roles)
    ):
        return []
    return [
        RuleViolation(
            RULE_SPLIT_IS_REPRODUCIBLE_FROM_SEED,
            f"redrawing with seed {targets.tuning_split_seed} and share "
            f"{targets.tuning_split_share} does not give the recorded split "
            f"(recorded seed {split.seed}, share {split.tuning_share})",
        )
    ]
