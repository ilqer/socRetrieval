"""One mode-E cell of the decision tables: which arm lets the fewest attacks through.

Protocol 4.8 ranks verdicts on `false_negative_rate` (`metrics.primary_ranking_metric`): a missed
intrusion is not symmetric with a false alarm. Protocol 4.6 decides a verdict cell by exact
McNemar on each attack case's false-negative outcome, paired across the arms, counting seeds
rather than paraphrases, with Holm-Bonferroni across the cell's arms.

**The cell is decided on attacks escalated, one minus a miss.** The decision machinery reads a
higher value as better, and a miss is the opposite. Escalating an attack is the same outcome seen
from the other side, so McNemar sees the same discordant seeds and returns the same p-value; only
the sign of each difference turns round, which is what lets an arm with fewer misses win. The
report turns it back (`VerdictCellReport.difference_from_leader`), so the tables print the
false-negative rate, which is what the protocol ranks on.

Only the A arms compete. The controls sit beside them, as in mode R: C0 is the ceiling, the
false-negative rate the generator reaches when it is shown exactly the gold events, so an arm's
gap to it is what its retrieval costs; a C3 shortcut near the best arm says the attack can be
recognised without retrieving.

A verdict measures one arm, one model and one prompt, so a cell pools arms only when they were put
to the same generator with the same prompt, as well as under the same held-constant settings. C1 and
C2 decide without a generator and read no prompt, so they sit beside whichever one the arms used.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from bakeoff.domain.cell_decisions import ArmCost, CellDecision, decide_cell
from bakeoff.domain.decision_tables import is_control_arm_id, is_oracle_arm_id
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.prompts import NO_PROMPT_TEMPLATE_ID
from bakeoff.domain.queries import QueryClass
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.domain.significance import (
    CellMeasurements,
    MetricScale,
    PerArmMeasurements,
    SignificanceSettings,
    mean_over_seed_clusters,
    minimum_detectable_difference,
)

PRIMARY_RANKING_METRIC_NAME = "false_negative_rate"
"""The verdict column these tables rank on. Protocol `metrics.primary_ranking_metric` freezes it,
and the tables refuse a protocol that freezes another rather than rank on one it did not name."""

ATTACK_ESCALATED_METRIC_NAME = "attack_escalated"
"""Per attack case: 1 when the verdict came back `malicious`, 0 when it did not (a benign answer,
an abstention or an unreadable reply, which are all an attack that was not escalated)."""


@dataclass(frozen=True, slots=True)
class RecordedVerdictArm:
    """One arm of one mode-E cell as a run recorded it: the verdict table's row and each case's
    false-negative outcome from the per-case table."""

    arm_id: str
    generator_model_version: str
    prompt_template_id: str
    false_negative_rate: float
    """Over attack cases, each case once, as the verdict table holds it."""
    missed_as_benign_rate: float
    false_positive_rate: float
    unreadable_reply_rate: float
    gated_correctness: float
    tokens_per_case: float
    """Input plus output tokens: what a tie is broken by first (`significance.win_rule`)."""
    p95_latency_ms: float
    case_query_ids: frozenset[str]
    """Every case the arm answered, attacks or not."""
    is_false_negative_by_query_id: Mapping[str, bool]
    """Attack cases only."""

    @property
    def is_control(self) -> bool:
        return is_control_arm_id(self.arm_id)

    @property
    def is_oracle(self) -> bool:
        return is_oracle_arm_id(self.arm_id)

    @property
    def reads_a_prompt(self) -> bool:
        return self.prompt_template_id != NO_PROMPT_TEMPLATE_ID

    @property
    def attack_escalated_by_query_id(self) -> Mapping[str, float]:
        return {
            query_id: 0.0 if is_false_negative else 1.0
            for query_id, is_false_negative in self.is_false_negative_by_query_id.items()
        }


@dataclass(frozen=True, slots=True)
class RecordedVerdictCell:
    """One mode-E cell of one run, with the manifest of the run that measured it."""

    corpus_id: str
    query_class: QueryClass
    rung_size: int
    arms: tuple[RecordedVerdictArm, ...]
    manifest: RunManifest

    @property
    def cell_id(self) -> str:
        return f"{self.corpus_id}/{self.query_class.value}/{self.rung_size}"


@dataclass(frozen=True, slots=True)
class VerdictCellEvidence:
    """Everything one mode-E cell's report is decided from."""

    corpus_id: str
    query_class: QueryClass
    rung_size: int
    arms: tuple[RecordedVerdictArm, ...]
    cluster_id_by_query_id: Mapping[str, str]
    minimum_attack_seed_count: int
    """Protocol `ground_truth.answerable_malicious_cases_minimum`: the false-negative rate is a mean
    over attacks only, so the attacks set its resolution (protocol 4.4)."""

    @property
    def cell_id(self) -> str:
        return f"{self.corpus_id}/{self.query_class.value}/{self.rung_size}"


@dataclass(frozen=True, slots=True)
class DifferenceFromLeader:
    """One arm against the cell's leader, in false-negative rate."""

    false_negative_rate_difference: float
    """The arm's rate minus the leader's, each attack seed once: positive is attacks the leader
    escalated and the arm let through."""
    is_significant: bool
    """After Holm-Bonferroni across the cell's arms."""


@dataclass(frozen=True, slots=True)
class VerdictCellReport:
    evidence: VerdictCellEvidence
    decision: CellDecision
    """Decided on `ATTACK_ESCALATED_METRIC_NAME`, so each difference in it is the negative of the
    difference in false-negative rate."""
    false_negative_rate_over_seeds_by_arm_id: Mapping[str, float]
    """Every arm's false-negative rate, controls included, each attack seed counted once: the
    weighting the paired test uses."""
    leader_arm_id: str
    runner_up_arm_id: str
    minimum_detectable_difference: float | None
    """In false-negative rate, for the leader against the runner-up. None when their per-seed
    differences have no spread to estimate it from."""
    case_count: int
    attack_case_count: int
    attack_seed_count: int
    oracle_gap_by_arm_id: Mapping[str, float]
    """How many more attacks each arm lets through than the generator does on the gold events."""

    @property
    def is_underpowered(self) -> bool:
        """Fewer attack seeds were put to the generator than the protocol's floor for attacks.

        Counted over what was measured rather than over what the corpus holds: mode E answers a
        stratified subset (`--cases-per-cell`), and the subset is what the test had to go on.
        """
        return self.attack_seed_count < self.evidence.minimum_attack_seed_count

    @property
    def generator_model_version(self) -> str:
        """The generator every arm of the cell was put to: `report_verdict_cell` refuses two.

        Read off an arm that read a prompt, never whichever run was passed first: C1 and C2 answer
        without a generator, and a controls run passed first would otherwise name a detector as
        the cell's generator."""
        return self._put_to_a_generator.generator_model_version

    @property
    def prompt_template_id(self) -> str:
        return self._put_to_a_generator.prompt_template_id

    @property
    def _put_to_a_generator(self) -> RecordedVerdictArm:
        return next(arm for arm in self.evidence.arms if arm.reads_a_prompt)

    def difference_from_leader(self, arm_id: str) -> DifferenceFromLeader:
        """The decision's own comparison of the arm against the leader, turned round from attacks
        escalated into false negatives, so the table prints the test that decided the cell."""
        for comparison in self.decision.comparisons:
            if comparison.arm_id == arm_id and comparison.against_arm_id == self.leader_arm_id:
                return DifferenceFromLeader(
                    false_negative_rate_difference=-comparison.mean_difference,
                    is_significant=comparison.is_significant,
                )
        raise InvalidConfigurationError(
            f"{self.evidence.cell_id} compared no {arm_id} against the leader "
            f"{self.leader_arm_id}; only the A arms other than the leader are compared with it"
        )


def report_verdict_cell(
    evidence: VerdictCellEvidence, settings: SignificanceSettings
) -> VerdictCellReport:
    """The cell's decision among its arms on false negatives, with its power and controls beside."""
    arms = tuple(arm for arm in evidence.arms if not arm.is_control)
    if len(arms) < 2:
        raise InvalidConfigurationError(
            f"{evidence.cell_id} holds {[arm.arm_id for arm in arms]}; a decision needs two arms"
        )
    _require_one_generator_and_prompt(evidence)
    _require_the_same_cases(evidence)
    first = arms[0]
    if not first.is_false_negative_by_query_id:
        raise InvalidConfigurationError(
            f"{evidence.cell_id} holds no attack case, so no arm could have missed one"
        )
    measurements = CellMeasurements(
        cell_id=evidence.cell_id,
        metric_name=ATTACK_ESCALATED_METRIC_NAME,
        scale=MetricScale.BINARY,
        cluster_id_by_query_id=evidence.cluster_id_by_query_id,
        per_arm=tuple(
            PerArmMeasurements(
                arm_id=arm.arm_id, value_by_query_id=arm.attack_escalated_by_query_id
            )
            for arm in arms
        ),
    )
    decision = decide_cell(
        measurements,
        [
            ArmCost(
                arm_id=arm.arm_id,
                p95_latency_ms=arm.p95_latency_ms,
                tokens_per_case=arm.tokens_per_case,
            )
            for arm in arms
        ],
        settings,
    )
    false_negative_rate_by_arm_id = {
        arm.arm_id: 1.0
        - mean_over_seed_clusters(arm.attack_escalated_by_query_id, evidence.cluster_id_by_query_id)
        for arm in evidence.arms
    }
    leader, runner_up = sorted(
        arms, key=lambda arm: (false_negative_rate_by_arm_id[arm.arm_id], arm.arm_id)
    )[:2]
    attack_query_ids = set(first.is_false_negative_by_query_id)
    return VerdictCellReport(
        evidence=evidence,
        decision=decision,
        false_negative_rate_over_seeds_by_arm_id=false_negative_rate_by_arm_id,
        leader_arm_id=leader.arm_id,
        runner_up_arm_id=runner_up.arm_id,
        minimum_detectable_difference=_minimum_detectable_difference(
            measurements, leader.arm_id, runner_up.arm_id, settings
        ),
        case_count=len(first.case_query_ids),
        attack_case_count=len(attack_query_ids),
        attack_seed_count=len(
            {evidence.cluster_id_by_query_id[query_id] for query_id in attack_query_ids}
        ),
        oracle_gap_by_arm_id=_oracle_gap_by_arm_id(
            evidence.arms, arms, false_negative_rate_by_arm_id
        ),
    )


def _minimum_detectable_difference(
    measurements: CellMeasurements,
    leader_arm_id: str,
    runner_up_arm_id: str,
    settings: SignificanceSettings,
) -> float | None:
    """None, like an MDD with no spread, when a single attack seed leaves nothing to spread."""
    if len(measurements.value_by_cluster_id(leader_arm_id)) < 2:
        return None
    return minimum_detectable_difference(measurements, leader_arm_id, runner_up_arm_id, settings)


def _require_one_generator_and_prompt(evidence: VerdictCellEvidence) -> None:
    put_to = {
        (arm.generator_model_version, arm.prompt_template_id)
        for arm in evidence.arms
        if arm.reads_a_prompt
    }
    if len(put_to) > 1:
        described = "; ".join(
            f"{arm.arm_id}: {arm.generator_model_version} with {arm.prompt_template_id}"
            for arm in evidence.arms
        )
        raise InvalidConfigurationError(
            f"{evidence.cell_id} would compare verdicts from different generators or prompts "
            f"({described}); a verdict measures an arm, a model and a prompt together, so report "
            "one generator and prompt per table"
        )


def _require_the_same_cases(evidence: VerdictCellEvidence) -> None:
    """Every arm, controls included, answered the same cases and counted the same ones as attacks,
    or a rate beside the decision would answer a different question. Runs drawn with another
    `--cases-per-cell` meet the first check; a run scored after a query's label changed meets the
    second, since its cases keep their identifiers and only the attack set moves. The arms get the
    second from the paired test as well; the controls get it only here."""
    first = evidence.arms[0]
    for arm in evidence.arms[1:]:
        unpaired = first.case_query_ids.symmetric_difference(arm.case_query_ids)
        if unpaired:
            raise InvalidConfigurationError(
                f"{evidence.cell_id}: {first.arm_id} and {arm.arm_id} answered different cases, "
                f"so they cannot be paired: {sorted(unpaired)}. Report runs drawn with the same "
                "--cases-per-cell together"
            )
        relabelled = set(first.is_false_negative_by_query_id).symmetric_difference(
            arm.is_false_negative_by_query_id
        )
        if relabelled:
            raise InvalidConfigurationError(
                f"{evidence.cell_id}: {first.arm_id} and {arm.arm_id} counted different cases as "
                f"attacks, so their false-negative rates are over different sets: "
                f"{sorted(relabelled)}. Score both against the same ground truth"
            )


def _oracle_gap_by_arm_id(
    every_arm: tuple[RecordedVerdictArm, ...],
    arms: tuple[RecordedVerdictArm, ...],
    false_negative_rate_by_arm_id: Mapping[str, float],
) -> Mapping[str, float]:
    oracle = next((arm for arm in every_arm if arm.is_oracle), None)
    if oracle is None:
        return {}
    return {
        arm.arm_id: false_negative_rate_by_arm_id[arm.arm_id]
        - false_negative_rate_by_arm_id[oracle.arm_id]
        for arm in arms
    }
