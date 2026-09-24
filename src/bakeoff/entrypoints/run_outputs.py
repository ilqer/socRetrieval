"""Where a command's run goes, and the manifest it is written under: one definition for every
command that commits a run (`run sweep`, `run verdicts`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from bakeoff import __version__
from bakeoff.adapters.environment import resolve_data_root
from bakeoff.domain.run_manifest import RunManifest
from bakeoff.domain.sweep_plan import SweepPlan
from bakeoff.entrypoints.compose import Composition

RUNS_DIRECTORY_NAME = "runs"


def runs_root_of(arguments: argparse.Namespace) -> Path:
    runs_root: Path = arguments.runs_root or (
        resolve_data_root(arguments.data_root) / RUNS_DIRECTORY_NAME
    )
    runs_root.mkdir(exist_ok=True)
    return runs_root


def run_manifest_of(composition: Composition, plan: SweepPlan) -> RunManifest:
    started_at_utc = composition.clock.now_utc()
    reference = composition.reference_run
    return RunManifest(
        run_id=started_at_utc.strftime("run-%Y%m%dT%H%M%SZ"),
        config_hash=reference.config_hash,
        protocol_version=composition.protocol.version,
        corpus_manifest_hash=reference.corpus_manifest_hash,
        code_revision=__version__,
        lockfile_hash=reference.lockfile_hash,
        hardware_profile=reference.hardware_profile,
        started_at_utc=started_at_utc,
        swept_configuration_count_by_arm_id=plan.swept_configuration_count_by_arm_id,
    )
