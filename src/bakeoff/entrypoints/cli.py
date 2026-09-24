from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from bakeoff import __version__
from bakeoff.application.arm_registry import registered_arm_ids
from bakeoff.domain.errors import BakeoffError
from bakeoff.domain.protocol import ParameterStatus
from bakeoff.entrypoints.compose import CONFIG_DIRECTORY_VARIABLE, Composition, compose
from bakeoff.entrypoints.corpus_commands import register_corpus_commands
from bakeoff.entrypoints.gold_commands import register_gold_commands
from bakeoff.entrypoints.report_commands import register_report_commands
from bakeoff.entrypoints.sweep_commands import register_sweep_commands


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    arguments = parser.parse_args(argv)
    try:
        composition = compose(arguments.config_dir)
        return int(arguments.run(composition, arguments))
    except BakeoffError as failure:
        parser.exit(status=2, message=f"{type(failure).__name__}: {failure}\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bakeoff", description=f"bake-off harness {__version__}")
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help=f"where protocol.toml and corpora.toml live (or set {CONFIG_DIRECTORY_VARIABLE})",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    config = subcommands.add_parser("config", help="inspect the resolved configuration")
    config_actions = config.add_subparsers(dest="action", required=True)
    show = config_actions.add_parser("show", help="print the protocol summary and config hash")
    show.add_argument("--json", action="store_true", help="emit machine-readable output")
    show.set_defaults(run=_show_configuration)

    arms = subcommands.add_parser("arms", help="inspect registered arms")
    arm_actions = arms.add_subparsers(dest="action", required=True)
    listing = arm_actions.add_parser("list", help="print every registered arm identifier")
    listing.add_argument("--json", action="store_true", help="emit machine-readable output")
    listing.set_defaults(run=_list_arms)

    register_corpus_commands(subcommands)
    register_gold_commands(subcommands)
    register_sweep_commands(subcommands)
    register_report_commands(subcommands)

    return parser


def _show_configuration(composition: Composition, arguments: argparse.Namespace) -> int:
    protocol = composition.protocol
    run = composition.reference_run
    counts = {status.value: len(protocol.paths_with_status(status)) for status in ParameterStatus}
    summary = {
        "protocol_version": protocol.version,
        "frozen_on": protocol.frozen_on,
        "entry_count": len(protocol.entries),
        "entries_by_status": counts,
        "swept_entry_count": sum(1 for entry in protocol.entries.values() if entry.is_swept),
        "template_mask_count": len(protocol.template_masks),
        "template_miner_fingerprint": protocol.template_miner_fingerprint(),
        "corpus_count": len(composition.corpora),
        "corpora_with_pinned_digest": sum(
            1 for corpus in composition.corpora if corpus.is_digest_pinned
        ),
        "reference_cell": run.arm_cell_id,
        "config_hash": run.config_hash,
        "is_fully_resolved": run.is_fully_resolved,
        "unresolved_fields": list(run.unresolved_field_names),
    }

    if arguments.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    print(f"protocol {protocol.version}, frozen {protocol.frozen_on}")
    print(f"  {summary['entry_count']} entries", end="  ")
    print(", ".join(f"{count} {name.replace('_', ' ')}" for name, count in counts.items()))
    print(f"  {summary['swept_entry_count']} carry a sweep set")
    print(
        f"  {summary['template_mask_count']} template masks, "
        f"fingerprint {summary['template_miner_fingerprint']}"
    )
    print(
        f"corpora: {summary['corpus_count']} declared, "
        f"{summary['corpora_with_pinned_digest']} with a pinned digest"
    )
    print("reference run configuration")
    print(f"  cell         {run.arm_cell_id}")
    print(f"  config hash  {run.config_hash}")
    if not run.is_fully_resolved:
        print(f"  unresolved   {', '.join(run.unresolved_field_names)}")
    return 0


def _list_arms(_composition: Composition, arguments: argparse.Namespace) -> int:
    arm_ids = registered_arm_ids()
    if arguments.json:
        print(json.dumps({"registered_arms": list(arm_ids)}, indent=2))
        return 0
    if not arm_ids:
        print("no arms registered yet")
        return 0
    for arm_id in arm_ids:
        print(arm_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
