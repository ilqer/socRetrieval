"""Loads the AIT-LDS v2 testbeds straight from their published `*_no-pcaps.zip` archives.

Unpacked, the eight testbeds take about 206 GB, so nothing is extracted: every file is streamed out
of its archive, and the archive's digest is the corpus's identity on every machine.

A testbed is one attack run. Its `labels/` tree mirrors `gather/` and names attack lines by line
number, so a line's address in the archive is also its label key.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Final

from bakeoff.adapters.ait_lds_normalizer import normalize_ait_record
from bakeoff.adapters.raw_log_record import RawLogRecord
from bakeoff.domain.errors import (
    CorpusNotAvailableError,
    DanglingLabelError,
    UnknownAttackStepError,
    UnparseableRecordError,
)
from bakeoff.domain.events import EventLabels, NormalizedEvent
from bakeoff.domain.prompts import AnswerVocabulary

ARCHIVE_SUFFIX: Final = "_no-pcaps.zip"
GATHER_ROOT: Final = "gather/"
LABELS_ROOT: Final = "labels/"

STEP_LABELS: Final[tuple[str, ...]] = (
    "attacker_vpn",
    "traceroute",
    "dns_scan",
    "network_scan",
    "service_scan",
    "dirb",
    "wpscan",
    "webshell_upload",
    "webshell_cmd",
    "crack_passwords",
    "escalated_sudo_command",
    "attacker_change_user",
    "dnsteal",
)
"""The testbeds' own attack-step names. A labelled line also carries a phase (`foothold`,
`escalate`, `attacker`) and sometimes a grouping (`attacker_http`, `escalated_command`,
`dnsteal-received`), neither of which is a step. A line carries one step, except a sudo run by
the switched-to user, labelled both as the switch and as the command; the command is listed first,
so it wins."""

COMPANY_HOSTS: Final = frozenset(
    {
        "cloud_share",
        "inet-firewall",
        "internal_share",
        "intranet_server",
        "mail",
        "vpn",
        "webserver",
    }
)
"""The company's own servers, the ones its SOC collects from. Left out on purpose: `attacker_0`
(the attacker's machine, whose logs are the answer key), `inet-dns` and the `*_mail` servers (the
simulated internet, which sees the exfiltration unlabelled), `monitoring` (metrics) and the
simulated users, whose only logs are the simulation's own bookkeeping."""

SOURCE_SYSTEMS: Final[tuple[tuple[re.Pattern[str], str], ...]] = tuple(
    (re.compile(rf"^{pattern}(?:\.\d+)?$"), source_system)
    for pattern, source_system in (
        (r"auth\.log", "auth"),
        (r"syslog", "syslog"),
        (r"apache2/[^/]*access\.log", "apache_access"),
        (r"apache2/[^/]*error\.log", "apache_error"),
        (r"audit/audit\.log", "audit"),
        (r"dnsmasq\.log", "dnsmasq"),
        (r"openvpn\.log", "openvpn"),
        (r"exim4/mainlog", "exim"),
        (r"horde/horde-access\.log", "horde"),
        (r"suricata/fast\.log", "suricata"),
    )
)
"""The files a SOC ingests, by their path under a host's `logs/`, with any rotation suffix. Not
here: `mail.log`, `messages`, `kern.log` and `user.log` repeat syslog under other facilities;
Suricata's `eve.json` and `stats.log` are flow telemetry and counters, and its alerts are in
`fast.log`; the journal is binary."""

_DATASET_BOUND: Final = re.compile(
    r"^(?P<bound>start|end):\s*'?(?P<value>[\d\-T:]+)'?\s*$", re.MULTILINE
)


@dataclass(frozen=True, slots=True)
class _LogFile:
    archive_path: str
    host_name: str
    path_under_logs: str
    source_system: str


@dataclass(frozen=True, slots=True)
class _SimulationTime:
    """The testbed's `dataset.yaml` bounds, start inclusive. Only labelled files are trimmed to it
    by the publisher, so outside it an unlabelled line is setup noise and an attack line is
    unlabelled; the publisher recommends reading nothing outside it."""

    start: datetime
    end: datetime

    def holds(self, instant: datetime) -> bool:
        return self.start <= instant < self.end


class AitLdsCorpusLoader:
    """Streams events in archive, file and line order, never sorted and never held whole.

    The eight testbeds hold about eight million events, more than a laptop keeps in memory, and
    the build reads them twice, mining templates in read order. A fixed read order makes both
    reads, and every machine's, see one sequence; the sampler puts events in time order itself.
    """

    corpus_id = "ait_lds"

    def load(self, data_root: Path) -> Iterator[NormalizedEvent]:
        archives = sorted(data_root.glob(f"*{ARCHIVE_SUFFIX}"))
        if not archives:
            raise CorpusNotAvailableError(f"no AIT-LDS archives (*{ARCHIVE_SUFFIX}) in {data_root}")
        return (event for archive_path in archives for event in _load_testbed(archive_path))

    def answer_vocabulary(self, data_root: Path) -> AnswerVocabulary:
        """The testbeds are the archives placed under the data root; the steps are `STEP_LABELS`."""
        archives = sorted(data_root.glob(f"*{ARCHIVE_SUFFIX}"))
        if not archives:
            raise CorpusNotAvailableError(f"no AIT-LDS archives (*{ARCHIVE_SUFFIX}) in {data_root}")
        return AnswerVocabulary(
            run_noun="testbed",
            run_ids=tuple(archive.name.removesuffix(ARCHIVE_SUFFIX) for archive in archives),
            step_labels=STEP_LABELS,
        )


def _load_testbed(archive_path: Path) -> Iterator[NormalizedEvent]:
    testbed = archive_path.name.removesuffix(ARCHIVE_SUFFIX)
    with zipfile.ZipFile(archive_path) as archive:
        simulation = _simulation_time(archive)
        archive_names = frozenset(archive.namelist())
        for log_file in _log_files(archive):
            labels = _labels_of(archive, archive_names, log_file.archive_path, testbed)
            source_path = f"{testbed}/{log_file.host_name}/{log_file.path_under_logs}"
            line_count = 0
            with archive.open(log_file.archive_path) as handle:
                # Only a newline ends a line, as the labels count them; a text reader's default
                # would also split on a stray carriage return and shift every later label.
                lines = io.TextIOWrapper(handle, encoding="utf-8", errors="replace", newline="\n")
                for line_count, raw_text in enumerate(lines, start=1):
                    record = RawLogRecord(
                        source_path=source_path,
                        line_number=line_count,
                        raw_text=raw_text.rstrip("\n"),
                        source_system=log_file.source_system,
                    )
                    event = _event_of(record, log_file.host_name, simulation, labels)
                    if event is None:
                        continue
                    if simulation.holds(event.timestamp_utc):
                        yield event
                    elif event.labels is not None:
                        raise DanglingLabelError(
                            f"{event.event_id}: labelled, but outside the simulation time"
                        )
            dangling = sorted(line for line in labels if line > line_count)
            if dangling:
                raise DanglingLabelError(
                    f"{source_path}:{dangling[0]}: labelled, but the file has {line_count} lines"
                )


def _event_of(
    record: RawLogRecord,
    host_name: str,
    simulation: _SimulationTime,
    labels: Mapping[int, EventLabels],
) -> NormalizedEvent | None:
    """A benign line no format matches is dropped: the real files hold continuation lines and
    blanks, and none is an event of its own. A labelled one is refused, since dropping it would
    lose an attack event without trace."""
    label = labels.get(record.line_number)
    if not record.raw_text.strip() and label is None:
        return None
    try:
        return normalize_ait_record(record, host_name, simulation.start.year, label)
    except UnparseableRecordError:
        if label is not None:
            raise
        return None


def _simulation_time(archive: zipfile.ZipFile) -> _SimulationTime:
    bounds = {
        found["bound"]: datetime.fromisoformat(found["value"]).replace(tzinfo=UTC)
        for found in _DATASET_BOUND.finditer(archive.read("dataset.yaml").decode("utf-8"))
    }
    if set(bounds) != {"start", "end"}:
        raise UnparseableRecordError("dataset.yaml must name the simulation start and end")
    return _SimulationTime(start=bounds["start"], end=bounds["end"])


def _log_files(archive: zipfile.ZipFile) -> Iterator[_LogFile]:
    for name in sorted(archive.namelist()):
        parts = PurePosixPath(name).parts
        if len(parts) < 4 or parts[0] != "gather" or parts[2] != "logs" or name.endswith("/"):
            continue
        if parts[1] not in COMPANY_HOSTS:
            continue
        path_under_logs = "/".join(parts[3:])
        source_system = next(
            (system for pattern, system in SOURCE_SYSTEMS if pattern.match(path_under_logs)), None
        )
        if source_system is not None:
            yield _LogFile(name, parts[1], path_under_logs, source_system)


def _labels_of(
    archive: zipfile.ZipFile, archive_names: frozenset[str], gather_path: str, testbed: str
) -> Mapping[int, EventLabels]:
    labels_path = LABELS_ROOT + gather_path.removeprefix(GATHER_ROOT)
    if labels_path not in archive_names:
        return {}
    labels: dict[int, EventLabels] = {}
    for line in archive.read(labels_path).decode("utf-8").splitlines():
        entry = json.loads(line)
        names = set(entry["labels"])
        step = next((step for step in STEP_LABELS if step in names), None)
        if step is None:
            raise UnknownAttackStepError(
                f"{labels_path} line {entry['line']}: labels {sorted(names)} name no step in "
                f"{list(STEP_LABELS)}"
            )
        labels[int(entry["line"])] = EventLabels(run_id=testbed, step_label=step)
    return labels
