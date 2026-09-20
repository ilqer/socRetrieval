"""Maps one fixture-format line onto the normalised event. Pure: no file access, no clock."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Final

from bakeoff.adapters.raw_log_record import RawLogRecord
from bakeoff.domain.errors import UnparseableRecordError
from bakeoff.domain.events import EventEntities, EventLabels, NormalizedEvent

_LINE: Final = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) (?P<host>\S+) "
    r"(?P<program>[^\s\[:]+)(?:\[\d+\])?:? (?P<message>.+)$"
)
_FAILED_LOGIN: Final = re.compile(
    r"^Failed password for (?:invalid user )?(?P<user>\S+) from (?P<ip>\S+)"
)
_ACCEPTED_LOGIN: Final = re.compile(r"^Accepted \S+ for (?P<user>\S+) from (?P<ip>\S+)")
_TRANSFER: Final = re.compile(r"^Transferred \d+ bytes to (?P<ip>\S+) for user (?P<user>\S+)")
_SUDO: Final = re.compile(r"^(?P<user>\S+) : ")
_SESSION: Final = re.compile(r"^(?:New|Removed) session \d+ of user (?P<user>\S+)")
_PROCESS_UID: Final = re.compile(r"uid=(?P<user>\S+)")
_PROCESS_EXE: Final = re.compile(r"exe=(?P<exe>\S+)")


def normalize_fixture_record(record: RawLogRecord, labels: EventLabels | None) -> NormalizedEvent:
    match = _LINE.match(record.raw_text)
    if match is None:
        raise UnparseableRecordError(
            f"{record.source_path}:{record.line_number}: {record.raw_text!r}"
        )
    program = match["program"]
    message = match["message"]
    return NormalizedEvent(
        event_id=_event_id(record),
        timestamp_utc=datetime.strptime(match["timestamp"], "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=UTC
        ),
        source_system=record.source_system,
        severity="warning" if message.startswith("Failed") else "info",
        message=message,
        raw_line=record.raw_text,
        entities=_entities(match["host"], program, message),
        labels=labels,
    )


def _event_id(record: RawLogRecord) -> str:
    return f"{PurePosixPath(record.source_path).stem}:{record.line_number}"


def _entities(host: str, program: str, message: str) -> EventEntities:
    if program == "CMD":
        return _process_entities(host, message)
    user, source_ip, destination_ip = _account_and_addresses(message)
    return EventEntities(
        host_name=host,
        user_name=user,
        process_name=program,
        source_ip=source_ip,
        destination_ip=destination_ip,
        file_hash="",
    )


def _account_and_addresses(message: str) -> tuple[str, str, str]:
    """Returns (user, source_ip, destination_ip); an absent value is the empty string."""
    for pattern in (_FAILED_LOGIN, _ACCEPTED_LOGIN):
        found = pattern.match(message)
        if found:
            return found["user"], found["ip"], ""
    transfer = _TRANSFER.match(message)
    if transfer:
        return transfer["user"], "", transfer["ip"]
    for pattern in (_SESSION, _SUDO):
        found = pattern.match(message)
        if found:
            return found["user"], "", ""
    return "", "", ""


def _process_entities(host: str, message: str) -> EventEntities:
    user = _PROCESS_UID.search(message)
    executable = _PROCESS_EXE.search(message)
    return EventEntities(
        host_name=host,
        user_name=user["user"] if user else "",
        process_name=PurePosixPath(executable["exe"]).name if executable else "",
        source_ip="",
        destination_ip="",
        file_hash="",
    )
