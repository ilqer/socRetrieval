"""The raw-line mapping is pure, so it is pinned line by line against the hand-written fixture."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from bakeoff.adapters.fixture_normalizer import normalize_fixture_record
from bakeoff.adapters.raw_log_record import RawLogRecord
from bakeoff.domain.errors import UnparseableRecordError
from bakeoff.domain.events import EventLabels

FAILED_LOGIN = (
    "2026-03-01T09:47:02Z intranet sshd[1302]: Failed password for invalid user admin "
    "from 203.0.113.44 port 40122 ssh2"
)
ACCEPTED_LOGIN = (
    "2026-03-01T09:47:09Z intranet sshd[1305]: Accepted password for svc_backup "
    "from 203.0.113.44 port 40131 ssh2"
)
SUDO = (
    "2026-03-01T09:48:31Z intranet sudo: svc_backup : TTY=pts/7 ; PWD=/ ; USER=root ; "
    "COMMAND=/bin/bash -i"
)
TRANSFER = (
    "2026-03-01T09:58:40Z intranet sshd[1319]: Transferred 482113024 bytes to 203.0.113.44 "
    "for user svc_backup"
)
SESSION_CLOSED = (
    "2026-03-01T09:20:00Z intranet systemd-logind[880]: Removed session 409 of user alice"
)
PROCESS = (
    "2026-03-01T09:52:20Z intranet CMD uid=svc_backup pid=2418 exe=/usr/bin/ssh "
    "args=fileserver.intranet"
)


def record(raw_text: str, file_name: str = "auth.log", line_number: int = 1) -> RawLogRecord:
    return RawLogRecord(
        source_path=file_name,
        line_number=line_number,
        raw_text=raw_text,
        source_system=file_name.removesuffix(".log"),
    )


def test_a_failed_login_names_the_targeted_account_and_the_remote_address() -> None:
    event = normalize_fixture_record(record(FAILED_LOGIN, line_number=19), labels=None)

    assert event.timestamp_utc == datetime(2026, 3, 1, 9, 47, 2, tzinfo=UTC)
    assert event.entities.host_name == "intranet"
    assert event.entities.process_name == "sshd"
    assert event.entities.user_name == "admin"
    assert event.entities.source_ip == "203.0.113.44"
    assert event.entities.destination_ip == ""
    assert event.entities.file_hash == ""
    assert event.source_system == "auth"
    assert event.severity == "warning"


def test_the_raw_line_is_kept_verbatim_and_the_message_drops_only_the_prefix() -> None:
    event = normalize_fixture_record(record(FAILED_LOGIN), labels=None)

    assert event.raw_line == FAILED_LOGIN
    assert (
        event.message == "Failed password for invalid user admin from 203.0.113.44 port 40122 ssh2"
    )


def test_an_event_identifier_is_stable_and_unique_per_file_and_line() -> None:
    first = normalize_fixture_record(record(FAILED_LOGIN, "auth.log", 19), labels=None)
    again = normalize_fixture_record(record(FAILED_LOGIN, "auth.log", 19), labels=None)
    other_file = normalize_fixture_record(record(FAILED_LOGIN, "process.log", 19), labels=None)

    assert first.event_id == again.event_id == "auth:19"
    assert other_file.event_id == "process:19"


def test_a_successful_login_is_informational() -> None:
    event = normalize_fixture_record(record(ACCEPTED_LOGIN), labels=None)

    assert event.severity == "info"
    assert event.entities.user_name == "svc_backup"
    assert event.entities.source_ip == "203.0.113.44"


def test_sudo_attributes_the_event_to_the_invoking_user_not_the_target() -> None:
    event = normalize_fixture_record(record(SUDO), labels=None)

    assert event.entities.user_name == "svc_backup"
    assert event.entities.process_name == "sudo"
    assert event.entities.source_ip == ""


def test_an_outbound_transfer_puts_the_remote_address_in_the_destination() -> None:
    event = normalize_fixture_record(record(TRANSFER), labels=None)

    assert event.entities.destination_ip == "203.0.113.44"
    assert event.entities.source_ip == ""
    assert event.entities.user_name == "svc_backup"


def test_a_session_close_names_the_user_it_belongs_to() -> None:
    event = normalize_fixture_record(record(SESSION_CLOSED), labels=None)

    assert event.entities.user_name == "alice"
    assert event.entities.process_name == "systemd-logind"


def test_a_process_line_takes_its_process_from_the_executable_basename() -> None:
    event = normalize_fixture_record(record(PROCESS, "process.log", 6), labels=None)

    assert event.entities.process_name == "ssh"
    assert event.entities.user_name == "svc_backup"
    assert event.source_system == "process"


def test_labels_are_attached_when_given_and_absent_otherwise() -> None:
    labels = EventLabels(run_id="r1", step_label="T1110.001")

    labelled = normalize_fixture_record(record(FAILED_LOGIN), labels=labels)
    unlabelled = normalize_fixture_record(record(FAILED_LOGIN), labels=None)

    assert labelled.labels == labels
    assert labelled.is_attack_labelled
    assert unlabelled.labels is None
    assert not unlabelled.is_attack_labelled


@pytest.mark.parametrize(
    "malformed",
    [
        "",
        "not a log line at all",
        "yesterday intranet sshd[1]: Accepted password for a from 10.0.0.1 port 1 ssh2",
        "2026-03-01T09:00:01 intranet sshd[1]: no timezone on this timestamp",
    ],
)
def test_a_line_that_does_not_match_the_format_is_refused_loudly(malformed: str) -> None:
    with pytest.raises(UnparseableRecordError):
        normalize_fixture_record(record(malformed), labels=None)
