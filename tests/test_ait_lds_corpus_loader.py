"""The AIT-LDS loader, read through the port the corpus build calls, against small testbed zips.

Every line below is written in the format the real testbeds use. The expected values are read off
the line by hand, never produced by the loader's own parsing.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from ait_lds_builders import write_testbed
from bakeoff.adapters.ait_lds_corpus_loader import AitLdsCorpusLoader
from bakeoff.domain.errors import (
    CorpusNotAvailableError,
    DanglingLabelError,
    UnknownAttackStepError,
    UnparseableRecordError,
)
from bakeoff.domain.events import EventEntities, EventLabels, NormalizedEvent


def load(corpus_directory: Path) -> list[NormalizedEvent]:
    return list(AitLdsCorpusLoader().load(corpus_directory))


def test_an_auth_log_line_becomes_one_event_on_the_host_whose_directory_holds_it(
    tmp_path: Path,
) -> None:
    write_testbed(
        tmp_path,
        "russellmitchell",
        {
            "intranet_server/logs/auth.log": [
                "Jan 24 04:37:40 intranet-server su[27950]: Successful su for jhall by www-data",
            ]
        },
    )

    (event,) = load(tmp_path)

    assert event.event_id == "russellmitchell/intranet_server/auth.log:1"
    assert event.timestamp_utc == datetime(2022, 1, 24, 4, 37, 40, tzinfo=UTC)
    assert event.source_system == "auth"
    assert event.message == "Successful su for jhall by www-data"
    assert event.raw_line == (
        "Jan 24 04:37:40 intranet-server su[27950]: Successful su for jhall by www-data"
    )
    assert event.entities == EventEntities(
        host_name="intranet_server",
        user_name="jhall",
        process_name="su",
        source_ip="",
        destination_ip="",
        file_hash="",
    )
    assert event.labels is None


def test_only_the_company_hosts_logs_that_a_soc_collects_are_loaded(tmp_path: Path) -> None:
    line = "Jan 24 04:37:40 intranet-server su[27950]: Successful su for jhall by www-data"
    write_testbed(
        tmp_path,
        "fox",
        {
            "intranet_server/logs/auth.log": [line],
            "intranet_server/logs/auth.log.1": [line],
            # The attacker's own machine would hand every retriever the answer.
            "attacker_0/logs/auth.log": [line],
            # The simulated internet's resolver and another company's mail server.
            "inet-dns/logs/auth.log": [line],
            "hayes_mail/logs/auth.log": [line],
            # Simulation bookkeeping, network telemetry and metrics are not log events.
            "internal_employee_0/logs/sm.log": [line],
            "intranet_server/logs/suricata/eve.json": ['{"event_type": "flow"}'],
            "monitoring/logs/logstash/intranet-server/2022-01-24-system.cpu.log": ["{}"],
            # Duplicates of syslog under other rsyslog facilities.
            "mail/logs/mail.log": [line],
            "mail/logs/messages": [line],
        },
    )

    assert sorted(event.event_id for event in load(tmp_path)) == [
        "fox/intranet_server/auth.log.1:1",
        "fox/intranet_server/auth.log:1",
    ]


def test_lines_outside_the_simulation_time_are_left_out(tmp_path: Path) -> None:
    write_testbed(
        tmp_path,
        "wilson",
        {
            "vpn/logs/auth.log": [
                "Jan 20 23:59:59 vpn su[1]: Successful su for a by b",
                "Jan 21 00:00:00 vpn su[1]: Successful su for c by d",
                "Jan 24 23:59:59 vpn su[1]: Successful su for e by f",
                "Jan 25 00:00:00 vpn su[1]: Successful su for g by h",
            ]
        },
    )

    assert [event.entities.user_name for event in load(tmp_path)] == ["c", "e"]


def only_event(tmp_path: Path, path: str, line: str) -> NormalizedEvent:
    write_testbed(tmp_path, "santos", {path: [line]})
    (event,) = load(tmp_path)
    return event


def entities(
    host: str, user: str = "", process: str = "", source_ip: str = "", destination_ip: str = ""
) -> EventEntities:
    return EventEntities(host, user, process, source_ip, destination_ip, file_hash="")


@pytest.mark.parametrize(
    ("line", "expected_entities", "severity"),
    [
        (
            "Jan 22 11:21:32 internal-share sshd[21166]: Failed password for invalid user admin "
            "from 172.21.128.119 port 43932 ssh2",
            entities("internal_share", "admin", "sshd", "172.21.128.119"),
            "warning",
        ),
        (
            "Jan 22 11:21:40 internal-share sshd[21166]: Accepted password for gmorgan from "
            "172.21.128.119 port 43940 ssh2",
            entities("internal_share", "gmorgan", "sshd", "172.21.128.119"),
            "info",
        ),
        (
            "Jan 22 11:58:29 internal-share sudo:  gmorgan : TTY=pts/1 ; PWD=/tmp ; USER=root ; "
            "COMMAND=/bin/cat /etc/shadow",
            entities("internal_share", "gmorgan", "sudo"),
            "info",
        ),
        (
            "Jan 22 06:39:01 internal-share CRON[23064]: pam_unix(cron:session): session opened "
            "for user root by (uid=0)",
            entities("internal_share", "root", "CRON"),
            "info",
        ),
    ],
)
def test_auth_log_lines_name_the_account_and_the_address_they_came_from(
    tmp_path: Path, line: str, expected_entities: EventEntities, severity: str
) -> None:
    event = only_event(tmp_path, "internal_share/logs/auth.log", line)

    assert event.entities == expected_entities
    assert event.severity == severity


def test_a_sudo_message_loses_the_padding_sudo_puts_before_the_account(tmp_path: Path) -> None:
    event = only_event(
        tmp_path,
        "internal_share/logs/auth.log",
        "Jan 22 11:58:29 internal-share sudo:  gmorgan : TTY=pts/1 ; PWD=/tmp ; USER=root ; "
        "COMMAND=/bin/cat /etc/shadow",
    )

    assert (
        event.message == "gmorgan : TTY=pts/1 ; PWD=/tmp ; USER=root ; COMMAND=/bin/cat /etc/shadow"
    )


def test_a_syslog_cron_line_names_the_account_the_job_ran_as(tmp_path: Path) -> None:
    event = only_event(
        tmp_path,
        "intranet_server/logs/syslog.1",
        "Jan 22 06:39:01 intranet-server CRON[19526]: (root) CMD (/usr/lib/php/sessionclean)",
    )

    assert event.source_system == "syslog"
    assert event.entities == entities("intranet_server", "root", "CRON")
    assert event.message == "(root) CMD (/usr/lib/php/sessionclean)"


@pytest.mark.parametrize(
    ("message", "source_ip", "destination_ip"),
    [
        ("query[A] intranet.smith.santos.com from 192.168.104.155", "192.168.104.155", ""),
        ("forwarded intranet.smith.santos.com to 192.168.231.254", "", "192.168.231.254"),
        # The resolved address is not an endpoint of this event, so it names neither side.
        ("reply intranet.smith.santos.com is 192.168.104.155", "", ""),
        ("cached security.ubuntu.com is 91.189.91.38", "", ""),
    ],
)
def test_a_dnsmasq_line_names_the_asking_host_or_the_upstream_server(
    tmp_path: Path, message: str, source_ip: str, destination_ip: str
) -> None:
    event = only_event(
        tmp_path, "inet-firewall/logs/dnsmasq.log", f"Jan 22 00:28:07 dnsmasq[14919]: {message}"
    )

    assert event.timestamp_utc == datetime(2022, 1, 22, 0, 28, 7, tzinfo=UTC)
    assert event.source_system == "dnsmasq"
    assert event.message == message
    assert event.entities == entities("inet-firewall", "", "dnsmasq", source_ip, destination_ip)


@pytest.mark.parametrize(
    ("path", "line", "expected_entities", "severity", "message"),
    [
        (
            "intranet_server/logs/apache2/intranet.smith.santos.com-access.log.2",
            '172.21.128.119 - - [22/Jan/2022:11:21:38 +0000] "GET /wp-login.php HTTP/1.0" 404 '
            '363 "-" "WPScan v3.8.20"',
            entities("intranet_server", "", "apache2", "172.21.128.119"),
            "warning",
            '"GET /wp-login.php HTTP/1.0" 404 363 "-" "WPScan v3.8.20"',
        ),
        (
            "cloud_share/logs/apache2/other_vhosts_access.log",
            "cloud.dmz.smith.santos.com:443 172.21.129.224 - alice [22/Jan/2022:11:21:38 +0000] "
            '"GET /index.php/login HTTP/1.1" 200 2843 "-" "HeadlessChrome/95"',
            entities("cloud_share", "alice", "apache2", "172.21.129.224"),
            "info",
            'cloud.dmz.smith.santos.com:443 "GET /index.php/login HTTP/1.1" 200 2843 "-" '
            '"HeadlessChrome/95"',
        ),
        (
            "mail/logs/horde/horde-access.log",
            '172.21.130.68 - - [22/Jan/2022:11:21:38 +0000] "POST /login.php HTTP/1.1" 500 12 '
            '"-" "HeadlessChrome/97"',
            entities("mail", "", "apache2", "172.21.130.68"),
            "error",
            '"POST /login.php HTTP/1.1" 500 12 "-" "HeadlessChrome/97"',
        ),
    ],
)
def test_a_web_access_line_names_its_client_and_its_status_sets_the_severity(
    tmp_path: Path,
    path: str,
    line: str,
    expected_entities: EventEntities,
    severity: str,
    message: str,
) -> None:
    event = only_event(tmp_path, path, line)

    assert event.timestamp_utc == datetime(2022, 1, 22, 11, 21, 38, tzinfo=UTC)
    assert event.entities == expected_entities
    assert event.severity == severity
    assert event.message == message


@pytest.mark.parametrize(
    ("line", "source_ip", "severity", "message"),
    [
        (
            "[Sat Jan 22 03:57:26.696483 2022] [authz_core:error] [pid 25711] [client "
            "172.19.131.174:36072] AH01630: client denied by server configuration: /var/www/.hta",
            "172.19.131.174",
            "error",
            "[authz_core:error] AH01630: client denied by server configuration: /var/www/.hta",
        ),
        (
            "[Sat Jan 22 03:57:26.285988 2022] [mpm_prefork:notice] [pid 29644] AH00163: "
            "Apache/2.4.29 (Ubuntu) configured -- resuming normal operations",
            "",
            "notice",
            "[mpm_prefork:notice] AH00163: Apache/2.4.29 (Ubuntu) configured -- resuming normal "
            "operations",
        ),
        (
            "[Sat Jan 22 03:57:26.100000 2022] [ssl:warn] [pid 29644] AH01909: certificate warning",
            "",
            "warning",
            "[ssl:warn] AH01909: certificate warning",
        ),
    ],
)
def test_an_apache_error_line_keeps_its_own_level_and_names_its_client(
    tmp_path: Path, line: str, source_ip: str, severity: str, message: str
) -> None:
    event = only_event(tmp_path, "webserver/logs/apache2/error.log.1", line)

    assert event.source_system == "apache_error"
    assert event.timestamp_utc.replace(microsecond=0) == datetime(
        2022, 1, 22, 3, 57, 26, tzinfo=UTC
    )
    assert event.entities == entities("webserver", "", "apache2", source_ip)
    assert event.severity == severity
    assert event.message == message


@pytest.mark.parametrize(
    ("line", "expected_entities", "severity", "message"),
    [
        (
            "type=USER_AUTH msg=audit(1642999060.603:2226): pid=27950 uid=33 auid=4294967295 "
            'ses=4294967295 msg=\'op=PAM:authentication acct="jhall" exe="/bin/su" hostname=? '
            "addr=? terminal=/dev/pts/1 res=success'",
            entities("intranet_server", "jhall", "su"),
            "info",
            "type=USER_AUTH pid=27950 uid=33 auid=4294967295 ses=4294967295 "
            'msg=\'op=PAM:authentication acct="jhall" exe="/bin/su" hostname=? addr=? '
            "terminal=/dev/pts/1 res=success'",
        ),
        (
            "type=USER_AUTH msg=audit(1642999060.603:1446): pid=7886 uid=0 auid=4294967295 "
            'ses=4294967295 msg=\'op=PAM:authentication acct="danny.jarvis" '
            'exe="/usr/lib/dovecot/auth" hostname=172.21.131.50 addr=172.21.131.50 '
            "terminal=dovecot res=failed'",
            entities("intranet_server", "danny.jarvis", "auth", "172.21.131.50"),
            "warning",
            None,
        ),
        (
            "type=SYSCALL msg=audit(1642999060.603:179): arch=c000003e syscall=1 success=yes "
            'exit=44953 ppid=2214 pid=2215 auid=4294967295 uid=0 comm="apparmor_parser" '
            'exe="/sbin/apparmor_parser" key=(null)',
            entities("intranet_server", "", "apparmor_parser"),
            "info",
            None,
        ),
    ],
)
def test_an_audit_record_is_timed_by_its_epoch_and_names_account_executable_and_address(
    tmp_path: Path,
    line: str,
    expected_entities: EventEntities,
    severity: str,
    message: str | None,
) -> None:
    event = only_event(tmp_path, "intranet_server/logs/audit/audit.log", line)

    assert event.source_system == "audit"
    assert event.timestamp_utc == datetime(2022, 1, 24, 4, 37, 40, 603000, tzinfo=UTC)
    assert event.entities == expected_entities
    assert event.severity == severity
    if message is not None:
        assert event.message == message


@pytest.mark.parametrize(
    ("line", "expected_entities", "severity", "message"),
    [
        (
            "2022-01-24 03:01:01 jhall/192.168.230.122:53581 PUSH: Received control message: "
            "'PUSH_REQUEST'",
            entities("vpn", "jhall", "openvpn", "192.168.230.122"),
            "info",
            "PUSH: Received control message: 'PUSH_REQUEST'",
        ),
        (
            "2022-01-24 03:01:01 192.168.230.122:53581 TLS Error: TLS handshake failed",
            entities("vpn", "", "openvpn", "192.168.230.122"),
            "warning",
            "TLS Error: TLS handshake failed",
        ),
        (
            "2022-01-24 03:01:01 Initialization Sequence Completed",
            entities("vpn", "", "openvpn"),
            "info",
            "Initialization Sequence Completed",
        ),
    ],
)
def test_an_openvpn_line_names_the_certificate_holder_and_the_client_address(
    tmp_path: Path, line: str, expected_entities: EventEntities, severity: str, message: str
) -> None:
    event = only_event(tmp_path, "vpn/logs/openvpn.log", line)

    assert event.timestamp_utc == datetime(2022, 1, 24, 3, 1, 1, tzinfo=UTC)
    assert event.entities == expected_entities
    assert event.severity == severity
    assert event.message == message


@pytest.mark.parametrize(
    ("message", "expected_entities"),
    [
        (
            "1n8cYf-0002xY-SH <= jennifer.villegas@smith.santos.com H=mailserver (mail) "
            "[10.229.0.32] P=esmtps S=1060",
            entities("mail", "", "exim4", source_ip="10.229.0.32"),
        ),
        (
            "1n8cYf-0002xY-SH => jamie.walsh@hayes.santos.com R=dnslookup T=remote_smtp "
            'H=smtp.hayes.santos.com [10.229.2.25] C="250 OK"',
            entities("mail", "", "exim4", destination_ip="10.229.2.25"),
        ),
        (
            "1nCFGM-0003qh-6E <= root@mailserver.smith.santos.com U=root P=local S=2261",
            entities("mail", "root", "exim4"),
        ),
        (
            "1n8cYf-0002xY-SH == jamie.walsh@hayes.santos.com R=dnslookup T=remote_smtp "
            "H=smtp.hayes.santos.com [10.229.2.25] defer (-53): retry time not reached",
            entities("mail", "", "exim4", destination_ip="10.229.2.25"),
        ),
        ("Start queue run: pid=11431", entities("mail", "", "exim4")),
    ],
)
def test_an_exim_line_names_the_sender_on_arrival_and_the_recipient_host_on_delivery(
    tmp_path: Path, message: str, expected_entities: EventEntities
) -> None:
    event = only_event(tmp_path, "mail/logs/exim4/mainlog.2", f"2022-01-22 06:29:01 {message}")

    assert event.source_system == "exim"
    assert event.timestamp_utc == datetime(2022, 1, 22, 6, 29, 1, tzinfo=UTC)
    assert event.entities == expected_entities
    assert event.message == message


def test_a_suricata_alert_names_both_endpoints_and_is_an_alert(tmp_path: Path) -> None:
    event = only_event(
        tmp_path,
        "intranet_server/logs/suricata/fast.log",
        "01/22/2022-11:21:40.500437  [**] [1:2013504:6] ET SCAN Nmap Scripting Engine User-Agent "
        "Detected [**] [Classification: Web Application Attack] [Priority: 1] {TCP} "
        "172.21.128.119:56670 -> 192.168.104.155:80",
    )

    assert event.source_system == "suricata"
    assert event.timestamp_utc == datetime(2022, 1, 22, 11, 21, 40, 500437, tzinfo=UTC)
    assert event.severity == "alert"
    assert event.entities == entities(
        "intranet_server", "", "suricata", "172.21.128.119", "192.168.104.155"
    )
    assert event.message == (
        "[1:2013504:6] ET SCAN Nmap Scripting Engine User-Agent Detected [**] [Classification: "
        "Web Application Attack] [Priority: 1] {TCP} 172.21.128.119:56670 -> 192.168.104.155:80"
    )


def test_a_labelled_line_carries_its_testbed_as_the_run_and_its_attack_step(
    tmp_path: Path,
) -> None:
    write_testbed(
        tmp_path,
        "santos",
        {
            "intranet_server/logs/auth.log": [
                "Jan 24 04:25:05 intranet-server CRON[22883]: pam_unix(cron:session): session "
                "closed for user root",
                "Jan 24 04:37:40 intranet-server su[27950]: Successful su for jhall by www-data",
            ]
        },
        labels={"intranet_server/logs/auth.log": [(2, ["attacker_change_user", "escalate"])]},
    )

    benign, attack = load(tmp_path)

    assert benign.labels is None
    assert attack.labels == EventLabels(run_id="santos", step_label="attacker_change_user")


@pytest.mark.parametrize(
    ("names", "step"),
    [
        (["attacker_http", "foothold", "dirb"], "dirb"),
        (["foothold", "wpscan"], "wpscan"),
        (["dnsteal", "attacker", "dnsteal-received"], "dnsteal"),
        (
            ["escalated_command", "escalated_sudo_command", "escalate", "escalated_sudo_session"],
            "escalated_sudo_command",
        ),
        # One sudo line is labelled both as the user switch and as the command it ran.
        (
            ["attacker_change_user", "escalate", "escalated_command", "escalated_sudo_command"],
            "escalated_sudo_command",
        ),
    ],
)
def test_the_step_is_the_testbeds_own_step_name_never_a_phase_or_a_grouping(
    tmp_path: Path, names: list[str], step: str
) -> None:
    write_testbed(
        tmp_path,
        "wardbeck",
        {"vpn/logs/auth.log": ["Jan 22 06:39:01 vpn su[1]: Successful su for a by b"]},
        labels={"vpn/logs/auth.log": [(1, names)]},
    )

    (event,) = load(tmp_path)

    assert event.labels == EventLabels(run_id="wardbeck", step_label=step)


def test_a_label_naming_no_known_step_is_refused_rather_than_guessed(tmp_path: Path) -> None:
    write_testbed(
        tmp_path,
        "wardbeck",
        {"vpn/logs/auth.log": ["Jan 22 06:39:01 vpn su[1]: Successful su for a by b"]},
        labels={"vpn/logs/auth.log": [(1, ["foothold", "a_step_nobody_declared"])]},
    )

    with pytest.raises(UnknownAttackStepError, match="a_step_nobody_declared"):
        load(tmp_path)


def test_an_unparseable_benign_line_is_skipped_and_blank_lines_are_not_events(
    tmp_path: Path,
) -> None:
    write_testbed(
        tmp_path,
        "shaw",
        {
            "vpn/logs/auth.log": [
                "Jan 22 06:39:01 vpn su[1]: Successful su for a by b",
                "",
                "a continuation line with no header",
                "Jan 22 06:39:02 vpn su[1]: Successful su for c by d",
            ]
        },
    )

    assert [event.event_id for event in load(tmp_path)] == [
        "shaw/vpn/auth.log:1",
        "shaw/vpn/auth.log:4",
    ]


def test_an_unparseable_attack_line_is_refused_because_dropping_it_would_lose_a_label(
    tmp_path: Path,
) -> None:
    write_testbed(
        tmp_path,
        "shaw",
        {"vpn/logs/auth.log": ["a continuation line with no header"]},
        labels={"vpn/logs/auth.log": [(1, ["foothold", "attacker_vpn"])]},
    )

    with pytest.raises(UnparseableRecordError, match="shaw/vpn/auth.log:1"):
        load(tmp_path)


def test_a_labelled_line_outside_the_simulation_time_is_refused_rather_than_dropped(
    tmp_path: Path,
) -> None:
    """The publisher trims labelled files to the simulation time, so this cannot happen in a
    faithful copy; if it does, dropping the line would lose an attack event without trace."""
    write_testbed(
        tmp_path,
        "shaw",
        {"vpn/logs/auth.log": ["Jan 26 06:39:01 vpn su[1]: Successful su for a by b"]},
        labels={"vpn/logs/auth.log": [(1, ["foothold", "attacker_vpn"])]},
    )

    with pytest.raises(DanglingLabelError, match="shaw/vpn/auth.log:1"):
        load(tmp_path)


def test_only_a_newline_ends_a_line_so_labels_keep_pointing_at_the_right_lines(
    tmp_path: Path,
) -> None:
    """The labels count lines by newline. A stray carriage return inside a line must not shift
    every later line number, or each label would land on the wrong event."""
    write_testbed(
        tmp_path,
        "shaw",
        {
            "intranet_server/logs/apache2/access.log": [
                '10.0.0.1 - - [22/Jan/2022:06:39:01 +0000] "GET /a\rb HTTP/1.1" 404 1 "-" "-"',
                '10.0.0.2 - - [22/Jan/2022:06:39:02 +0000] "GET /c HTTP/1.1" 200 1 "-" "-"',
            ]
        },
        labels={"intranet_server/logs/apache2/access.log": [(2, ["foothold", "dirb"])]},
    )

    first, second = load(tmp_path)

    assert first.labels is None
    assert second.entities.source_ip == "10.0.0.2"
    assert second.labels == EventLabels(run_id="shaw", step_label="dirb")


def test_a_label_pointing_past_the_end_of_its_file_is_refused(tmp_path: Path) -> None:
    write_testbed(
        tmp_path,
        "shaw",
        {"vpn/logs/auth.log": ["Jan 22 06:39:01 vpn su[1]: Successful su for a by b"]},
        labels={"vpn/logs/auth.log": [(7, ["foothold", "attacker_vpn"])]},
    )

    with pytest.raises(DanglingLabelError, match="shaw/vpn/auth.log:7"):
        load(tmp_path)


def test_events_stream_in_archive_file_and_line_order_so_every_read_sees_one_sequence(
    tmp_path: Path,
) -> None:
    """The build reads the corpus twice and mines templates in read order, so the order must be a
    fixed property of the archives; time order is the sampler's job, not the loader's."""
    write_testbed(
        tmp_path,
        "wilson",
        {
            "vpn/logs/syslog": ["Jan 22 06:39:00 vpn cron[1]: tick"],
            "vpn/logs/auth.log": [
                "Jan 22 06:39:02 vpn su[1]: Successful su for a by b",
                "Jan 22 06:39:01 vpn su[1]: Successful su for a by b",
            ],
        },
    )
    write_testbed(
        tmp_path,
        "fox",
        {"vpn/logs/auth.log": ["Jan 22 06:39:03 vpn su[1]: Successful su for a by b"]},
    )

    assert [event.event_id for event in load(tmp_path)] == [
        "fox/vpn/auth.log:1",
        "wilson/vpn/auth.log:1",
        "wilson/vpn/auth.log:2",
        "wilson/vpn/syslog:1",
    ]


def test_events_are_handed_out_as_they_are_read_rather_than_after_the_whole_corpus(
    tmp_path: Path,
) -> None:
    write_testbed(
        tmp_path,
        "fox",
        {"vpn/logs/auth.log": ["Jan 22 06:39:03 vpn su[1]: Successful su for a by b"]},
    )
    (tmp_path / "wilson_no-pcaps.zip").write_bytes(b"not reached yet")

    events = AitLdsCorpusLoader().load(tmp_path)

    assert next(events).event_id == "fox/vpn/auth.log:1"


def test_a_directory_without_testbed_archives_is_not_a_corpus(tmp_path: Path) -> None:
    with pytest.raises(CorpusNotAvailableError, match="no AIT-LDS archives"):
        load(tmp_path)
