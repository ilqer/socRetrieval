"""Maps one AIT-LDS log line onto the normalised event. Pure: no file access, no clock.

Every format below timestamps in UTC; syslog-style lines omit the year, which the testbed's
simulation start supplies. The host is the testbed directory the file sits in, not the name a line
prints, because several formats print none and the rest spell it differently.

An absent value is the empty string. An address is recorded only where the line names it as an
endpoint of what happened: the client of a request, the peer of a login, the upstream a query was
forwarded to. An address a line merely mentions, such as the answer to a DNS query, is left in the
message.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

from bakeoff.adapters.raw_log_record import RawLogRecord
from bakeoff.domain.errors import UnparseableRecordError
from bakeoff.domain.events import EventEntities, EventLabels, NormalizedEvent

_SYSLOG: Final = re.compile(
    r"^(?P<timestamp>[A-Z][a-z]{2} [ \d]\d \d{2}:\d{2}:\d{2}) (?P<host>\S+) "
    r"(?P<program>[^\s\[:]+)(?:\[\d+\])?:\s*(?P<message>.*)$"
)
_DNSMASQ: Final = re.compile(
    r"^(?P<timestamp>[A-Z][a-z]{2} [ \d]\d \d{2}:\d{2}:\d{2}) (?P<program>dnsmasq)"
    r"(?:\[\d+\])?:\s*(?P<message>.*)$"
)

_ACCOUNT_PATTERNS: Final = tuple(
    re.compile(pattern)
    for pattern in (
        r"^(?:Failed|Accepted) \S+ for (?:invalid user )?(?P<user>\S+) from ",
        r"^Invalid user (?P<user>\S+) from ",
        r"^Successful su for (?P<user>\S+) by ",
        r"^(?P<user>[^\s:]+) : TTY=",
        r"^\((?P<user>[^)]+)\) CMD ",
        r"session (?:opened|closed) for user (?P<user>[^\s(]+)",
    )
)
_PEER_ADDRESS: Final = re.compile(r"\bfrom (?P<ip>\d{1,3}(?:\.\d{1,3}){3}|[0-9a-f:]+:[0-9a-f:]*)\b")
_REPORTS_FAILURE: Final = re.compile(r"(?i)\b(?:fail(?:ed|ure)?|invalid|error|denied|refused)\b")
_DNS_QUERY: Final = re.compile(r"^query\[[^\]]+\] \S+ from (?P<ip>\S+)$")
_DNS_FORWARD: Final = re.compile(r"^forwarded \S+ to (?P<ip>\S+)$")

_WEB_ACCESS: Final = re.compile(
    r"^(?:(?P<vhost>\S+:\d+) )?(?P<client>\S+) \S+ (?P<user>\S+) \[(?P<timestamp>[^\]]+)\] "
    r"(?P<request>.*)$"
)
_HTTP_STATUS: Final = re.compile(r'^"(?:[^"\\]|\\.)*" (?P<status>\d{3})\b')

_APACHE_ERROR: Final = re.compile(
    r"^\[(?P<timestamp>[A-Z][a-z]{2} [A-Z][a-z]{2} [ \d]\d \d{2}:\d{2}:\d{2}(?:\.\d+)? \d{4})\] "
    r"\[(?P<module>[^:\]]*):(?P<level>\w+)\](?: \[pid [^\]]+\])?(?: \[client (?P<client>[^\]]+)\])?"
    r" (?P<message>.*)$"
)
_APACHE_LEVEL_NAMES: Final = {
    "warn": "warning",
    "crit": "critical",
    "alert": "critical",
    "emerg": "critical",
}

_AUDIT: Final = re.compile(
    r"^type=(?P<type>\S+) msg=audit\((?P<seconds>\d+)\.(?P<fraction>\d+):\d+\): (?P<fields>.*)$"
)
_AUDIT_ACCOUNT: Final = re.compile(r'\bacct="(?P<user>[^"]+)"')
_AUDIT_EXECUTABLE: Final = re.compile(r'\bexe="(?:[^"]*/)?(?P<name>[^"/]+)"')
_AUDIT_COMMAND: Final = re.compile(r'\bcomm="(?P<name>[^"]+)"')
_AUDIT_ADDRESS: Final = re.compile(r"\baddr=(?P<ip>\d{1,3}(?:\.\d{1,3}){3})\b")
_AUDIT_FAILURE: Final = re.compile(r"\b(?:res=failed|success=no)\b")

_OPENVPN: Final = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) "
    r"(?:(?:(?P<user>[^/\s]+)/)?(?P<client>\d{1,3}(?:\.\d{1,3}){3}):\d+ )?(?P<message>.*)$"
)

_EXIM: Final = re.compile(r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) (?P<message>.*)$")
_EXIM_HOST_ADDRESS: Final = re.compile(r"\[(?P<ip>\d{1,3}(?:\.\d{1,3}){3})\]")
_EXIM_DELIVERY: Final = re.compile(r"^\S+ (?:=>|->|==|\*\*) ")
_EXIM_ACCOUNT: Final = (re.compile(r"\bU=(?P<user>\S+)"), re.compile(r"\bA=\w+:(?P<user>\S+)"))
_EXIM_FAILURE: Final = re.compile(r"^\S+ \*\* ")

_SURICATA: Final = re.compile(
    r"^(?P<timestamp>\d{2}/\d{2}/\d{4}-\d{2}:\d{2}:\d{2}\.\d+)\s+\[\*\*\] "
    r"(?P<message>.*\{[^}]+\} (?P<source>\S+) -> (?P<destination>\S+))$"
)


@dataclass(frozen=True, slots=True)
class _ParsedLine:
    timestamp_utc: datetime
    process_name: str
    message: str
    severity: str
    user_name: str = ""
    source_ip: str = ""
    destination_ip: str = ""


def normalize_ait_record(
    record: RawLogRecord,
    host_name: str,
    year: int,
    labels: EventLabels | None,
) -> NormalizedEvent:
    parsed = _PARSERS[record.source_system](record.raw_text, year)
    if parsed is None:
        raise UnparseableRecordError(
            f"{record.source_path}:{record.line_number}: {record.raw_text!r}"
        )
    return NormalizedEvent(
        event_id=f"{record.source_path}:{record.line_number}",
        timestamp_utc=parsed.timestamp_utc,
        source_system=record.source_system,
        severity=sys.intern(parsed.severity),
        message=parsed.message,
        raw_line=record.raw_text,
        # Entity values repeat across millions of events; one shared copy of each keeps a corpus
        # that the build must hold without its text within a laptop's memory.
        entities=EventEntities(
            host_name=host_name,
            user_name=sys.intern(parsed.user_name),
            process_name=sys.intern(parsed.process_name),
            source_ip=sys.intern(parsed.source_ip),
            destination_ip=sys.intern(parsed.destination_ip),
            file_hash="",
        ),
        labels=labels,
    )


def _syslog_line(raw_text: str, year: int) -> _ParsedLine | None:
    """auth.log and syslog. rsyslog's default template drops the level, so a line is a warning
    when its message reports a failure and informational otherwise."""
    match = _SYSLOG.match(raw_text)
    if match is None:
        return None
    message = match["message"]
    peer = _PEER_ADDRESS.search(message)
    return _ParsedLine(
        timestamp_utc=_syslog_instant(match["timestamp"], year),
        process_name=match["program"],
        message=message,
        severity="warning" if _REPORTS_FAILURE.search(message) else "info",
        user_name=_first_group(_ACCOUNT_PATTERNS, message, "user"),
        source_ip=peer["ip"] if peer else "",
    )


def _dnsmasq_line(raw_text: str, year: int) -> _ParsedLine | None:
    match = _DNSMASQ.match(raw_text)
    if match is None:
        return None
    message = match["message"]
    return _ParsedLine(
        timestamp_utc=_syslog_instant(match["timestamp"], year),
        process_name=match["program"],
        message=message,
        severity="info",
        source_ip=_first_group((_DNS_QUERY,), message, "ip"),
        destination_ip=_first_group((_DNS_FORWARD,), message, "ip"),
    )


def _web_access_line(raw_text: str, _year: int) -> _ParsedLine | None:
    """Apache's combined format, with the virtual host in front where the file holds several.
    A client error is a warning and a server error an error, as the status class says."""
    match = _WEB_ACCESS.match(raw_text)
    if match is None:
        return None
    status = _HTTP_STATUS.match(match["request"])
    if status is None:
        return None
    status_class = status["status"][0]
    return _ParsedLine(
        timestamp_utc=datetime.strptime(match["timestamp"], "%d/%b/%Y:%H:%M:%S %z").astimezone(UTC),
        process_name="apache2",
        message=f"{match['vhost']} {match['request']}" if match["vhost"] else match["request"],
        severity={"5": "error", "4": "warning"}.get(status_class, "info"),
        user_name="" if match["user"] == "-" else match["user"],
        source_ip=match["client"],
    )


def _apache_error_line(raw_text: str, _year: int) -> _ParsedLine | None:
    match = _APACHE_ERROR.match(raw_text)
    if match is None:
        return None
    timestamp = match["timestamp"]
    layout = "%a %b %d %H:%M:%S.%f %Y" if "." in timestamp else "%a %b %d %H:%M:%S %Y"
    level = match["level"]
    return _ParsedLine(
        timestamp_utc=datetime.strptime(timestamp, layout).replace(tzinfo=UTC),
        process_name="apache2",
        message=f"[{match['module']}:{level}] {match['message']}",
        severity=_APACHE_LEVEL_NAMES.get(level, level),
        source_ip=_without_port(match["client"] or ""),
    )


def _audit_line(raw_text: str, _year: int) -> _ParsedLine | None:
    """An audit record is timed by the epoch in its identifier, the one clock the format has."""
    match = _AUDIT.match(raw_text)
    if match is None:
        return None
    fields = match["fields"]
    executable = _AUDIT_EXECUTABLE.search(fields) or _AUDIT_COMMAND.search(fields)
    return _ParsedLine(
        timestamp_utc=datetime.fromtimestamp(int(match["seconds"]), UTC).replace(
            microsecond=int(match["fraction"].ljust(6, "0")[:6])
        ),
        process_name=executable["name"] if executable else "",
        message=f"type={match['type']} {fields}",
        severity="warning" if _AUDIT_FAILURE.search(fields) else "info",
        user_name=_first_group((_AUDIT_ACCOUNT,), fields, "user"),
        source_ip=_first_group((_AUDIT_ADDRESS,), fields, "ip"),
    )


def _openvpn_line(raw_text: str, _year: int) -> _ParsedLine | None:
    """A client line starts with `common-name/address:port`, or with the address alone before
    the certificate is verified; the common name is the account."""
    match = _OPENVPN.match(raw_text)
    if match is None:
        return None
    message = match["message"]
    return _ParsedLine(
        timestamp_utc=_dashed_instant(match["timestamp"]),
        process_name="openvpn",
        message=message,
        severity="warning" if _REPORTS_FAILURE.search(message) else "info",
        user_name=match["user"] or "",
        source_ip=match["client"] or "",
    )


def _exim_line(raw_text: str, _year: int) -> _ParsedLine | None:
    """The bracketed host address is the sender on arrival and on a rejection, and the receiving
    server on a delivery (`=>`, `->`), a deferred one (`==`) or a failed one (`**`)."""
    match = _EXIM.match(raw_text)
    if match is None:
        return None
    message = match["message"]
    host_address = _first_group((_EXIM_HOST_ADDRESS,), message, "ip")
    is_delivery = _EXIM_DELIVERY.match(message) is not None
    reports_failure = _EXIM_FAILURE.match(message) or _REPORTS_FAILURE.search(message)
    return _ParsedLine(
        timestamp_utc=_dashed_instant(match["timestamp"]),
        process_name="exim4",
        message=message,
        severity="warning" if reports_failure else "info",
        user_name=_first_group(_EXIM_ACCOUNT, message, "user"),
        source_ip="" if is_delivery else host_address,
        destination_ip=host_address if is_delivery else "",
    )


def _suricata_line(raw_text: str, _year: int) -> _ParsedLine | None:
    """`fast.log` holds alerts only, so every line is one; its priority stays in the message."""
    match = _SURICATA.match(raw_text)
    if match is None:
        return None
    return _ParsedLine(
        timestamp_utc=datetime.strptime(match["timestamp"], "%m/%d/%Y-%H:%M:%S.%f").replace(
            tzinfo=UTC
        ),
        process_name="suricata",
        message=match["message"],
        severity="alert",
        source_ip=_without_port(match["source"]),
        destination_ip=_without_port(match["destination"]),
    )


def _syslog_instant(timestamp: str, year: int) -> datetime:
    return datetime.strptime(f"{year} {timestamp}", "%Y %b %d %H:%M:%S").replace(tzinfo=UTC)


def _dashed_instant(timestamp: str) -> datetime:
    return datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)


def _without_port(endpoint: str) -> str:
    """`a.b.c.d:port` loses the port; an IPv6 address, whose colons are its own, is kept whole."""
    address, separator, port = endpoint.rpartition(":")
    return address if separator and port.isdigit() and address.count(":") == 0 else endpoint


def _first_group(patterns: tuple[re.Pattern[str], ...], text: str, group: str) -> str:
    for pattern in patterns:
        found = pattern.search(text)
        if found:
            return found[group]
    return ""


_PARSERS: Final[Mapping[str, Callable[[str, int], _ParsedLine | None]]] = {
    "auth": _syslog_line,
    "syslog": _syslog_line,
    "dnsmasq": _dnsmasq_line,
    "apache_access": _web_access_line,
    "horde": _web_access_line,
    "apache_error": _apache_error_line,
    "audit": _audit_line,
    "openvpn": _openvpn_line,
    "exim": _exim_line,
    "suricata": _suricata_line,
}
