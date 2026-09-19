"""Parses config/protocol.toml into typed entries at the edge.

The domain never sees a parsed TOML mapping: an untyped map crossing a boundary is an undocumented
data contract, so it is turned into ProtocolEntry objects here and nowhere else.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import (
    ParameterStatus,
    ProtocolConstants,
    ProtocolEntry,
    ProtocolValue,
    TemplateMask,
)

PROTOCOL_FILE_NAME = "protocol.toml"


def load_protocol_constants(config_directory: Path) -> ProtocolConstants:
    document = _read_document(config_directory / PROTOCOL_FILE_NAME)
    header = document.get("protocol", {})
    if not isinstance(header, dict):
        raise InvalidConfigurationError("the [protocol] header is malformed")
    return ProtocolConstants(
        version=str(header.get("version", "")),
        frozen_on=str(header.get("frozen_on", "")),
        entries=MappingProxyType(_collect_entries(document)),
        template_masks=_collect_masks(document),
    )


def _read_document(path: Path) -> Mapping[str, object]:
    if not path.is_file():
        raise InvalidConfigurationError(f"{path} does not exist")
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _collect_entries(document: Mapping[str, object]) -> dict[str, ProtocolEntry]:
    found: dict[str, ProtocolEntry] = {}

    def walk(node: Mapping[str, object], prefix: str) -> None:
        if _describes_an_entry(node):
            found[prefix] = _to_entry(prefix, node)
            return
        for key, child in node.items():
            if isinstance(child, dict):
                walk(child, f"{prefix}.{key}" if prefix else key)

    walk(document, "")
    if not found:
        raise InvalidConfigurationError("protocol.toml defines no entries")
    return found


def _describes_an_entry(node: Mapping[str, object]) -> bool:
    return "value" in node and "status" in node


def _to_entry(path: str, node: Mapping[str, object]) -> ProtocolEntry:
    raw_status = node["status"]
    try:
        status = ParameterStatus(raw_status)
    except ValueError as unknown:
        raise InvalidConfigurationError(f"{path} has unknown status {raw_status!r}") from unknown
    return ProtocolEntry(
        path=path,
        value=_freeze(node["value"]),
        status=status,
        source=str(node.get("source", "")),
        sweep=_freeze_sequence(node.get("sweep")),
    )


def _freeze_sequence(declared: object) -> tuple[ProtocolValue, ...] | None:
    if declared is None:
        return None
    if not isinstance(declared, list):
        raise InvalidConfigurationError(f"a sweep set must be a list, got {declared!r}")
    return tuple(_freeze(item) for item in declared)


def _freeze(value: object) -> ProtocolValue:
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, str | bool | int | float):
        return value
    raise InvalidConfigurationError(f"{type(value).__name__} is not a protocol value")


def _collect_masks(document: Mapping[str, object]) -> tuple[TemplateMask, ...]:
    section = document.get("template_mining")
    if not isinstance(section, dict):
        raise InvalidConfigurationError("protocol.toml defines no [template_mining] section")
    masks = section.get("masks")
    if not isinstance(masks, list):
        raise InvalidConfigurationError("protocol.toml defines no template masks")
    return tuple(
        TemplateMask(
            name=str(mask["name"]),
            pattern=str(mask["pattern"]),
            placeholder=str(mask["placeholder"]),
        )
        for mask in masks
        if isinstance(mask, dict)
    )
