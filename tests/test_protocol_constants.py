from __future__ import annotations

from pathlib import Path

import pytest

from bakeoff.adapters.protocol_file import load_protocol_constants
from bakeoff.domain.errors import InvalidConfigurationError, UnknownProtocolParameterError
from bakeoff.domain.protocol import ParameterStatus, ProtocolConstants


def test_every_entry_carries_provenance(protocol: ProtocolConstants) -> None:
    without_a_source = [path for path, entry in protocol.entries.items() if not entry.source]
    assert without_a_source == []


def test_a_start_value_with_no_evidence_is_never_reportable(protocol: ProtocolConstants) -> None:
    for path in protocol.paths_with_status(ParameterStatus.NO_EVIDENCE):
        assert not protocol.require_entry(path).is_reportable_as_a_finding


def test_benchmark_variables_are_not_reportable_either(protocol: ProtocolConstants) -> None:
    for path in protocol.paths_with_status(ParameterStatus.BENCHMARK_VARIABLE):
        assert not protocol.require_entry(path).is_reportable_as_a_finding


def test_the_rungs_are_the_three_the_protocol_names(protocol: ProtocolConstants) -> None:
    assert protocol.require_integers("corpus.rung_sizes") == (1000, 10000, 100000)


def test_typed_access_rejects_the_wrong_shape(protocol: ProtocolConstants) -> None:
    with pytest.raises(InvalidConfigurationError):
        protocol.require_integer("corpus.rung_sizes")
    with pytest.raises(InvalidConfigurationError):
        protocol.require_text("corpus.rung_sizes")


def test_a_flag_is_not_read_as_an_integer(protocol: ProtocolConstants) -> None:
    """Booleans are integers in Python, and reading one as a count would pass silently."""
    with pytest.raises(InvalidConfigurationError):
        protocol.require_integer("corpus.rungs_are_nested")


def test_an_undefined_path_names_itself(protocol: ProtocolConstants) -> None:
    with pytest.raises(UnknownProtocolParameterError, match="lexical.k3"):
        protocol.require_value("lexical.k3")


def test_a_swept_knob_exposes_its_sweep_set(protocol: ProtocolConstants) -> None:
    assert protocol.require_sweep("fusion.rrf_k") == (10, 30, 60)


def test_a_frozen_knob_has_no_sweep_set(protocol: ProtocolConstants) -> None:
    with pytest.raises(InvalidConfigurationError):
        protocol.require_sweep("generator.temperature")


def test_the_fusion_grid_includes_both_pure_legs(protocol: ProtocolConstants) -> None:
    """Weight 0 and 1 are the lexical-only and dense-only comparators, not decoration."""
    weights = protocol.require_sweep("fusion.convex_dense_weight")
    assert 0.0 in weights
    assert 1.0 in weights


def test_typed_masks_run_before_the_generic_ones(protocol: ProtocolConstants) -> None:
    """Order is the contract: reordering changes every template id and every config hash."""
    order = [mask.name for mask in protocol.template_masks]
    generic = max(order.index("hex"), order.index("number"))
    for typed in ("ipv4", "ipv6", "mac", "uuid", "hash", "composite_id"):
        assert order.index(typed) < generic


def test_the_miner_fingerprint_is_stable(protocol: ProtocolConstants) -> None:
    assert protocol.template_miner_fingerprint() == protocol.template_miner_fingerprint()


def test_loading_a_directory_without_a_protocol_file_says_so(tmp_path: Path) -> None:
    with pytest.raises(InvalidConfigurationError, match="does not exist"):
        load_protocol_constants(tmp_path)
