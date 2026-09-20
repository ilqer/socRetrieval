"""Masking runs before template mining, and its order is a contract: see protocol.toml."""

from __future__ import annotations

import pytest

from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.template_masking import mask_message


def test_a_login_line_keeps_its_words_and_loses_its_address_and_port(
    protocol: ProtocolConstants,
) -> None:
    masked = mask_message(
        "Failed password for invalid user admin from 203.0.113.44 port 40122 ssh2",
        protocol.template_masks,
    )

    assert masked == "Failed password for invalid user admin from <IP> port <NUM> ssh2"


def test_an_address_is_masked_whole_rather_than_as_four_numbers(
    protocol: ProtocolConstants,
) -> None:
    assert mask_message("peer 10.1.0.9 closed", protocol.template_masks) == "peer <IP> closed"


def test_reversing_the_mask_order_fragments_the_address(protocol: ProtocolConstants) -> None:
    """Why the order is a contract: the generic number mask must never see an address first."""
    reordered = tuple(reversed(protocol.template_masks))

    assert mask_message("peer 10.1.0.9 closed", reordered) != "peer <IP> closed"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("md5 d41d8cd98f00b204e9800998ecf8427e seen", "md5 <HASH> seen"),
        ("session sess_4821 opened", "session <ID> opened"),
        ("fetched https://example.org/a/b?x=1 ok", "fetched <URL> ok"),
        ("mail root@example.org bounced", "mail <EMAIL> bounced"),
        ("PWD=/home/alice ; USER=root", "PWD=<PATH> ; USER=root"),
    ],
)
def test_typed_identifiers_get_their_own_placeholder(
    protocol: ProtocolConstants, message: str, expected: str
) -> None:
    assert mask_message(message, protocol.template_masks) == expected


def test_a_message_with_nothing_to_mask_is_returned_unchanged(protocol: ProtocolConstants) -> None:
    assert mask_message("Removed session of user", protocol.template_masks) == (
        "Removed session of user"
    )
