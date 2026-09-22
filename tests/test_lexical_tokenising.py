"""The lexical tokeniser, which decides what a term is before BM25 ever sees one.

This is the whole point of `lexical.token_preserved_characters`: an analyst searches for an
address, a hash or an account, and if the tokeniser has cut `10.0.0.1` into four numbers then no
amount of BM25 tuning can find it again. Every expectation here is read off the protocol's own
statement of why those characters are preserved.
"""

from __future__ import annotations

import pytest

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.lexical_tokenising import TokenisingOptions, tokenise
from bakeoff.domain.protocol import ProtocolConstants


def options(protocol: ProtocolConstants, *, emits_subtokens: bool = False) -> TokenisingOptions:
    return TokenisingOptions.from_protocol(protocol, emits_subtokens=emits_subtokens)


def test_an_address_survives_as_one_token(protocol: ProtocolConstants) -> None:
    assert tokenise("connection from 10.0.0.1 refused", options(protocol)) == (
        "connection",
        "from",
        "10.0.0.1",
        "refused",
    )


def test_a_path_and_an_account_stay_whole(protocol: ProtocolConstants) -> None:
    assert tokenise("/usr/bin/sudo by alice@corp.example", options(protocol)) == (
        "/usr/bin/sudo",
        "by",
        "alice@corp.example",
    )


def test_the_split_characters_end_a_token(protocol: ProtocolConstants) -> None:
    assert tokenise('user="alice", host=(web01)', options(protocol)) == (
        "user",
        "alice",
        "host",
        "web01",
    )


def test_a_windows_path_keeps_its_backslashes_and_splits_at_the_drive_colon(
    protocol: ProtocolConstants,
) -> None:
    # `:` is a split character and `\` is preserved, so the drive letter separates and the rest of
    # the path stays one term.
    assert tokenise(r"C:\Windows\System32", options(protocol)) == ("c", r"\windows\system32")


def test_text_is_lowercased_and_nothing_is_stemmed(protocol: ProtocolConstants) -> None:
    assert tokenise("Running PROCESSES", options(protocol)) == ("running", "processes")


def test_a_stopword_is_kept_because_the_analyzer_removes_none(protocol: ProtocolConstants) -> None:
    assert tokenise("the and of", options(protocol)) == ("the", "and", "of")


def test_sub_tokens_are_emitted_only_when_the_sweep_asks_for_them(
    protocol: ProtocolConstants,
) -> None:
    # The whole term first, then its parts, so the address is still findable as itself.
    assert tokenise("from 10.0.0.1", options(protocol, emits_subtokens=True)) == (
        "from",
        "10.0.0.1",
        "10",
        "0",
        "0",
        "1",
    )


def test_a_term_with_nothing_to_split_on_is_not_emitted_twice(
    protocol: ProtocolConstants,
) -> None:
    # Emitting every ordinary word again would double its term frequency and quietly reweight
    # every document in the index.
    assert tokenise("alice logged in", options(protocol, emits_subtokens=True)) == (
        "alice",
        "logged",
        "in",
    )


def test_nothing_at_all_tokenises_to_nothing(protocol: ProtocolConstants) -> None:
    assert tokenise("   \t\n ", options(protocol)) == ()


def test_an_analyzer_this_module_does_not_implement_is_refused(
    protocol: ProtocolConstants,
) -> None:
    from dataclasses import replace

    stemming = replace(
        protocol,
        entries=dict(protocol.entries)
        | {
            "lexical.analyzer": replace(
                protocol.require_entry("lexical.analyzer"), value="porter_stemmer"
            )
        },
    )

    with pytest.raises(InvalidConfigurationError, match="porter_stemmer"):
        TokenisingOptions.from_protocol(stemming)
