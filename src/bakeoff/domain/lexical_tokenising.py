"""What counts as a term, decided before BM25 sees a document (protocol `lexical.*`).

An analyst looks for an address, a hash, a path or an account. If the tokeniser has already cut
`10.0.0.1` into four numbers, no amount of BM25 tuning finds it again, and the arm is measuring
the tokeniser rather than the retrieval method. Hence one list of characters that end a term and
one list that are kept inside it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.protocol import ProtocolConstants

ANALYZER_THIS_MODULE_IMPLEMENTS = "lowercase_no_stemming_no_stopwords"
"""Not a second declaration of `lexical.analyzer`: a statement of what the code below does. Case
folding and nothing else, because stemming and a stopword list both destroy identifiers."""


@dataclass(frozen=True, slots=True)
class TokenisingOptions:
    split_characters: frozenset[str]
    preserved_characters: frozenset[str]
    emits_subtokens: bool

    def __post_init__(self) -> None:
        overlapping = sorted(self.split_characters & self.preserved_characters)
        if overlapping:
            raise InvalidConfigurationError(
                f"{overlapping} are listed as both splitting and preserved, so a term boundary "
                "depends on which list is read first"
            )

    @classmethod
    def from_protocol(
        cls, protocol: ProtocolConstants, emits_subtokens: bool | None = None
    ) -> TokenisingOptions:
        analyzer = protocol.require_text("lexical.analyzer")
        if analyzer != ANALYZER_THIS_MODULE_IMPLEMENTS:
            raise InvalidConfigurationError(
                f"lexical.analyzer is frozen at {analyzer}; this module implements "
                f"{ANALYZER_THIS_MODULE_IMPLEMENTS}"
            )
        return cls(
            split_characters=frozenset(protocol.require_texts("lexical.token_split_characters")),
            preserved_characters=frozenset(
                protocol.require_texts("lexical.token_preserved_characters")
            ),
            emits_subtokens=(
                protocol.require_flag("lexical.emit_subtokens")
                if emits_subtokens is None
                else emits_subtokens
            ),
        )


def tokenise(text: str, options: TokenisingOptions) -> tuple[str, ...]:
    """The terms of one document or query, in the order they appear.

    With `emit_subtokens` the whole term is emitted first and then its parts, so an address stays
    findable as itself. A term holding none of the preserved characters is emitted once: emitting
    every ordinary word twice would double its frequency and reweight every document in the index.
    """
    terms: list[str] = []
    for term in _terms_of(text.lower(), options.split_characters):
        terms.append(term)
        if options.emits_subtokens:
            terms.extend(_subtokens_of(term, options.preserved_characters))
    return tuple(terms)


def _terms_of(lowered: str, split_characters: frozenset[str]) -> Iterable[str]:
    """Splits on whitespace and on the characters that end a term; everything else is kept."""
    term = ""
    for character in lowered:
        if character.isspace() or character in split_characters:
            if term:
                yield term
            term = ""
            continue
        term += character
    if term:
        yield term


def _subtokens_of(term: str, preserved_characters: frozenset[str]) -> tuple[str, ...]:
    parts = tuple(part for part in _split_on(term, preserved_characters) if part)
    return parts if len(parts) > 1 else ()


def _split_on(term: str, characters: frozenset[str]) -> Iterable[str]:
    part = ""
    for character in term:
        if character in characters:
            yield part
            part = ""
            continue
        part += character
    yield part
