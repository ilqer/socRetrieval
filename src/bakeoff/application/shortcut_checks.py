"""`gold shortcuts`: S3 and S4 of control C3, taken once on the stored rungs (protocol 4.3).

Both are facts about the ground truth rather than results about retrieval, and each is a function
of one rung and the queries alone: no arm, no index and no split. So they are taken once per
corpus and handed to every report of its runs, which is also what lets them join runs measured
before they existed.
"""

from __future__ import annotations

from collections.abc import Sequence

from bakeoff.application.ports import EventStore
from bakeoff.domain.errors import InvalidConfigurationError
from bakeoff.domain.events import CorpusSlice
from bakeoff.domain.lexical_tokenising import TokenisingOptions
from bakeoff.domain.protocol import ProtocolConstants
from bakeoff.domain.queries import EvaluationQuery
from bakeoff.domain.rendering import RenderProfile
from bakeoff.domain.session_features import chronological_train_share
from bakeoff.domain.shortcut_check import (
    GroundTruthShortcutCheck,
    RungShortcutCheck,
    attack_only_terms,
    leaked_terms,
    probe_single_fields,
)


def check_ground_truth_shortcuts(
    event_store: EventStore,
    slices: Sequence[CorpusSlice],
    queries: Sequence[EvaluationQuery],
    protocol: ProtocolConstants,
) -> GroundTruthShortcutCheck:
    """S3 and S4 on every slice, smallest rung first, reading one rung at a time.

    S4 reads every query used at a rung, whichever side of the split it sits on: the check is the
    same fact for both, and the report picks out the reporting cases it scores.
    """
    if not slices:
        raise InvalidConfigurationError("a shortcut check needs at least one stored rung")
    profile = RenderProfile.from_protocol(protocol)
    tokenising = TokenisingOptions.from_protocol(protocol)
    train_share = chronological_train_share(protocol)

    def rung_check(corpus_slice: CorpusSlice) -> RungShortcutCheck:
        events = tuple(event_store.read(corpus_slice))
        attack_only = attack_only_terms(events, profile, tokenising)
        return RungShortcutCheck(
            corpus_slice=corpus_slice,
            single_field_probe=probe_single_fields(events, train_share),
            leaked_terms_by_query_id={
                query.query_id: leaked_terms(query.text, attack_only, tokenising)
                for query in queries
                if query.corpus_id == corpus_slice.corpus_id
                and query.minimum_rung <= corpus_slice.rung_size
            },
        )

    return GroundTruthShortcutCheck(
        corpus_id=slices[0].corpus_id,
        protocol_version=protocol.version,
        rungs=tuple(
            rung_check(corpus_slice)
            for corpus_slice in sorted(slices, key=lambda corpus_slice: corpus_slice.rung_size)
        ),
    )
