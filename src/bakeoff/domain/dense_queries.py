"""What a dense leg sends with a query, shared by every arm that has one (protocol §3 r10).

A2, A3 and A4 all embed the query the same way, and the instruction is part of what is being
measured: an arm that phrased it differently would be a different configuration wearing the same
name. One definition, so the three cannot drift.
"""

from __future__ import annotations

from collections.abc import Mapping

from bakeoff.domain.protocol import ProtocolConstants, ProtocolValue
from bakeoff.domain.queries import QueryClass

QUERY_INSTRUCTION_PREFIX = "Instruct: Retrieve log events that answer the query\nQuery: "
"""`dense.query_instruction_prefix` freezes *whether* a class gets an instruction, per class, and
no source gives the wording. The wording belongs to the model family rather than to the protocol,
so it lives beside the arms that send it and moves when the model does."""

OPTION_NAME = "query_instruction_prefix"


def instructed_classes(
    protocol: ProtocolConstants, options: Mapping[str, ProtocolValue]
) -> frozenset[QueryClass]:
    """Which classes send an instruction with the query.

    The sources conflict on whether an instruction helps — it cost 12.30% on technical prose and
    gained 14.72% on code — so the protocol sweeps it and names a value per class. A sweep sets
    one boolean for every class at once; the protocol's own value names them one by one.
    """
    swept = options.get(OPTION_NAME)
    if swept is not None:
        return frozenset(QueryClass) if bool(swept) else frozenset()
    per_class = protocol.require_mapping("dense.query_instruction_prefix")
    return frozenset(
        query_class for query_class in QueryClass if bool(per_class.get(query_class.value))
    )


def prefix_for(query_class: QueryClass, instructed: frozenset[QueryClass]) -> str | None:
    return QUERY_INSTRUCTION_PREFIX if query_class in instructed else None
