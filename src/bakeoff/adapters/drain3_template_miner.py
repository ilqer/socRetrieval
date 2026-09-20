"""Drain3 behind the template-miner port, with the protocol's masks applied first."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass

from drain3 import TemplateMiner as DrainEngine
from drain3.template_miner_config import TemplateMinerConfig

from bakeoff.domain.events import TemplateAssignment
from bakeoff.domain.protocol import ProtocolConstants, TemplateMask
from bakeoff.domain.template_masking import mask_message

TEMPLATE_ID_LENGTH = 12


@dataclass(frozen=True, slots=True)
class Drain3Options:
    similarity_threshold: float
    tree_depth: int
    max_children: int

    @classmethod
    def from_protocol(cls, protocol: ProtocolConstants) -> Drain3Options:
        return cls(
            similarity_threshold=protocol.require_decimal("template_mining.similarity_threshold"),
            tree_depth=protocol.require_integer("template_mining.tree_depth"),
            max_children=protocol.require_integer("template_mining.max_children"),
        )


class Drain3TemplateMiner:
    """Learns templates online, so a line's template can generalise after it was first seen.

    A caller that needs final templates feeds the whole corpus through `mine` once, then reads the
    assignments in a second pass; see `annotate_with_templates`.
    """

    def __init__(self, options: Drain3Options, masks: Sequence[TemplateMask]) -> None:
        self._options = options
        self._masks = tuple(masks)
        self._engine = DrainEngine(config=_engine_configuration(options))

    @property
    def configuration_hash(self) -> str:
        payload = json.dumps(
            {
                "similarity_threshold": self._options.similarity_threshold,
                "tree_depth": self._options.tree_depth,
                "max_children": self._options.max_children,
                "masks": [[mask.name, mask.pattern, mask.placeholder] for mask in self._masks],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def mine(self, message: str) -> TemplateAssignment:
        masked = mask_message(message, self._masks)
        template = str(self._engine.add_log_message(masked)["template_mined"])
        # Identifier is the template text, not Drain's arrival-ordered cluster number, so it does
        # not change when the same corpus is streamed in a different order or a different rung.
        template_id = hashlib.sha256(template.encode("utf-8")).hexdigest()[:TEMPLATE_ID_LENGTH]
        parameters = tuple(self._engine.get_parameter_list(template, masked))
        return TemplateAssignment(template_id=template_id, template=template, parameters=parameters)


def _engine_configuration(options: Drain3Options) -> TemplateMinerConfig:
    configuration = TemplateMinerConfig()
    configuration.drain_sim_th = options.similarity_threshold
    configuration.drain_depth = options.tree_depth
    configuration.drain_max_children = options.max_children
    configuration.profiling_enabled = False
    # The digit heuristic is the default this project exists to avoid: it splits hashes and
    # composite identifiers into fragments. Masks run first, so no token needs guessing (P5(b)).
    configuration.parametrize_numeric_tokens = False
    return configuration
