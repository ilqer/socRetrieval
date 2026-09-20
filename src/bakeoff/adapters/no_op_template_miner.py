from __future__ import annotations

import hashlib
from typing import Final

from bakeoff.domain.events import TemplateAssignment

NO_TEMPLATE_ID: Final = "none"


class NoOpTemplateMiner:
    """The 'without' half of the Drain3 ablation: every message is its own template, unchanged."""

    @property
    def configuration_hash(self) -> str:
        return hashlib.sha256(b"no_op_template_miner").hexdigest()[:16]

    def mine(self, message: str) -> TemplateAssignment:
        return TemplateAssignment(template_id=NO_TEMPLATE_ID, template=message, parameters=())
