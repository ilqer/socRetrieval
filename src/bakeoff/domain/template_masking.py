from __future__ import annotations

import re
from collections.abc import Sequence

from bakeoff.domain.protocol import TemplateMask


def mask_message(message: str, masks: Sequence[TemplateMask]) -> str:
    """Replaces each masked span with its placeholder, applying masks strictly in the order given.

    Order is the caller's contract, not this function's choice: the protocol lists typed masks
    ahead of the generic hex and number ones.
    """
    for mask in masks:
        message = re.sub(mask.pattern, mask.placeholder, message)
    return message
