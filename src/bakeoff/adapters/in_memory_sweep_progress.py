"""The test double: every measurement in the order it arrived, nothing on disk."""

from __future__ import annotations

from bakeoff.domain.sweep_plan import MeasuredConfiguration


class InMemorySweepProgress:
    def __init__(self) -> None:
        self.measured: list[MeasuredConfiguration] = []

    def record_measured(self, measurement: MeasuredConfiguration) -> None:
        self.measured.append(measurement)
