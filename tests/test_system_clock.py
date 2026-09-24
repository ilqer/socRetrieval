"""The production clock, which every latency and build time in a results table is read from."""

from __future__ import annotations

from bakeoff.adapters.system_clock import SystemClock


def test_the_clock_resolves_less_than_two_milliseconds() -> None:
    clock = SystemClock()
    started = clock.monotonic_seconds()
    while clock.monotonic_seconds() - started == 0.0:
        pass
    first_tick = clock.monotonic_seconds() - started

    assert 0.0 < first_tick < 0.002


def test_the_clock_never_runs_backwards() -> None:
    clock = SystemClock()
    readings = [clock.monotonic_seconds() for _ in range(1000)]

    assert readings == sorted(readings)
