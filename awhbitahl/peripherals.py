"""What a free run's machine holds from its start (docs/trace.md, *Free-running*): the input
events scheduled for it and the disk drives on its serial bus, which every clone keeps."""

from __future__ import annotations

__all__ = ["MODELS", "attach", "prepare", "schedule"]

#: The drive models vagrant-moses runs on the serial bus.
MODELS = ("1541", "1571", "1581")


def schedule(m, inputs):
    """``m`` with the input events ``inputs`` scheduled, their cycles counted from its cycle now
    (``ValueError``: an event before it, or one vagrant-moses does not take)."""
    events = [tuple(e) for e in inputs]
    if any(e[0] < 0 for e in events):
        raise ValueError("an input's cycle counts from the run's start: it cannot be negative")
    m.schedule_inputs([(m.cycle + int(e[0]),) + e[1:] for e in events])
    return m


def attach(m, drives):
    """``m`` with each of ``drives``, ``(unit, model, disk)``, on its serial bus: ``model`` one
    of :data:`MODELS`, ``disk`` a ``vagrant_moses.drive.Disk`` (an ``MfmDisk`` for a 1581) or
    None (``ValueError``: not such an entry, or one vagrant-moses refuses)."""
    for d in drives:
        d = tuple(d)
        if len(d) != 3 or str(d[1]) not in MODELS:
            raise ValueError(f"a drive is (unit, model in {MODELS}, disk or None), not {d!r}")
        m.attach_drive(int(d[0]), str(d[1]), d[2])
    return m


def prepare(m, inputs=(), drives=()):
    """``m`` with ``drives`` attached (:func:`attach`) and ``inputs`` scheduled
    (:func:`schedule`)."""
    return schedule(attach(m, drives), inputs)
