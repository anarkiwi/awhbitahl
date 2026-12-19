"""What a free run's machine holds from its start (docs/trace.md, *Free-running*): the input
events scheduled for it and the disk drives on its serial bus, which every clone keeps, and the
trace of each drive's CPU."""

from __future__ import annotations

from vagrant_moses import smc

from .trace import Facts

__all__ = ["MODELS", "attach", "drive_facts", "lift", "prepare", "schedule", "trace_drives"]

#: The drive models vagrant-moses runs on the serial bus.
MODELS = ("1541", "1571", "1581")
_NMI = smc.SOURCES.index("nmi") if "nmi" in smc.SOURCES else 0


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


def _kind(kinds):
    """An entry's name from its ``smc.SOURCES`` kinds (4: BRK, through the IRQ vector)."""
    return "irq" if any(k != _NMI for k in kinds) else "nmi"


def lift(f, **more):
    """The :class:`~awhbitahl.trace.Facts` of the ``smc.Facts`` ``f``: its starts, edges,
    writes, page1, heights, banks, fetches, accesses and entries, with the fields ``more``."""
    return Facts(
        starts=list(f.starts),
        edges=[tuple(e) for e in f.edges],
        writes={a: list(v) for a, v in f.writes},
        page1={p: [lo, hi] for p, lo, hi in f.page1},
        heights={a: list(v) for a, v in f.heights},
        banks={a: list(v) for a, v in f.banks},
        fetches={s: sorted(v) for s, v in f.fetches},
        accesses={(p, bool(st)): sorted(v) for (p, st), v in sorted(f.accesses)},
        entries={pc: _kind(k) for pc, k in sorted(f.entries)},
        **more,
    )


def trace_drives(m):
    """``{unit: smc.DriveTracer}``, one armed on each drive attached to ``m`` (the machine that
    runs: a clone's drives start untraced)."""
    return {u: smc.DriveTracer(m, u) for u in m.drives}


def drive_facts(tracers):
    """``{unit: Facts}`` of the :func:`trace_drives` ``tracers``, in each drive's own address
    space, without heights or banks (a drive has no call to measure from and no banks); each
    tracer is disarmed."""
    out = {}
    for unit, tr in sorted(tracers.items()):
        out[unit] = lift(tr.facts())
        out[unit].heights, out[unit].banks = {}, {}
        tr.disarm()
    return out
