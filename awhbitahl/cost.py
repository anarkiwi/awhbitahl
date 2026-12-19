"""Deterministic counts of the work a certification does: the routes tried, the passes over
the calls from the start state and the compositions run (docs/cost.md).

Counts are taken only inside :func:`recording`; elsewhere every hook is a no-op.
"""

from __future__ import annotations

import contextlib
import contextvars

_NOW = contextvars.ContextVar("cost", default=None)


class Cost:
    """The counts of one :func:`recording`.

    Attributes:
        attempts: per route tried, in order, ``{"route", "order", "outcome", "used",
            "calls", "situations"}``.
        passes: per machine run from its start state, ``{"by", "calls"}``: the method that
            first ran it and the calls it ran in all.
        compositions: per native composition, ``{"situations", "kept"}``: the situations
            every closure tried ran, and those of the closures kept.
        restored: calls run from a call class's first call rather than from the start state.
        stages: ``{name: {"calls", "situations"}}`` of each :func:`stage`.
    """

    def __init__(self):
        self.attempts, self.passes, self.compositions = [], [], []
        self.stages = {}
        self.restored = 0
        self._open = []
        self._used = {}

    def _note(self, calls=0, situations=0):
        for a in self._open:
            a["calls"] += calls
            a["situations"] += situations

    def record(self):
        """The JSON-ready cost record (docs/cost.md)."""
        calls = [p["calls"] for p in self.passes]
        situations = [c["situations"] for c in self.compositions]
        kept = [c["kept"] for c in self.compositions]
        return {
            "attempts": [dict(a) for a in self.attempts],
            "passes": [dict(p) for p in self.passes],
            "compositions": len(self.compositions),
            "calls": sum(calls),
            "situations": sum(situations),
            "repeated": {
                "calls": sum(calls) - max(calls, default=0),
                "situations": sum(situations) - max(situations, default=0),
            },
            "discarded": {
                "attempts": sum(a["outcome"] == "proved" and not a["used"] for a in self.attempts),
                "situations": sum(situations) - sum(kept),
            },
            "restored": self.restored,
            "stages": {k: dict(v) for k, v in self.stages.items()},
        }


@contextlib.contextmanager
def recording(into=None):
    """A :class:`Cost` (``into`` where given, counting on) counting what runs inside the
    block."""
    got = Cost() if into is None else into
    token = _NOW.set(got)
    try:
        yield got
    finally:
        _NOW.reset(token)


@contextlib.contextmanager
def attempt(route):
    """Count what runs inside the block against route ``route``: the block sets the yielded
    dict's ``outcome`` (``"proved"`` or ``"refused: <why>"``; ``"abandoned"`` where it does
    not, or raises), and :func:`used` marks the certificate it gave."""
    now = _NOW.get()
    mine = {
        "route": route,
        "order": 0,
        "outcome": "abandoned",
        "used": False,
        "calls": 0,
        "situations": 0,
    }
    if now is None:
        yield mine
        return
    mine["order"] = len(now.attempts) + 1
    now.attempts.append(mine)
    now._open.append(mine)  # pylint: disable=protected-access
    try:
        yield mine
    finally:
        now._open.remove(mine)  # pylint: disable=protected-access


@contextlib.contextmanager
def stage(name):
    """Count what runs inside the block under stage ``name`` too."""
    now = _NOW.get()
    if now is None:
        yield
        return
    mine = now.stages.setdefault(name, {"calls": 0, "situations": 0})
    now._open.append(mine)  # pylint: disable=protected-access
    try:
        yield
    finally:
        now._open.remove(mine)  # pylint: disable=protected-access


def gave(mine, got):
    """Note that attempt ``mine`` gave ``got``, proved; ``got`` returned."""
    now = _NOW.get()
    mine["outcome"] = "proved"
    if now is not None:
        now._used[id(got)] = (mine, got)  # pylint: disable=protected-access
    return got


def used(got):
    """Mark the attempt that gave ``got`` used; ``got`` returned."""
    now = _NOW.get()
    if now is not None:
        mine = now._used.get(id(got))  # pylint: disable=protected-access
        if mine is not None and mine[1] is got:
            mine[0]["used"] = True
    return got


def ran(machine, by, calls):
    """Count ``calls`` calls ``machine`` ran by method ``by``: a new pass where it has not
    run before, else more of its pass; a pass run on by more than one method holds ``parts``,
    ``[by, calls]`` of each in turn, over consecutive calls."""
    now = _NOW.get()
    if now is None or calls <= 0:
        return
    mine = machine.__dict__.get("_cost")
    if mine is None or mine[0] is not now:
        mine = (now, {"by": by, "calls": 0})
        machine.__dict__["_cost"] = mine
        now.passes.append(mine[1])
    if mine[1] is None:
        now.restored += calls
    else:
        parts = mine[1].setdefault("parts", [[mine[1]["by"], mine[1]["calls"]]])
        mine[1]["calls"] += calls
        if parts[-1][0] == by:
            parts[-1][1] += calls
        else:
            parts.append([by, calls])
        if len(parts) == 1:
            del mine[1]["parts"]
    now._note(calls=calls)  # pylint: disable=protected-access


def restored(machine):
    """Note that ``machine`` now stands at a call class's first call, not in a pass."""
    now = _NOW.get()
    if now is not None:
        machine.__dict__["_cost"] = (now, None)


def composed(situations, kept):
    """Count a native composition: ``situations`` run by every closure tried, ``kept`` by
    those kept."""
    now = _NOW.get()
    if now is None:
        return
    now.compositions.append({"situations": int(situations), "kept": int(kept)})
    now._note(situations=situations)  # pylint: disable=protected-access
