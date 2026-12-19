"""Run facts of an entry called again and again from each start state: of every call by the
planned pipeline (docs/planned.md), or of a count of calls played (docs/facts.md)."""

import dataclasses

from tqdm import tqdm

from awhbitahl import components as C
from awhbitahl import facts as F
from awhbitahl import observe
from awhbitahl.facts import LIMIT

__all__ = [
    "ASSUMED",
    "Unproven",
    "certify",
]

#: What a certified fact rests on, beside the check itself.
ASSUMED = (
    "the native 6502 core is the machine and its flow tables name every input of each output",
    "an entry but init has no input: it loads no volatile address, and no excluded location "
    "carries state",
    "the host calls each entry but init with A = 0 only",
    "each start state is the one init leaves on the machine for its A",
)


#: A run fact asked for that no check proves: one class under both modules' names.
Unproven = F.Unproven


def _exclude(volatile):
    """The ranges a certificate takes to carry no state: the stack page and ``volatile``."""
    return (C.STACK, *(range(lo, min(hi, 0x10000)) for lo, hi in volatile))


def certify(states, pc, volatile, limit=LIMIT, *, calls=None):
    """The :class:`~awhbitahl.facts.Facts` of entry ``pc`` called with ``A = 0`` from each of
    ``states`` (images of the whole address space): of every call (docs/planned.md), or with
    ``calls``, one count or one per state (None: every call), of that many (:func:`played`)."""
    if calls is not None:
        return played(states, pc, volatile, calls, limit)
    # pylint: disable-next=import-outside-toplevel,cyclic-import
    from awhbitahl import planned

    return planned.certify(states, pc, volatile, limit)


def played(states, pc, volatile, calls, limit=LIMIT):
    """The :class:`~awhbitahl.facts.Facts` of ``calls`` calls of ``pc`` from each of
    ``states``, one count or one per state, what those calls do (docs/facts.md#length-mode);
    a state whose count is None certified for every call, and all of them joined."""
    states = [bytes(s) for s in states]
    counts = [calls] * len(states) if isinstance(calls, int) else list(calls)
    if len(counts) != len(states):
        raise ValueError(f"{len(counts)} call counts for {len(states)} states")
    got = {}
    keys = sorted(set(zip(states, counts)), key=lambda k: (k[0], -1 if k[1] is None else k[1]))
    for state, n in tqdm(keys, desc="play", unit="state"):
        if n is None:
            part = certify([state], pc, volatile, limit)
            got[(state, n)] = (part, part.certificates[0]["own"]["live"])
        else:
            got[(state, n)] = observe.played(state, pc, volatile, n)
    keys = list(zip(states, counts))
    facts = F.joined([got[k][0] for k in keys], states)
    joined = {"cells": facts.cells, "fetches": facts.fetches}
    certs = []
    for key in keys:
        part, live = got[key]
        given = {k: _given(getattr(part, k), key[0], j) for k, j in joined.items()}
        own = {
            "edges": sorted([int(a), int(b)] for a, b in part.edges),
            **{k: {int(a): sorted(map(int, v)) for a, v in g.items()} for k, g in given.items()},
            "dead": sorted(map(int, part.scratch)),
            "live": sorted(map(int, live)),
        }
        rec = part.certificates[0]
        certs.append({**rec, "own": {**rec.get("own", {}), **own}})
    return dataclasses.replace(
        facts,
        certificates=tuple(certs),
        proven={pc: "certificate"},
        assumed=ASSUMED,
    )


def _given(bound, state, joined):
    """``{addr: values}`` a start state gives the joined ``{addr: values}``: those it
    binds (``bound``), and of a byte it does not, the value it holds there."""
    return {a: tuple(bound.get(a, (state[a],))) for a in joined}


def _own(edges, values, given):
    """What a state's record keeps of the facts the join over the states takes from it: its
    ``edges`` ``[[pc, next], ...]``; ``cells`` and ``fetches`` ``{addr: [values]}`` it gives
    the joined ones (:func:`_given`), and those it leaves open; ``dead`` and ``live``
    (:class:`Valued`); each ascending."""
    return {
        "edges": sorted([int(a), int(b)] for a, b in edges),
        **{k: {int(a): sorted(map(int, v)) for a, v in got.items()} for k, got in given.items()},
        "cells_open": sorted(map(int, values.cells_open)),
        "fetches_open": sorted(map(int, values.fetches_open)),
        "dead": sorted(map(int, values.dead)),
        "live": sorted(map(int, values.live)),
    }


class Valued:
    """What the certified calls of one state give beside their accesses and edges.

    Attributes:
        slots, pairs: ``{(pc, store, i): frozenset}`` of addresses and of ``(base, index)``,
            as a lifter's run facts hold them (``slots``, ``bases``).
        open: the instructions whose accesses no fixed count places.
        cells, fetches: ``{addr: tuple of values}`` of the bound data cells and code cells.
        cells_open, fetches_open: the cells of each kind the calls do not bound, a data cell
            that may hold every value among them.
        dead, live: the bytes no call loads before storing it, and those some call does.
    """

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(self, placed, cells, fetches, dead, live, every=True):
        self.slots, self.pairs, self.open = placed
        every = {a for a, v in cells[0].items() if len(v) == 0x100} if every else set()
        self.cells = {a: v for a, v in cells[0].items() if a not in every}
        self.cells_open = set(cells[1]) | every
        self.fetches, self.fetches_open = fetches
        self.dead, self.live = frozenset(dead), frozenset(live)

    def record(self):
        """The JSON-ready counts of a certificate's record."""
        return {
            "slots": len(self.slots),
            "slots_open": [f"{q:04x}" for q in sorted(self.open)],
            "cells": len(self.cells),
            "cells_open": len(self.cells_open),
            "fetches": len(self.fetches),
            "fetches_open": [f"{a:04x}" for a in sorted(self.fetches_open)],
            "scratch": len(self.dead - self.live),
        }


def _seen(noted):
    """``({addr: values}, {addr: kind})`` of the fetches a native ``noted`` holds."""
    addrs, raw = noted["fetched"]
    return dict(zip(addrs, observe._bits(raw, len(addrs)))), dict(zip(addrs, noted["kind"]))


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
