"""A reference for certification that only plays calls: what ``calls`` calls from an image
run, access, store and fetch, with nothing inferred. It cannot stand for more calls than it
plays: a routine whose facts keep growing past them is beyond it."""

from dataclasses import dataclass

import facts_reference as FR
import numpy as np
from cloudchaymber.flow.graph import instruction_bytes
from cloudchaymber.isa import length

from awhbitahl import components as C
from awhbitahl.facts import MAX_CYCLES


@dataclass
class Played:
    """The facts of the calls played, in the fields and shapes of
    :class:`~awhbitahl.facts.Facts`; ``stored`` and ``fetched`` per address every value a store
    left or a fetch met, the image's among both."""

    executed: frozenset
    edges: frozenset
    accesses: dict
    slots: dict
    bases: dict
    stored: dict
    fetched: dict
    scratch: frozenset
    image: bytes


def played(image, pc, calls, volatile=()):
    """The :class:`Played` of ``calls`` calls of ``pc`` from ``image``, the ``(lo, hi)`` spans
    ``volatile`` outside its scratch."""
    image = bytes(image)[:0x10000]
    _end, _states, keys, edges = C.machine(image).orbit(pc, 0, MAX_CYCLES, calls)
    acc = {}
    for key in keys.tolist():
        acc.setdefault((key >> 17, bool(key >> 16 & 1)), set()).add(key & 0xFFFF)
    acc = {k: frozenset(v) for k, v in acc.items()}
    edges = frozenset((e >> 16, e & 0xFFFF) for e in edges.tolist())
    executed = frozenset({pc} | {a for a, _ in edges} | {b for _, b in edges})
    m = C.machine(image)
    wrote = sorted({a for (_, store), at in acc.items() if store for a in at})
    stored = {a: {image[a]} for a in wrote}
    m.memory.subscribe_to_write(wrote, lambda a, v: stored[a].add(v))
    for _ in range(calls):
        m.run_to_rts(pc, 0, MAX_CYCLES)
    start = np.frombuffer(image, np.uint8)
    written = np.zeros(0x10000, bool)
    written[wrote] = True
    possible = np.zeros_like(written)
    possible[list(executed)] = True
    mask = written & (possible | np.roll(possible, 1) | np.roll(possible, 2))
    fetched = {}
    if mask.any():
        at, value, _ = FR.fetches(image, pc, calls, mask)
        for a, v in zip(at.tolist(), value.tolist()):
            fetched.setdefault(a, {int(start[a])}).add(v)
    slots, bases, early = FR.slots(image, pc, calls, written)
    return Played(
        executed,
        edges,
        acc,
        slots,
        bases,
        stored,
        fetched,
        _scratch(image, early, acc, (executed, fetched), volatile),
        image,
    )


def _scratch(image, early, acc, ran, volatile):
    """The bytes loaded and stored, outside code and ``volatile``, that no call loads before
    storing."""
    loaded, stored, code = (np.zeros(0x10000, bool) for _ in range(3))
    for (_, store), at in acc.items():
        (stored if store else loaded)[list(at)] = True
    executed, fetched = ran
    code[list(executed)] = True
    code = instruction_bytes(np.frombuffer(image, np.uint8), code)
    for q in executed & fetched.keys():
        for op in fetched[q]:
            code[[(q + i) & 0xFFFF for i in range(length(op))]] = True
    cand = loaded & stored & ~code
    for lo, hi in volatile:
        cand[lo:hi] = False
    return frozenset(np.flatnonzero(cand & ~early).tolist())
