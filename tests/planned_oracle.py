"""A reference for awhbitahl.planned that only plays calls: what ``calls`` calls from an image
access, run, store and fetch, with nothing inferred."""

import facts_reference as FR
import numpy as np

from awhbitahl import components as C
from awhbitahl.facts import MAX_CYCLES


def played(image, pc, calls):
    """``(accesses, edges, stored, fetched)`` of ``calls`` calls of ``pc`` from ``image``:
    ``{(pc, store): addresses}``, ``{(pc, next)}``, and per address the values stores left
    there and those it held when fetched, the image's among both."""
    image = bytes(image)
    _end, _states, keys, edges = C.machine(image).orbit(pc, 0, MAX_CYCLES, calls)
    acc = {}
    for key in keys.tolist():
        acc.setdefault((key >> 17, bool(key >> 16 & 1)), set()).add(key & 0xFFFF)
    acc = {k: frozenset(v) for k, v in acc.items()}
    edges = {(e >> 16, e & 0xFFFF) for e in edges.tolist()}
    m, writes = C.machine(image), []
    wrote = sorted({a for (_, store), at in acc.items() if store for a in at})
    m.memory.subscribe_to_write(wrote, FR.logger(m, writes))
    for _ in range(calls):
        m.run_to_rts(pc, 0, MAX_CYCLES)
    start = np.frombuffer(image, np.uint8)
    stored = {a: {int(start[a])} for a in wrote}
    for _, a, v in writes:
        stored[a].add(v)
    mask = np.zeros(0x10000, bool)
    mask[wrote] = True
    at, value, _ = FR.fetches(image, pc, calls, mask)
    fetched = {}
    for a, v in zip(at.tolist(), value.tolist()):
        fetched.setdefault(a, {int(start[a])}).add(v)
    return acc, edges, stored, fetched
