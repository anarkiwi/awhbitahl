"""Facts of a number of calls of an entry, as one observation of them plays them
(docs/facts.md#length-mode): what those calls run, access, store and fetch, nothing more."""

import time

import numpy as np
from cloudchaymber import masks as M
from tqdm import tqdm

from awhbitahl import components as C
from awhbitahl import compose as K
from awhbitahl import facts as F
from awhbitahl import trace
from awhbitahl._native import Observation, decided  # pylint: disable=no-name-in-module
from awhbitahl.facts import Unproven
from awhbitahl.layout import accesses_of, edges_of, flat
from awhbitahl.native import REG

#: The calls run whole before the cut is chosen.
LOOK = 64
#: The calls the observation runs before its first model.
FIRST = 1 << 12
#: The values of a byte an input reaches.
EVERY = tuple(range(0x100))


class _Bar(tqdm):
    """A progress bar with no monitor thread."""

    monitor_interval = 0


class Watched:
    """One run of the calls of ``pc`` from ``state``, run on as more is asked of it."""

    def __init__(self, state, pc, volatile=()):
        self.state, self.pc = flat(state), pc
        self.volatile = tuple(volatile)
        m = C.machine(self.state)
        regs = (m.a, m.x, m.y, m.sp, m.p)
        self.obs = Observation(self.state, regs, pc, 0, F.MAX_CYCLES, list(K.tables()), LOOK)
        self.obs.skip([a for a in range(0x10000) if self.excluded(a)])
        self.obs.hint_from(0)
        self.seconds = 0.0
        self.hints = 0

    @property
    def calls(self):
        """The calls run."""
        return self.obs.calls

    def run(self, calls, hint=False):
        """Run on to ``calls`` calls, with ``hint`` only to the call after the first entry
        whose state hashes as an earlier entry's did; :class:`Unproven` where one does not
        return."""
        more = calls - self.obs.calls
        t = time.perf_counter()
        with _Bar(total=more, desc="observe", unit="call", disable=more <= FIRST << 6) as progress:
            while self.obs.calls < calls:
                n = min(C.CHUNK * 8, calls - self.obs.calls)
                try:
                    self.obs.run(n)
                except RuntimeError as e:
                    raise Unproven(f"entry ${self.pc:04X}: {e}") from e
                progress.update(n)
                if hint and self.obs.repeat is not None:
                    break
        self.seconds += time.perf_counter() - t
        return self

    def excluded(self, loc):
        """Whether ``loc`` is taken to carry no state: the stack page and the volatile."""
        return loc < REG and (0x100 <= loc < 0x200 or any(a <= loc < b for a, b in self.volatile))


def observe(state, pc, volatile=(), calls=FIRST):
    """A :class:`Watched` of ``calls`` calls of ``pc`` from ``state``."""
    return Watched(state, pc, volatile).run(calls)


def _noted(seen):
    """The observation's noted facts, with the keys of its accesses and edges."""
    firsts, noted = seen.obs.firsts(), seen.obs.noted()
    noted["accesses"] = np.frombuffer(firsts["accesses"][0], np.uint64).astype(np.int64)
    noted["edges"] = np.frombuffer(firsts["edges"][0], np.uint64).astype(np.int64)
    return noted


def _frame(seen, noted, inputs=False):
    """``(accesses, edges, facts, masks)`` of what ``noted`` holds: ``masks`` the data bytes
    asked for, the scratch candidates, the bytes stored and those of code; a load of a volatile
    byte refused unless ``inputs``."""
    state, pc = seen.state, seen.pc
    acc = accesses_of(noted["accesses"])
    vol = M.mask(seen.volatile)
    for (q, store), at in acc.items():
        if not (store or inputs) and vol[list(at)].any():
            raise Unproven(f"entry ${pc:04X} loads a volatile address at ${q:04X}")
    e = noted["edges"]
    edges = set(edges_of(e))
    mine = F.Facts(acc, frozenset({pc} | {q for x in edges for q in x}))
    return (
        acc,
        edges,
        mine,
        _masks(state, mine, seen.volatile),
    )


def _masks(state, mine, volatile):
    """``(data, cand, stores, code)`` bool masks of accesses and instructions ``mine``: the
    data bytes whose values are asked for, those loaded and stored, those stored and those of
    code (:func:`~awhbitahl.facts.footprint`)."""
    loaded, stores, code = F.footprint(mine, state)
    data, cand = stores & (~code | loaded), loaded & stores
    for lo, hi in F.exclude(tuple((lo, hi) for lo, hi in volatile)):
        data[lo:hi] = cand[lo:hi] = False
    return data, cand, stores, code


def carried(state, pc, volatile, calls, regs=None):
    """The bytes a value depending on a volatile load reaches in ``calls`` calls of ``pc`` from
    ``state`` and ``regs`` ``(a, x, y, sp, p)`` (default the core's reset values), which run the
    same instructions on the same addresses whatever each such load answers;
    :class:`~awhbitahl.facts.Unproven` where an answer decides one (docs/facts.md#inputs)."""
    if regs is None:
        m = C.machine(flat(state))
        regs = (m.a, m.x, m.y, m.sp, m.p)
    sites, free = decided(flat(state), regs, pc, F.MAX_CYCLES, calls, list(volatile))
    if sites:
        at, kind, addr, _ = sites[0]
        raise Unproven(
            f"entry ${pc:04X}: volatile ${addr:04X} decides the "
            f"{('load', 'store', 'transfer')[kind]} at ${at:04X}"
        )
    return frozenset(free)


def played(state, pc, volatile, calls):
    """``(Facts, live)`` of ``calls`` calls of ``pc`` from ``state``, ``live`` the bytes loaded
    and stored that some call loads before storing; :class:`~awhbitahl.facts.Unproven` where a
    volatile byte a call loads decides an address or a transfer, or a call does not return."""
    seen = Watched(state, pc, volatile).run(calls)
    noted = _noted(seen)
    frame = _frame(seen, noted, inputs=True)
    vol = M.mask(volatile)
    loads = (list(at) for (_, store), at in frame[0].items() if not store)
    some = any(vol[at].any() for at in loads)
    free = carried(state, pc, volatile, calls) if some else frozenset()
    acc, edges, _, (data, cand, stores, code) = frame
    slots = np.frombuffer(noted["slots"], np.uint64).astype(np.int64)
    twos = np.frombuffer(noted["pairs"], np.uint64).astype(np.int64)
    bad = set(noted["open"]) | {int(q) for q in np.unique(slots >> 36) if stores[q]}
    at = F._decoded([slots], bad, F._address)  # pylint: disable=protected-access
    pairs = F._decoded([twos], bad, F._pair)  # pylint: disable=protected-access
    shut = F.differ(at, acc, bad) | bad
    at = {q: v for q, v in at.items() if q[0] not in shut}
    pairs = {q: v for q, v in pairs.items() if q[0] not in shut}
    image = np.frombuffer(seen.state, np.uint8)
    held = dict(zip(noted["stored"][0], _bits(noted["stored"][1], len(noted["stored"][0]))))
    fetched = dict(zip(noted["fetched"][0], _bits(noted["fetched"][1], len(noted["fetched"][0]))))
    cells = {
        a: tuple(sorted({int(image[a])} | held.get(a, set())))
        for a in np.flatnonzero(data).tolist()
    }
    fetches = {
        a: tuple(sorted({int(image[a])} | fetched.get(a, set())))
        for a in np.flatnonzero(code & stores).tolist()
    }
    for given in (cells, fetches):
        given.update((a, EVERY) for a in free & given.keys())
    early = set(noted["loaded"])
    spots = np.flatnonzero(cand).tolist()
    dead = frozenset(a for a in spots if a not in early)
    facts = F.Facts(
        accesses=acc,
        executed=frozenset({pc} | {q for e in edges for q in e}),
        edges=frozenset(edges),
        proven={pc: "certificate"},
        certificates=(_record(pc, calls, at, cells, fetches, dead),),
        states=(acc,),
        assumed=(),
        slots=at,
        bases=pairs,
        state_slots=(at,),
        state_bases=(pairs,),
        cells=cells,
        scratch=dead,
        fetches=fetches,
        heights=heights(seen.state, pc, calls),
    )
    return facts, frozenset(a for a in spots if a in early)


def heights(state, pc, calls):
    """``{pc: frozenset}`` of the stack heights ``calls`` calls of ``pc`` from ``state`` run each
    instruction at."""
    session = trace.Session(state, F.MAX_CYCLES, True, None)
    for _ in range(calls):
        session.call(pc)
    return {q: frozenset(h) for q, h in trace.heights_of(session.fold()[0]).items()}


def _bits(raw, n):
    """``n`` sets of the values set in 32-byte bitsets ``raw``."""
    bits = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little").reshape(n, 256)
    return [set(np.flatnonzero(b).tolist()) for b in bits]


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _record(pc, calls, slots, cells, fetches, dead):
    """The record of ``calls`` calls played from one start state."""
    return {
        "entry": pc,
        "form": "played",
        "kind": "played",
        "closed": False,
        "calls": int(calls),
        "scope": {"calls": int(calls)},
        "ok": True,
        "assumed": [],
        "slots": len(slots),
        "cells": len(cells),
        "fetches": len(fetches),
        "scratch": len(dead),
        "cost": {
            "calls": int(calls),
            "situations": 0,
            "passes": [{"by": "observe", "calls": int(calls)}],
        },
        "exact": {"claim": "exact", "by": "play", "checked": {"calls": int(calls)}},
    }
