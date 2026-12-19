"""Facts of a number of calls of an entry, as one observation of them plays them
(docs/facts.md#length-mode): what those calls run, access, store and fetch, nothing more."""

import numpy as np

from awhbitahl import facts as F
from awhbitahl import planned as P


def played(state, pc, volatile, calls):
    """``(Facts, live)`` of ``calls`` calls of ``pc`` from ``state``, ``live`` the bytes loaded
    and stored that some call loads before storing; :class:`~awhbitahl.facts.Unproven` where a
    call loads a volatile byte or does not return."""
    seen = P.Watched(state, pc, volatile).run(calls)
    noted = P._noted(seen)  # pylint: disable=protected-access
    frame = P._frame(seen, noted)  # pylint: disable=protected-access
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
    )
    return facts, frozenset(a for a in spots if a in early)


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
