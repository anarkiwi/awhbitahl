"""Run facts of an entry called again and again: proven from each start state by a certificate
and its verification, or, from a code state, observed (docs/runfacts.md)."""

from typing import NamedTuple

import numpy as np
from cloudchaymber import masks
from jennings.memory import NativeMemory
from tqdm import tqdm

from awhbitahl import certificate as V
from awhbitahl import components as C
from awhbitahl import compose as K
from awhbitahl import facts as F
from awhbitahl.facts import LIMIT, MAX_CYCLES, TAINT, union
from awhbitahl.native import mpu_of

__all__ = [
    "ASSUMED",
    "CODE_CALLS",
    "Certified",
    "Observed",
    "Unproven",
    "certify",
    "observe",
]

#: Calls observed from a code state given no count of its own.
CODE_CALLS = 256
#: What a certified fact rests on, beside the check itself.
ASSUMED = (
    "the native 6502 core is the machine and its flow tables name every input of each output",
    "an entry but init has no input: it loads no volatile address, and no excluded location "
    "carries state",
    "the host calls each entry but init with A = 0 only",
    "each start state is the one init leaves on the machine for its A",
)


class Certified(NamedTuple):
    """The facts :func:`certify` proves, in the order a lifter's run facts take them."""

    accesses: dict
    executed: frozenset
    edges: frozenset
    proven: dict
    certificates: tuple
    states: tuple
    assumed: tuple
    slots: dict
    bases: dict
    state_slots: tuple
    state_bases: tuple
    cells: dict
    scratch: frozenset
    fetches: dict


class Observed(NamedTuple):
    """The accesses, instructions and edges :func:`observe` sees."""

    accesses: dict
    executed: frozenset
    edges: frozenset


class Unproven(RuntimeError):
    """A run fact asked for that no check proves."""


def _exclude(volatile):
    """The ranges a certificate takes to carry no state: the stack page and ``volatile``."""
    return (C.STACK, *(range(lo, min(hi, 0x10000)) for lo, hi in volatile))


def certify(states, pc, volatile, limit=LIMIT):
    """The :class:`Certified` facts of entry ``pc`` called with ``A = 0`` from each of ``states``
    (images of the whole address space), each certified and verified, with the values its
    certified calls give (:func:`valued`)."""
    vol, states = masks.mask(volatile), [bytes(s) for s in states]
    edges, certs, own, got = set(), {}, {}, {}
    for state in tqdm(sorted(set(states)), desc="certify", unit="state"):
        cert, verdict = _certified(state, pc, volatile, limit)
        mine = {}
        for (q, kind), at in cert.accesses.items():
            store = kind == C.STORE
            if not store and vol[list(at)].any():
                raise Unproven(f"entry ${pc:04X} loads a volatile address at ${q:04X}")
            mine[(q, store)] = mine.get((q, store), frozenset()) | frozenset(at)
        own[state] = mine
        edges.update(cert.edges)
        got[state] = valued(state, pc, cert, mine, volatile, limit)
        record = {"calls": cert.calls, "feed": len(cert.feed), "ok": verdict.ok}
        certs[state] = {**record, "assumed": list(verdict.assumed), **got[state].record()}
    executed = {pc} | {a for a, _ in edges} | {b for _, b in edges}
    per = tuple(own[s] for s in states)
    acc = {}
    for mine in per:
        acc = union(acc, mine)
    each = [got[s] for s in states]
    shut = set().union(*(v.open for v in each))
    at = tuple(_kept(v.slots, shut) for v in each)
    pairs = tuple(_kept(v.pairs, shut) for v in each)
    joined = [{}, {}]
    for a, b in zip(at, pairs):
        joined = [union(joined[0], a), union(joined[1], b)]
    return Certified(
        acc,
        frozenset(executed),
        frozenset(edges),
        {pc: "certificate"},
        tuple(certs[s] for s in states),
        per,
        ASSUMED,
        joined[0],
        joined[1],
        at,
        pairs,
        _joined_values(each, states, "cells"),
        _scratch(each, per),
        _joined_values(each, states, "fetches"),
    )


def _certified(state, pc, volatile, limit):
    """``(certificate, verdict)`` of entry ``pc`` from ``state``, an image of
    the whole address space, verified;
    :class:`Unproven` where it has none or its verdict is not clean."""
    try:
        cert = V.certify(state, pc, limit, max_cycles=MAX_CYCLES, exclude=_exclude(volatile))
    except RuntimeError as e:
        raise Unproven(f"entry ${pc:04X} is not certified: {e}") from e
    if isinstance(cert, V.Open):
        raise Unproven(f"entry ${pc:04X} has no cover point within {limit} calls: {cert}")
    verdict = V.verify(state, cert, taint=TAINT)
    if not verdict.ok:
        raise Unproven(f"entry ${pc:04X}: {verdict.failed}: {verdict.detail}")
    if verdict.assumed:
        raise Unproven(f"entry ${pc:04X} leans on excluded locations {verdict.assumed}")
    return cert, verdict


def _scratch(each, per):
    """The bytes each state's calls (:class:`Valued`, accesses ``per``) store before loading
    them or never access."""
    touched = [frozenset().union(*mine.values()) for mine in per]
    dead = frozenset().union(*(v.dead for v in each))
    return frozenset(
        a for a in dead if all(a in v.dead or a not in t for v, t in zip(each, touched))
    )


def _kept(placed, shut):
    """``placed`` (``{(pc, store, i): set}``) without the instructions ``shut``."""
    return {k: v for k, v in placed.items() if k[0] not in shut}


def _joined_values(each, states, name):
    """``{addr: values}`` of the :class:`Valued` field ``name`` joined over the start states:
    the bytes bound in every state that has them, each with its values in all of them and, in
    a state that never stores it, the value the state holds there."""
    bound, left = {}, set()
    for v in each:
        bound.update((a, set()) for a in getattr(v, name))
        left |= getattr(v, f"{name}_open")
    out = {}
    for a in sorted(set(bound) - left):
        values = set()
        for v, state in zip(each, states):
            values.update(getattr(v, name).get(a, (state[a],)))
        out[a] = tuple(sorted(values))
    return out


class Valued:
    """What the certified calls of one state give beside their accesses and edges
    (:func:`valued`).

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
    def __init__(self, placed, cells, fetches, dead, live):
        self.slots, self.pairs, self.open = placed
        every = {a for a, v in cells[0].items() if len(v) == 0x100}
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


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def valued(state, pc, cert, acc, volatile, limit=LIMIT):
    """The :class:`Valued` of certificate ``cert`` of entry ``pc`` from ``state``, an
    image of the whole address space,
    ``acc`` its accesses ``{(pc, store): addresses}``: its calls replayed once each
    (jennings' :mod:`~awhbitahl.facts` stages, each class's first call where a value
    is not asked for), the slots and pairs where they join to the certified accesses, the
    values each code cell held when fetched where the certificate bounds them, the values each
    data cell of the feed held, and the bytes dead at entry."""
    mine = F.Facts(acc, frozenset({pc} | {q for e in cert.edges for q in e}))
    if isinstance(cert, V.Composed):
        return composed_valued(state, pc, cert, mine, volatile)
    ran = C.Calls(state, pc, max_cycles=MAX_CYCLES)
    run = {"limit": limit, "max_cycles": MAX_CYCLES}
    passes = F.Passes(state, pc, cert, mine, **run, calls=ran)
    cells = stored(state, pc, cert, mine, volatile, passes)
    at, pairs, _, shut = F.slot_values(state, pc, cert, mine, **run, calls=ran, passes=passes)
    fetched, _, left = F.cell_values(state, pc, cert, mine, **run, passes=passes)
    dead, live = F.scratch(
        state, pc, cert, mine, _spans(volatile), max_cycles=MAX_CYCLES, calls=ran
    )
    fetched = {a: tuple(v) for a, v in fetched.items() if a not in left}
    return Valued(
        (at, pairs, set(shut)),
        cells,
        (fetched, set(left)),
        dead,
        live,
    )


def _bits(raw, n):
    """``n`` rows of the values set in 32-byte bitsets ``raw``."""
    bits = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little").reshape(n, 256)
    return [set(np.flatnonzero(b).tolist()) for b in bits]


def _lead_noted(state, pc, cert, stores, asked):
    """``(slots, pairs, open, fetched, stored, early)`` of the whole calls before ``cert``'s
    first cut call (``stores`` the bool bytes stored), ``asked`` the bool code and data bytes
    whose values are asked for;
    ``fetched`` ``{addr: (values, kind)}`` as the composed runs note them."""
    if not cert.lead:
        return {}, {}, set(), {}, {}, set()
    slots, pairs, shut = F.slots(state, pc, cert.lead, stores, max_cycles=MAX_CYCLES)
    got = F.valued(state, pc, cert.lead, asked[0], max_cycles=MAX_CYCLES, pairs=False)
    cells, bits, seen, other = got.cells()
    cells = np.frombuffer(cells, np.uint16).tolist()
    kinds = [int(f) | int(o) << 1 for f, o in zip(seen, other)]
    fetched = {a: (v, k) for a, v, k in zip(cells, _bits(bits, len(cells)), kinds) if k}
    held = F.stored_values(state, pc, cert.lead, asked[1], max_cycles=MAX_CYCLES)
    early, m = set(), mpu_of(NativeMemory(bytes(state)[:0x10000]))
    for _ in range(cert.lead):
        _, log = m.run_to_rts_accesses(pc, cert.acc, MAX_CYCLES)
        log = np.asarray(log, np.int64)
        _, first = np.unique(log & 0xFFFF, return_index=True)
        early.update((log[first][(log[first] >> 16 & 1) == 0] & 0xFFFF).tolist())
    return slots, pairs, set(shut), fetched, {a: set(v) for a, v in held.items()}, early


def _seen(noted):
    """``({addr: values}, {addr: kind})`` of the fetches a native ``noted`` holds."""
    addrs, raw = noted["fetched"]
    return dict(zip(addrs, _bits(raw, len(addrs)))), dict(zip(addrs, noted["kind"]))


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _fetched(state, pc, cert, noted, lead, cells):
    """``(values, open)`` of the code bytes ``cells`` as composed certificate ``cert``'s runs
    (``noted``) and lead calls (``lead``, as :func:`_lead_noted` has them) fetch them; a byte
    a run fetches other than as an operand and some run stores is composed again held whole."""
    image, feed = np.frombuffer(bytes(state)[:0x10000], np.uint8), set(cert.feed)
    seen, kind = _seen(noted)
    written = set(noted["stored"][0])
    moving = {a for a in cells if a not in feed and kind.get(a, 0) & 2 and a in written}
    exact, shut = {}, set(moving)
    if moving:
        vol = tuple(range(lo, hi) for lo, hi in cert.volatile)
        run = {"acc": cert.acc, "max_cycles": cert.max_cycles}
        try:
            comp = K.compose(state, pc, volatile=vol, whole=moving, **run)
            exact = _seen(K.noted(state, comp, pc, **run))[0]
            held = {c for cs in comp.cells for c in cs}
            shut = set()
        except K.Refused:
            held = set()
        exact = {a: v for a, v in exact.items() if a in held & moving}
    values = {}
    for a in map(int, cells):
        got = exact.get(a, seen.get(a, set())) | lead.get(a, (set(), 0))[0]
        values[a] = sorted({int(image[a])} | got)
    return values, shut


def composed_valued(state, pc, cert, mine, volatile):
    """The :class:`Valued` of composed certificate ``cert`` (accesses and instructions
    ``mine``): what its runs and lead calls show, a unit's cell's values widened past its mask,
    a byte no run stores bound, and a byte dead where no run loads it before storing it."""
    loaded, stores, code = F.footprint(mine, state)
    data = stores & (~code | loaded)
    for lo, hi in F.exclude(_spans(volatile)):
        data[lo:hi] = False
    noted = K.noted(state, cert.composition(), pc, acc=cert.acc, max_cycles=cert.max_cycles)
    lead = _lead_noted(state, pc, cert, stores, (code & stores, data))
    keys = np.frombuffer(noted["slots"], np.uint64).astype(np.int64)
    twos = np.frombuffer(noted["pairs"], np.uint64).astype(np.int64)
    bad = set(noted["open"]) | lead[2]
    bad |= {int(q) for q in np.unique(keys >> 36) if stores[q]}
    at = F.union(F._decoded([keys], bad, F._address), lead[0])  # pylint: disable=protected-access
    pairs = F.union(F._decoded([twos], bad, F._pair), lead[1])  # pylint: disable=protected-access
    left = F.differ(at, mine.accesses, bad)
    shut = left | bad
    at = {q: v for q, v in at.items() if q[0] not in shut}
    pairs = {q: v for q, v in pairs.items() if q[0] not in shut}
    image, feed = np.frombuffer(bytes(state)[:0x10000], np.uint8), set(cert.feed)
    fetched, open_ = _fetched(state, pc, cert, noted, lead[3], np.flatnonzero(code & stores))
    addrs, raw = noted["stored"]
    held = dict(zip(addrs, _bits(raw, len(addrs))))
    still = set(np.flatnonzero(data).tolist()) - set(held)
    values = {
        a: tuple(sorted({int(image[a])} | held.get(a, set()) | lead[4].get(a, set())))
        for a in np.flatnonzero(data).tolist()
        if a in feed or a in still
    }
    values = F.widened(values, cert.masks)
    fetched = {a: tuple(v) for a, v in F.widened(fetched, cert.masks).items() if a not in open_}
    early = set(noted["early"]) | lead[5]
    cand = loaded & stores
    for lo, hi in F.exclude(_spans(volatile)):
        cand[lo:hi] = False
    dead = [a for a in np.flatnonzero(cand).tolist() if a not in early]
    live = [a for a in np.flatnonzero(cand).tolist() if a in early]
    data_open = set(np.flatnonzero(data).tolist()) - feed - still
    return Valued((at, pairs, shut), (values, data_open), (fetched, open_), dead, live)


def _spans(volatile):
    """``volatile`` as ``(lo, hi)`` pairs."""
    return tuple((lo, hi) for lo, hi in volatile)


def stored(state, pc, cert, facts, volatile, passes):
    """``(cells, open)``: jennings' ``data_values`` of the bytes ``facts`` stores outside the
    stack page, ``volatile`` and the code run: each of the certificate's feed with every value
    it holds over its calls, in the first of ``passes`` (jennings' ``Passes``), and the
    others."""
    cells, left = F.data_values(
        state, pc, cert, facts, volatile, max_cycles=MAX_CYCLES, passes=passes
    )
    return cells, set(left)


def observe(state, pc, volatile, calls=CODE_CALLS):
    """The :class:`Observed` facts of ``calls`` calls of entry ``pc`` with ``A = 0`` from ``state``,
    an image of the whole address space, on the native core, as seen: no certificate, so no
    entry is proven by them. :class:`Unproven` where a call does not return or loads a volatile
    address."""
    vol = masks.mask(volatile)
    mpu = mpu_of(NativeMemory(bytes(state)[:0x10000]))
    acc, edges = {}, set()
    for n in tqdm(range(calls), desc="observe", unit="call", leave=False, disable=None):
        trace, log = mpu.run_to_rts_accesses(pc, 0, MAX_CYCLES)
        if mpu.pc != 2:
            raise Unproven(f"entry ${pc:04X} does not return on call {n}")
        pcs = np.asarray(trace.pc, dtype=np.int64)
        edges.update(zip(pcs[:-1].tolist(), pcs[1:].tolist()))
        log = np.asarray(log, dtype=np.int64)
        at, store, ea = log >> 17, (log >> 16) & 1, log & 0xFFFF
        loads = ea[(store == 0) & vol[ea]]
        if loads.size:
            raise Unproven(f"entry ${pc:04X} loads a volatile address ${int(loads[0]):04X}")
        for q, w, a in set(zip(at.tolist(), store.tolist(), ea.tolist())):
            acc.setdefault((q, bool(w)), set()).add(a)
    executed = {pc} | {a for a, _ in edges} | {b for _, b in edges}
    accesses = {k: frozenset(v) for k, v in acc.items()}
    return Observed(accesses, frozenset(executed), frozenset(edges))
