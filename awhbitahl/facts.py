# pylint: disable=too-many-lines
"""Run facts of a repeatedly called entry from each start state, proven by the whole state's
repeat or by a verified certificate with every load of an input range an input: accesses, edges,
self-modified cell values, data bytes' stored values, scratch bytes and access slots
(docs/facts.md).
"""

import dataclasses
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import reduce

import numpy as np
from cloudchaymber.flow.graph import LEN, instruction_bytes, stored_first
from cloudchaymber.isa import OPCODES, length
from jennings.machine import cap
from tqdm import tqdm

from awhbitahl import certificate as V
from awhbitahl import components as C
from awhbitahl import memo
from awhbitahl.entry import entered, stub
from awhbitahl.layout import FLAG_BITS, INDEXES, N_ACC, access_keys, bitsets, flat
from awhbitahl.native import Cancel, Stored, Valued
from awhbitahl.threads import _beside

#: The calls a certificate or closure may cover at most.
LIMIT = 2_000_000
#: The calls the whole-state memo may run before a state takes the certificate route.
MEMO_LIMIT = 1 << 22
#: The calls the whole-state memo runs before a state's flow is tried, and those it is learned
#: over (:func:`flowed`).
QUICK = memo.QUICK
#: The cycles one call may take.
MAX_CYCLES = 10_000_000
#: How :func:`certify` has ``verify`` taint the calls: each class's first call, restored, the
#: classes checked against the replay.
TAINT = "classes"
#: What a certified fact rests on, beside the check itself.
ASSUMED = (
    "the native 6502 core is the machine and its flow tables name every input of each output",
    "every load of an input range is an input whose value steers only hardware writes",
    "no excluded location (the stack page, the volatile ranges) carries state",
    "the host calls the entry with A = 0 only",
)
#: The :class:`Facts` fields :func:`slot_sets` gives.
SLOTS = ("slots", "bases", "state_slots", "state_bases")


@dataclass(frozen=True)
class Facts:
    """The certified facts of an entry's calls from its start states, as a lifter takes them
    (fields in docs/facts.md). :func:`certify` and :func:`awhbitahl.runfacts.certify` give
    them; :func:`union` joins two; a value field is None where the proof does not give it.

    ``accesses`` ``{(pc, store): frozenset}``; ``proven`` ``{pc: how}``; ``certificates``
    each state's JSON-ready record; ``states`` each state's own ``accesses``; ``slots`` and
    ``bases`` ``{(pc, store, i): frozenset}``; ``cells`` and ``fetches`` ``{addr: values}``;
    ``entry`` the entry registers and ``driver`` the host's accesses between calls.
    """

    accesses: dict = field(default_factory=dict)
    executed: frozenset = frozenset()
    edges: frozenset = frozenset()
    proven: dict = field(default_factory=dict)
    certificates: tuple = ()
    states: tuple = ()
    assumed: tuple = ()
    slots: dict = None
    bases: dict = None
    state_slots: tuple = None
    state_bases: tuple = None
    cells: dict = None
    scratch: frozenset = None
    fetches: dict = None
    entry: dict = None
    driver: frozenset = None

    def __or__(self, other):
        return union(self, other)

    def addresses(self, pcs):
        """The addresses the data accesses (loads and stores) of instructions ``pcs`` take."""
        out = set()
        for pc in pcs:
            out |= self.accesses.get((pc, False), frozenset())
            out |= self.accesses.get((pc, True), frozenset())
        return out

    def touches(self, a):
        """Whether a data access of the calls takes address ``a``."""
        return any(a in at for at in self.accesses.values())

    def reads(self, a, fetched=False):
        """Whether the calls may read byte ``a``: a data access takes it or, where
        ``fetched``, an executed instruction may hold it."""
        held = fetched and any((a - k) & 0xFFFF in self.executed for k in range(3))
        return held or self.touches(a)

    def ran(self, pc):
        """Whether instruction ``pc`` runs."""
        return pc in self.executed

    def summary(self):
        """JSON-ready counts and the proof's records."""
        return {
            "entries": {f"{pc:04x}": how for pc, how in sorted(self.proven.items())},
            "executed": len(self.executed),
            "sites": len(self.accesses),
            "certificates": list(self.certificates),
            "assumed": list(self.assumed),
        }


class Unproven(RuntimeError):
    """A run fact asked for that no check proves."""


class Segmenting(Unproven):
    """A certificate asked for without segments where it would search them."""


class Dependent(Unproven):
    """A certificate refused because a hardware read steers more than hardware writes:
    `sites` holds the verdict's ``Dependent`` of each read site."""

    def __init__(self, pc, sites):
        self.sites = tuple(sites)
        words = "; ".join(d.detail for d in self.sites)
        super().__init__(f"play at ${pc:04X} depends on input: {words}")


def merge(a, b):
    """The sets ``a`` and ``b`` (``{key: frozenset}``) together, key by key."""
    out = dict(a)
    for k, at in b.items():
        out[k] = out.get(k, frozenset()) | at
    return out


def per_state(a, b):
    """Per-state sets ``a`` and ``b`` (tuples of ``{key: frozenset}``) together: each
    state's merged where both give the same number of states, else the side that gives any."""
    if a and b and len(a) == len(b):
        return tuple(merge(x, y) for x, y in zip(a, b))
    return a or b


def value_sets(a, b, name):
    """The value sets ``name`` (``cells`` or ``fetches``) of facts ``a`` and ``b`` together:
    a byte one side bounds where the other bounds it too (the values of both) or never reads
    it (no data access takes it; for ``fetches``, no executed instruction may hold it)."""
    return _values((a, b), None, name)


def _unbound(part, image, name):
    """bool [65536]: the bytes facts ``part`` of a run from ``image`` may change that its
    value set ``name`` would bound: for ``cells`` those it stores, a byte only run aside, for
    ``fetches`` those of its instructions it stores."""
    loaded, stored, code = footprint(Facts(part.accesses, part.executed), image)
    return stored & (code if name == "fetches" else ~code | loaded)


def _values(parts, images, name):
    """The value sets ``name`` of ``parts`` together, None where one has none: each byte some
    part bounds, with the values of every part that bounds it. A part that does not drops
    the byte where it may change it; else, with ``images``, it adds the value its own holds
    there, and without them drops the byte where it reads it."""
    if any(getattr(p, name) is None for p in parts):
        return None
    left = [_unbound(p, m, name) for p, m in zip(parts, images or ())]
    out = {}
    for at in sorted(set().union(*(getattr(p, name) for p in parts))):
        values = set()
        for i, part in enumerate(parts):
            got = getattr(part, name).get(at)
            if got is not None:
                values.update(got)
            elif images is None and part.reads(at, name == "fetches"):
                break
            elif images is not None and left[i][at]:
                break
            elif images is not None:
                values.add(images[i][at])
        else:
            out[at] = tuple(sorted(values))
    return out


def kept_scratch(facts, other):
    """The scratch bytes of ``facts`` that stay scratch beside facts ``other``: those
    ``other`` holds scratch too or never loads."""
    if facts.scratch is None or other.scratch is None:
        return None
    loaded = {a for (_, store), at in other.accesses.items() if not store for a in at}
    return frozenset(x for x in facts.scratch if x in other.scratch or x not in loaded)


def _entries(a, b):
    """Entry register sets ``a`` and ``b`` together, register by register."""
    return {r: tuple(sorted(set(a.get(r, ())) | set(b.get(r, ())))) for r in a.keys() | b.keys()}


#: What makes a record's claim hold (docs/facts.md#exactness).
EXACT_BY = (
    "determinism",
    "prefix replay",
    "verified transitions",
    "sandwich",
    "taint",
    "congruence",
)


def exactness(by, prefix_calls, **checked):
    """A record's ``exact``: its claim, ``exact``, the check ``by`` (:data:`EXACT_BY`) that
    makes it hold, the calls ``prefix_calls`` that check played from the start state and what
    else it ``checked``, and ``only_claimed``, the elements the claim holds that the calls
    played do not make: none, as every check refuses a claim that holds more."""
    if by not in EXACT_BY:
        raise ValueError(f"no check {by!r}")
    return {
        "claim": "exact",
        "by": by,
        "checked": {"prefix_calls": int(prefix_calls), **checked},
        "only_claimed": dict.fromkeys(("accesses", "edges", "cells", "fetches"), 0),
    }


#: The kinds of element a :class:`Facts` holds (docs/factsources.md).
KINDS = ("executed", "edge", "access", "slot", "base", "cell", "fetch", "scratch")


def _keyed(placed, wide):
    """Element keys ``(pc, store, i, *item)`` of ``{(pc, store, i): frozenset}``."""
    return {(*k, *(x if wide else (x,))) for k, got in (placed or {}).items() for x in got}


def elements(facts):
    """``{kind: set of element keys}`` of :class:`~awhbitahl.facts.Facts` ``facts``."""
    return {
        "executed": {(pc,) for pc in facts.executed},
        "edge": set(facts.edges),
        "access": {(pc, s, a) for (pc, s), at in facts.accesses.items() for a in at},
        "slot": _keyed(facts.slots, False),
        "base": _keyed(facts.bases, True),
        "cell": {(a, v) for a, vs in (facts.cells or {}).items() for v in vs},
        "fetch": {(a, v) for a, vs in (facts.fetches or {}).items() for v in vs},
        "scratch": {(a,) for a in facts.scratch or ()},
    }


def diff(a, b):
    """``{kind: {"added": [...], "removed": [...]}}``: the element keys (:func:`elements`)
    :class:`Facts` ``b`` holds and ``a`` does not, and those ``a`` holds and ``b`` does not,
    ascending, for each kind either holds one of."""
    x, y = elements(a), elements(b)
    out = {}
    for kind in KINDS:
        added, removed = sorted(y[kind] - x[kind]), sorted(x[kind] - y[kind])
        if added or removed:
            out[kind] = {"added": added, "removed": removed}
    return out


def _open(part):
    """The instructions of facts ``part`` with a data access and no slot: those its proof
    places no access of."""
    placed = {q for q, _, _ in part.slots}
    return {q for q, _ in part.accesses if q not in placed}


def _placed(placed, shut):
    """``placed`` (``{(pc, store, i): set}``) without the instructions ``shut``."""
    return {k: v for k, v in placed.items() if k[0] not in shut}


def joined(parts, images=None, apart=False):
    """:class:`Facts` ``parts`` together (docs/facts.md#one-facts-type): the song set of the
    runs from ``images``, one per part and held on its own, or without them of parts that may
    share a run. Per-state facts follow part by part, or with ``apart`` are joined state by
    state (:func:`per_state`); an instruction a part leaves open has no slot in any."""
    parts = tuple(parts)
    shut = set()
    if all(p.slots is not None for p in parts):
        shut.update(*map(_open, parts))
    got = {}
    for name in ("slots", "bases", "entry", "driver"):
        held = [getattr(p, name) for p in parts]
        got[name] = None if any(e is None for e in held) else held
    for name in ("states", "state_slots", "state_bases"):
        held = [getattr(p, name) for p in parts]
        if any(e is None for e in held):
            got[name] = None
        elif apart:
            got[name] = reduce(per_state, held, ())
        else:
            got[name] = tuple(s for e in held for s in e)
    for name in ("slots", "bases"):
        if got[name] is not None:
            got[name] = reduce(merge, (_placed(e, shut) for e in got[name]), {})
        if got[f"state_{name}"] is not None:
            got[f"state_{name}"] = tuple(_placed(s, shut) for s in got[f"state_{name}"])
    dead = None
    if all(p.scratch is not None for p in parts):
        touched = [frozenset().union(*p.accesses.values()) for p in parts]
        dead = frozenset(
            x
            for p in parts
            for x in p.scratch
            if all(x in q.scratch or x not in at for q, at in zip(parts, touched))
        )
    return Facts(
        reduce(merge, (p.accesses for p in parts), {}),
        frozenset().union(*(p.executed for p in parts)),
        frozenset().union(*(p.edges for p in parts)),
        {k: v for p in parts for k, v in p.proven.items()},
        tuple(c for p in parts for c in p.certificates),
        got["states"],
        tuple(dict.fromkeys(a for p in parts for a in p.assumed)),
        got["slots"],
        got["bases"],
        got["state_slots"],
        got["state_bases"],
        _values(parts, images, "cells"),
        dead,
        _values(parts, images, "fetches"),
        reduce(_entries, got["entry"]) if got["entry"] else None,
        reduce(frozenset.union, got["driver"]) if got["driver"] else None,
    )


def union(a, b):
    """:class:`Facts` ``a`` and ``b`` together, as the facts of the song set they come from
    (docs/facts.md#one-facts-type): :func:`joined` of the two, their per-state facts joined
    state by state."""
    return joined((a, b), apart=True)


def exclude(volatile):
    """The ranges a certificate takes to carry no state: the stack page and `volatile`."""
    return ((C.STACK.start, C.STACK.stop), *volatile)


#: :func:`awhbitahl.layout.flat`, by the name its importers use.
_flat = flat


def census(calls, n):
    """``(census, classes)``: the census of :class:`~.components.Calls` `calls`, run on to at
    least `n` calls, and how many of its classes the first `n` calls make (classes are numbered
    in order of first call); ``(None, 0)`` where a call fails."""
    try:
        cen = calls.run(max(calls.calls, n)).census
    except RuntimeError:
        return None, 0
    lo, hi = 0, cen.classes
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (mid + 1, hi) if cen.first(mid) < n else (lo, mid)
    return cen, lo


# pylint: disable-next=too-many-arguments
def certificate(
    image,
    pc,
    volatile=(),
    taint=None,
    *,
    limit=LIMIT,
    max_cycles=MAX_CYCLES,
    inputs=(),
    calls=None,
    machine=None,
    segments=True,
):
    """(certificate, verdict) of entry `pc` called again and again with ``A = 0`` from the
    flat `image`, every load of `inputs` (and `machine`'s addresses) an input; :class:`Unproven`
    where there is no cover point within `limit` calls or the verdict is not clean, and
    :class:`Segmenting` where `segments` is False and segments would be searched. `calls`, a
    :class:`~.components.Calls` of the entry, holds the census ``"classes"`` taints."""
    image = flat(image)
    try:
        cert = V.certify(
            image,
            pc,
            limit,
            max_cycles=max_cycles,
            exclude=exclude(volatile),
            inputs=inputs,
            machine=machine,
            segments=segments,
        )
    except V.Segmenting as e:
        raise Segmenting(f"play at ${pc:04X} needs segments: {e}") from e
    except RuntimeError as e:
        raise Unproven(f"play at ${pc:04X} is not certified: {e}") from e
    if isinstance(cert, V.Open):
        raise Unproven(f"play at ${pc:04X} has no cover point within {limit} calls: {cert}")
    kw = {} if taint is None else {"taint": taint}
    if taint == "classes" and calls is not None:
        cen = census(calls, int(cert.calls))[0]
        kw["census"] = cen if cen is None or cen.calls == cert.calls else cen.prefix(cert.calls)
    verdict = V.verify(image, cert, **kw)
    if verdict.dependent:
        raise Dependent(pc, verdict.dependent)
    if not verdict.ok:
        raise Unproven(f"play at ${pc:04X}: {verdict.failed}: {verdict.detail}")
    if verdict.assumed:
        held = " ".join(C.location(a) for a in verdict.assumed)
        raise Unproven(f"play at ${pc:04X} assumes {held} hold what flat RAM holds")
    return cert, verdict


@dataclass(frozen=True)
class Closed:
    """The whole state's repeat: every call is one of the first ``calls`` again, and those
    make ``accesses`` ``{(pc, store): frozenset}`` and ``edges`` ``(pc, next)``."""

    calls: int
    accesses: dict
    edges: tuple
    reads: int = 0
    entry: tuple = None
    driver: tuple = None


# pylint: disable-next=too-many-arguments
def closure(
    image, pc, volatile=(), *, limit=MEMO_LIMIT, max_cycles=MAX_CYCLES, inputs=(), machine=None
):
    """:class:`Closed` of entry `pc` called again and again with ``A = 0`` from the flat `image`
    by :func:`awhbitahl.memo.orbit` over :func:`awhbitahl.memo.state_cells`, `volatile` and
    `inputs` volatile but where `machine` answers; None where it stays open within `limit`
    calls, a call loads a volatile address, jams or does not return by the RTS of its own
    frame within `max_cycles`."""
    spans = [range(lo, hi) for lo, hi in (*volatile, *inputs)]
    held = spans if machine is None else machine.volatile(spans)
    cells = memo.state_cells(keep=(range(0x10000),), volatile=held)
    m, more = C.machine(flat(image)), {} if machine is None else {"machine": machine}
    got = memo.orbit(m, pc, 0, max_cycles, limit, cells=cells, volatile=spans, **more)
    end, calls, acc, edges, stats = got
    if end != "closed":
        return None
    out = {}
    for (q, kind), at in V._accesses(np.asarray(acc, np.int64)).items():
        out[(q, kind == C.STORE)] = frozenset(at)
    reads = stats["devices"]["reads"] if machine is not None else 0
    if machine is None:
        return Closed(int(calls), out, V._edges(np.asarray(edges, np.int64)), reads)
    dev = stats["devices"]
    entry = tuple(map(tuple, dev["entry"]))
    driver = tuple((int(a), bool(s)) for a, s in dev["driver"])
    return Closed(int(calls), out, V._edges(np.asarray(edges, np.int64)), reads, entry, driver)


@dataclass(frozen=True)
class Flowed:
    """Every access and edge of an entry's calls by the flow of ``calls`` calls
    (:func:`flowed`): ``route`` ``"fed"`` where the fed cells repeat within them, every later
    call then one of them again, or ``"kept"`` where the kept cells do and each unit, followed
    through their cycle, met no situation those calls had not; ``feed`` the fed cells."""

    calls: int
    accesses: dict
    edges: tuple
    route: str
    feed: tuple = ()


# pylint: disable-next=too-many-arguments,too-many-locals
def flowed(
    image, pc, volatile=(), *, learn=None, max_cycles=MAX_CYCLES, inputs=(), far=0, beyond=0
):
    """:class:`Flowed` of entry `pc` called with ``A = 0`` from the flat `image` by the fed or
    kept route of the flow of the calls (docs/memo.md) over `learn` calls (None: :data:`QUICK`),
    `volatile` and `inputs` volatile, and with `far` by its ``fed-far`` or ``kept-far`` route
    within `far` calls; a kept route may run `beyond` situations beyond its calls (None:
    ``kept.RUNS``). None where no route completes, a call loads a volatile address or does
    not return (docs/facts.md)."""
    spans = [range(lo, hi) for lo, hi in (*volatile, *inputs)]
    learn = QUICK if learn is None else learn
    mpu, cache = C.machine(flat(image)), {}
    found = memo._fed(mpu, pc, 0, max_cycles, learn, spans, cache, runs=beyond)
    if found is None and far:
        found = memo._far(mpu, pc, 0, max_cycles, far, learn, spans, cache, beyond)
    if found is None:
        return None
    acc, edges, stats = found
    out = {}
    for (q, kind), at in V._accesses(np.asarray(acc, np.int64)).items():
        out[(q, kind == C.STORE)] = frozenset(at)
    calls = stats["tail"] + stats["period"] if "tail" in stats else stats["learned"]
    if stats["route"].startswith("kept"):
        calls = stats["learned"]
    edges = V._edges(np.asarray(edges, np.int64))
    feed = tuple(sorted(next(reversed(cache.values()))[0].feed))
    return Flowed(int(calls), out, edges, stats["route"], feed)


#: The entry registers :func:`entry_sets` gives.
REGISTERS = ("a", "x", "y", "c", "z", "i", "d", "v", "n")


def entry_sets(entries):
    """``{register: tuple of values}`` over ``entries``, ``(A, X, Y, P)`` tuples, for each of
    :data:`REGISTERS` (a flag 0 or 1)."""
    out = {r: set() for r in REGISTERS}
    for a, x, y, p in entries:
        out["a"].add(a)
        out["x"].add(x)
        out["y"].add(y)
        for f, bit in FLAG_BITS.items():
            out[f].add(p >> bit & 1)
    return {r: tuple(sorted(v)) for r, v in out.items()}


def accesses(cert):
    """``{(pc, store): frozenset of addresses}`` of a certificate's accesses."""
    out = {}
    for (q, kind), at in cert.accesses.items():
        key = (q, kind == C.STORE)
        out[key] = out.get(key, frozenset()) | frozenset(at)
    return out


# pylint: disable-next=too-many-arguments
def certify(states, pc, volatile=(), values=False, *, limit=LIMIT, assumed=ASSUMED, calls=None):
    """The :class:`Facts` of entry `pc` from each of `states` (flat images, in order) as
    :func:`awhbitahl.runfacts.certify` gives them, of every call or of `calls`; of every call
    without `values`, no field of values (docs/facts.md)."""
    # pylint: disable-next=import-outside-toplevel,cyclic-import
    from awhbitahl import runfacts

    got = runfacts.certify(states, pc, volatile, limit, calls=calls)
    if calls is None and not values:
        got = dataclasses.replace(got, **{k: None for k in VALUE_FIELDS})
    return dataclasses.replace(got, assumed=tuple(assumed))


#: The fields of :class:`Facts` that hold values.
VALUE_FIELDS = (
    "slots",
    "bases",
    "state_slots",
    "state_bases",
    "cells",
    "scratch",
    "fetches",
)


def routed(
    states,
    pc,
    volatile=(),
    values=False,
    *,
    limit=LIMIT,
    max_cycles=MAX_CYCLES,
    inputs=(),
    assumed=ASSUMED,
    memo_limit=MEMO_LIMIT,
    workers=None,
    machine=None,
    entry=None,
):
    """The :class:`Facts` of entry `pc` from each of `states` (flat images, in order), each
    proven by its :func:`closure` within `memo_limit` calls (0: none), by its flow
    (:func:`flowed`) where the closure stays open past :data:`QUICK` of them, else by
    :func:`certificate`, or by its far flow where that is refused; with `values`, each state's
    record holds its cells, scratch and slots, and ``cells`` (None where a state leaves one
    open), ``scratch`` and :data:`SLOTS` join them. The distinct states are proven on up to
    `workers` threads (None: one per CPU this process may run on). A `machine` answers the
    closure's reads (docs/devices.md). With `entry`, ``((A, X, Y, P), address)``, every call
    enters `pc` with those registers by the :func:`stub` at ``address`` of each state, which no
    call may load or store (docs/facts.md#entry-registers); not with a `machine`, which gives
    its own: as the routes before :mod:`~awhbitahl.planned` gave them."""
    run = {"limit": limit, "max_cycles": max_cycles, "inputs": inputs}
    if machine is not None:
        run["machine"] = machine
    start, code = pc, b""
    if entry is not None:
        if machine is not None:
            raise ValueError("a machine gives the entry registers itself")
        regs, start = tuple(map(int, entry[0])), int(entry[1])
        code = stub(pc, regs)
        states = [entered(s, start, code) for s in states]
    todo = sorted({bytes(s) for s in states})

    def prove(state):
        return _proved(state, start, volatile, values, run, memo_limit)

    parts = {}
    for state, (acc, more, rec) in zip(todo, each(prove, todo, workers)):
        if code:
            acc, more, rec = _unstubbed(pc, range(start, start + len(code)), (acc, more, rec))
        edges = frozenset(map(tuple, more))
        one = Facts(acc, _executed(pc, edges), edges, {pc: rec["how"]}, (rec,), (acc,))
        if values:
            cells = cell_sets(one)
            one = dataclasses.replace(
                one,
                fetches=None if cells is None else {a: tuple(v) for a, v in cells.items()},
                scratch=scratch_set(one),
                **dict(zip(SLOTS, slot_sets(one))),
            )
        parts[state] = one
    images = [bytes(s) for s in states]
    facts = joined([parts[s] for s in images], images)
    hows = sorted({r["how"] for r in facts.certificates})
    facts = dataclasses.replace(
        facts,
        executed=facts.executed | {pc},
        proven={pc: "+".join(hows)},
        assumed=tuple(assumed),
        cells=facts.fetches,
        fetches=None,
    )
    if code:
        facts = dataclasses.replace(facts, entry=entry_sets([regs]))
    if machine is not None:
        got = [r.get("entry") for r in facts.certificates]
        if all(e is not None for e in got):
            entry = entry_sets(tuple(e) for es in got for e in es)
            driver = frozenset((a, s) for r in facts.certificates for a, s in r["driver"])
            facts = dataclasses.replace(facts, entry=entry, driver=driver)
    return facts


def _unstubbed(pc, span, proved):
    """``(accesses, edges, record)`` of `proved`, a state's as :func:`_proved` gives them from
    the :func:`stub` in `span`, without the stub's own instructions; raises :class:`Unproven`
    where another instruction loads or stores a byte of it."""
    acc, edges, record = proved
    acc = {k: at for k, at in acc.items() if k[0] not in span}
    hit = sorted({a for at in acc.values() for a in at if a in span})
    if hit:
        raise Unproven(f"play at ${pc:04X} accesses its entry stub at ${hit[0]:04X}")
    edges = tuple(e for e in edges if e[0] not in span)
    record = dict(record)
    for name in ("slots", "pairs"):
        if name in record:
            kept = {k: v for k, v in record[name].items() if _unslot(k)[0] not in span}
            record[name] = kept
    if "slots_open" in record:
        record["slots_open"] = [q for q in record["slots_open"] if int(q, 16) not in span]
    return acc, edges, record


def each(prove, todo, workers=None):
    """``[prove(item) for item in todo]`` on up to `workers` threads (None: one per CPU this
    process may run on); the first item to raise, in order, raises, and the native drives of
    the items after it are stopped (:class:`~awhbitahl.native.Cancel`)."""
    jobs = max(1, min(workers or len(os.sched_getaffinity(0)), len(todo)))
    out = []
    with tqdm(total=len(todo), desc="certify", unit="state") as progress:
        if jobs == 1:
            for item in todo:
                out.append(prove(item))
                progress.update()
            return out
        scope = Cancel()

        def scoped(item):
            scope.enter()
            try:
                return prove(item)
            finally:
                scope.leave()

        pool = ThreadPoolExecutor(jobs)
        try:
            for fut in [pool.submit(scoped, item) for item in todo]:
                out.append(fut.result())
                progress.update()
        except BaseException:
            scope.cancel()
            raise
        finally:
            pool.shutdown(cancel_futures=True)
    return out


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _proved(state, pc, volatile, values, run, memo_limit):
    """``(accesses, edges, record)`` of one state, as :func:`certify` proves it."""
    run = dict(run)
    machine = run.pop("machine", None)
    more = {} if machine is None else {"machine": machine}
    how = {"max_cycles": run["max_cycles"], "inputs": run["inputs"], **more}
    staged = machine is None and memo_limit > QUICK
    shut = closure(state, pc, volatile, limit=QUICK if staged else memo_limit, **how)
    if staged and shut is None:
        found, shut = _beside(
            lambda: _flowed(state, pc, volatile, values, how),
            lambda: closure(state, pc, volatile, limit=memo_limit, **how),
        )
        if found is not None:
            return found
    entry = None if shut is None or shut.entry is None else [list(e) for e in shut.entry]
    driver = None if entry is None else [[a, s] for a, s in shut.driver]
    if machine is not None and values and shut is not None and _replayed_apart(machine, shut):
        shut = None
    if shut is None and machine is not None and machine.hosted():
        raise Unproven(f"play at ${pc:04X} needs its closure on a hosted machine")
    bare = {**run, "max_cycles": cap(machine, run["max_cycles"])}
    if shut is not None:
        record = {"how": "closure", "calls": shut.calls, "ok": True, "reads": []}
        record["exact"] = exactness("determinism", shut.calls)
        if entry is not None:
            record.update(entry=entry, driver=driver)
        if values:
            record.update(_closed_values(state, pc, shut, volatile, bare["max_cycles"]))
        return shut.accesses, shut.edges, record
    ran = C.Calls(flat(state), pc, max_cycles=bare["max_cycles"])
    far = machine is None and memo_limit > QUICK
    try:
        cert, verdict = certificate(
            state, pc, volatile, TAINT, calls=ran, segments=not far, **run, **more
        )
    except Dependent:
        raise
    except Unproven as e:
        found = None
        if far:
            wide = {"far": memo_limit, "beyond": 0 if values else None}
            found = _flowed(state, pc, volatile, values, how, **wide)
        if found is not None:
            return found
        if not isinstance(e, Segmenting):
            raise
        cert, verdict = certificate(state, pc, volatile, TAINT, calls=ran, **run, **more)
    acc = accesses(cert)
    record = {
        "how": "certificate",
        "calls": int(cert.calls),
        "feed": len(cert.feed),
        "ok": bool(verdict.ok),
        "reads": sorted({tuple(map(int, r)) for r in cert.reads}),
    }
    record["exact"] = exact_of(cert)
    if entry is not None:
        record.update(entry=entry, driver=driver)
    if values:
        record.update(_valued(state, pc, cert, acc, volatile, bare, ran))
    return acc, list(map(tuple, cert.edges)), record


def exact_of(cert, played=0):
    """``exact`` (:func:`exactness`) of a verified certificate: a cover point's calls replayed
    whole, a segmented one's transitions verified, a composed one's runs verified with
    ``played`` calls replayed, sandwiched where a unit is closed."""
    form = type(cert).__name__
    if form == "Composed":
        if cert.closed:
            nodes = sum(n for (_, n), (_, lam) in zip(cert.situations, cert.orbits) if lam == 0)
            return exactness("sandwich", played, closure_states=int(nodes))
        return exactness("verified transitions", played or cert.calls)
    if form == "Segmented":
        return exactness("verified transitions", cert.calls)
    return exactness("prefix replay", cert.calls)


def _flowed(state, pc, volatile, values, how, **more):
    """``(accesses, edges, record)`` of one state by its flow (:func:`flowed`, `more` its
    ``far`` and ``beyond``), None where it has none or, with `values`, where its values are not
    had from it (:func:`_flow_values`)."""
    flow = flowed(state, pc, volatile, **how, **more)
    if flow is None:
        return None
    record = {"how": "flow", "route": flow.route, "calls": flow.calls, "ok": True, "reads": []}
    record["exact"] = exactness("taint", flow.calls)
    if values:
        got = _flow_values(state, pc, flow, volatile, how["max_cycles"], bool(more.get("far")))
        if got is None:
            return None
        record.update(got)
    return flow.accesses, flow.edges, record


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def _flow_values(state, pc, flow, volatile, max_cycles, open_=False):
    """The record entries of a state's cell values, scratch bytes and slots from its
    :class:`Flowed` `flow` (``how`` ``flow``), None where they are not had from it: a site's
    slots over the calls do not join to its accesses, or, unless `open_`, a cell is neither
    fed nor fetched only as an address and so is left open (docs/facts.md)."""
    mine = Facts(flow.accesses, _executed(pc, flow.edges), frozenset(flow.edges))
    loaded, stored, code = footprint(mine, state)
    mask = code & stored
    ran = C.Calls(flat(state), pc, max_cycles=max_cycles)
    seen = valued(state, pc, flow.calls, mask, max_cycles=max_cycles, ran=ran)
    cells, left = _cells(seen, state, mask, flow.feed)
    if left and not open_:
        return None
    at, pairs, bad = slots(
        state, pc, flow.calls, stored, max_cycles=max_cycles, ran=ran, pairs=seen
    )
    if differ(at, mine.accesses, bad):
        return None
    if flow.route.startswith("fed"):
        dead, live = scratch(state, pc, flow, mine, volatile, max_cycles=max_cycles, calls=ran)
    else:
        cand = loaded & stored
        for lo, hi in exclude(volatile):
            cand[lo:hi] = False
        dead, live = stored_first(pc, mine.edges, mine.accesses, cand, stored)
    return _record(cells, "flow", left, dead, live, (at, pairs, "flow", sorted(bad)))


def _replayed_apart(machine, shut):
    """Whether the values of `shut`, a closure on `machine`, cannot be had by replaying its
    calls on flat RAM under the cap: a call read a device or stored to a control address, or
    the machine is hosted."""
    keys = access_keys(shut.accesses)
    return bool(shut.reads) or machine.hosted() or machine.writes_controls(keys)


def song_data(facts, image):
    """bool [65536]: the bytes the loads of `facts` read, minus those its stores may write,
    minus the bytes of its instructions (:func:`footprint`'s ``code``)."""
    loaded, stored, code = footprint(facts, image)
    return loaded & ~stored & ~code


def footprint(facts, image):
    """bool [65536] ``(loaded, stored, code)``: the bytes the loads and stores of `facts`
    take and those of its instructions, each executed instruction in every form its opcode
    takes: each opcode the ``fetches`` of `facts` hold at it, where it has them, and the one
    `image` holds."""
    loaded, stored, ran = (np.zeros(0x10000, bool) for _ in range(3))
    for (_, store), at in facts.accesses.items():
        (stored if store else loaded)[list(at)] = True
    ran[list(facts.executed)] = True
    code = instruction_bytes(np.frombuffer(flat(image), np.uint8), ran)
    fetched = getattr(facts, "fetches", None) or {}
    for pc in facts.executed & fetched.keys():
        for op in fetched[pc]:
            code[[(pc + i) & 0xFFFF for i in range(length(op))]] = True
    return loaded, stored, code


#: Opcodes whose operand bytes form an address or a control transfer.
ADDRESSING = np.array([OPCODES[op][1] not in ("imm", "impl", "acc") for op in range(256)])


def _executed(pc, edges):
    """The instructions entry `pc` and `edges` ``(pc, next)`` name."""
    return frozenset({pc} | {a for a, _ in edges} | {b for _, b in edges})


def _closed_values(state, pc, shut, volatile, max_cycles):
    """The record entries of a state's cell values, scratch bytes and slots over the calls of
    its :class:`Closed` `shut` (``how`` ``closure``), which hold every call's."""
    mine = Facts(shut.accesses, _executed(pc, shut.edges))
    _, stored, code = footprint(mine, state)
    mask = code & stored
    ran = C.Calls(flat(state), pc, max_cycles=max_cycles)
    seen = valued(state, pc, shut.calls, mask, max_cycles=max_cycles, ran=ran)
    got = _cells(seen, state, mask, ())[0]
    dead, live = scratch(state, pc, shut, mine, volatile, max_cycles=max_cycles, calls=ran)
    at, pairs, bad = slots(
        state, pc, shut.calls, stored, max_cycles=max_cycles, ran=ran, pairs=seen
    )
    left = differ(at, mine.accesses, bad)
    at, pairs = ({q: v for q, v in d.items() if q[0] not in left} for d in (at, pairs))
    return _record(got, "closure", [], dead, live, (at, pairs, "closure", sorted(left | set(bad))))


def _record(cells, how, left, dead, live, placed):
    """A state's record entries of its `cells` (``{addr: values}``, `how` proven, `left` open),
    scratch bytes `dead` and `live`, and `placed` ``(slots, pairs, how, open)``."""
    at, pairs, by, open_ = placed
    return {
        "slots": {_slot(q): sorted(v) for q, v in at.items()},
        "pairs": {_slot(q): sorted(map(list, v)) for q, v in pairs.items()},
        "slots_by": by,
        "slots_open": [f"{q:04x}" for q in open_],
        "cells": {f"{a:04x}": v for a, v in cells.items()},
        "cells_by": how,
        "cells_open": [f"{a:04x}" for a in left],
        "scratch": [f"{a:04x}" for a in dead],
        "live": [f"{a:04x}" for a in live],
    }


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _valued(state, pc, cert, acc, volatile, run, ran=None):
    """The record entries of a state's cell values, scratch bytes and slots, its accesses
    `acc`, `run` the keywords of :func:`certify` the replays take, `ran` the calls' census."""
    mine = Facts(acc, _executed(pc, cert.edges))
    passes = Passes(state, pc, cert, mine, **run, calls=ran)
    placed = slot_values(state, pc, cert, mine, **run, calls=ran, passes=passes)
    got, how, left = cell_values(state, pc, cert, mine, **run, passes=passes)
    dead, live = scratch(state, pc, cert, mine, volatile, max_cycles=run["max_cycles"], calls=ran)
    return _record(got, how, left, dead, live, placed)


class Passes:
    """The passes the value stages of a certificate share: :func:`valued` passes, one per
    number of calls where one observes what each stage asks of it, and the closure of its
    calls (:func:`_closed`), each run when first asked. The first pass over the certificate's
    calls runs the census of `calls` (a :class:`~.components.Calls` yet to run) along, and
    notes the values the bytes :meth:`stored` asks for hold."""

    # pylint: disable-next=too-many-arguments
    def __init__(
        self,
        image,
        pc,
        cert,
        facts,
        *,
        limit=LIMIT,
        max_cycles=MAX_CYCLES,
        inputs=(),
        calls=None,
    ):
        _, stored, code = footprint(facts, image)
        self.image, self.pc, self.cert, self.mask = image, pc, cert, code & stored
        self.run = {"limit": limit, "max_cycles": max_cycles, "inputs": inputs}
        self.got, self.shut, self.ran, self.store = {}, [], calls, None

    def valued(self, calls, cells=True, pairs=True):
        """A :class:`~awhbitahl.native.Valued` of the first `calls` calls with the
        fetches of the cells (where `cells`) and the pairs (where `pairs`)."""
        for (n, c, p), got in self.got.items():
            if n == calls and c >= cells and p >= pairs:
                return got
        mask = self.mask if cells else np.zeros(0x10000, bool)
        cycles = self.run["max_cycles"]
        first = calls == int(self.cert.calls) and not any(n == calls for n, _, _ in self.got)
        store = self.store if first else None
        got = valued(
            self.image,
            self.pc,
            calls,
            mask,
            max_cycles=cycles,
            pairs=pairs,
            ran=self.ran if first else None,
            stored=store,
        )
        self.got[(calls, cells, pairs)] = got
        return got

    def stored(self, mask):
        """:func:`stored_values` of bool `mask` over the certificate's calls, observed in the
        first pass over them where it has yet to run."""
        calls = int(self.cert.calls)
        if not any(n == calls for n, _, _ in self.got):
            self.store = mask
            return _stored_of(self.valued(calls).stored())
        cycles = self.run["max_cycles"]
        return stored_values(self.image, self.pc, calls, mask, max_cycles=cycles, ran=self.ran)

    def open_cells(self):
        """Whether the certificate's calls leave a cell open (:func:`cell_values`)."""
        got = self.valued(int(self.cert.calls))
        return bool(_cells(got, self.image, self.mask, self.cert.feed)[1])

    def closed(self):
        """:func:`_closed` of the certificate's calls."""
        if not self.shut:
            self.shut.append(_closed(self.image, self.cert, self.run["limit"], self.run["inputs"]))
        return self.shut[0]


#: Index masks by opcode: zero-page indexed modes wrap in the page.
WRAP = np.array([0xFF if OPCODES[op][1] in ("zpx", "zpy") else 0xFFFF for op in range(256)])
#: Opcodes of the ``(zp,X)`` mode: their pair is the pointer's address and the pointer.
POINTS_X = np.array([OPCODES[op][1] == "indx" for op in range(256)])


# pylint: disable-next=too-many-arguments
def slots(image, pc, calls, stored, *, max_cycles=MAX_CYCLES, ran=None, pairs=None):
    """``(slots, pairs, open)`` over `calls` calls of entry `pc` from the flat `image`:
    ``{(pc, store, i): addresses}`` by each access's place in its instruction (each class's
    first call run once, `ran` as :func:`classes`), ``{(pc, store, i): {(base, index)}}`` of
    the indexed and indirect data accesses (from `pairs`, a :func:`valued` of the calls, where
    given), and the instructions whose accesses no fixed count splits (opcode bytes `stored`
    may write)."""
    if pairs is None:
        pairs = valued(image, pc, calls, np.zeros(0x10000, bool), max_cycles=max_cycles)
    cen, n = classes(image, pc, calls, max_cycles, ran)
    _, k, b, bad = C.machine(flat(image)).slot_calls(
        pc, 0, max_cycles, n, flat(image), *SLOT_TABLES, census=cen
    )
    keys, bad = [np.frombuffer(k, np.uint64).astype(np.int64)], set(bad)
    b2, wrong = pairs.pairs()
    pairs = [np.frombuffer(b, np.uint64).astype(np.int64)]
    pairs.append(np.frombuffer(b2, np.uint64).astype(np.int64))
    bad.update(wrong)
    ran = np.unique(np.concatenate(keys)) >> 36
    bad |= {int(q) for q in ran if stored[q]}
    return _decoded(keys, bad, _address), _decoded(pairs, bad, _pair), sorted(bad)


#: The per-opcode tables :meth:`~awhbitahl.native.MPU.slot_calls` places
#: accesses by.
SLOT_TABLES = (
    N_ACC.astype(np.uint8).tobytes(),
    INDEXES.astype(np.uint8).tobytes(),
    WRAP.tolist(),
    POINTS_X.astype(np.uint8).tobytes(),
)


def _replayed(run, calls, desc):
    """``run(n)`` over `calls` calls in chunks of at most :data:`~.components.CHUNK`, with a
    progress bar named `desc`."""
    with tqdm(total=calls, desc=desc, unit="call", leave=False, mininterval=1) as progress:
        done = 0
        while done < calls:
            n = min(C.CHUNK, calls - done)
            run(n)
            done += n
            progress.update(n)


def _address(k):
    """The address of a slot key."""
    return int(k & 0xFFFF)


def _pair(k):
    """``(base, index)`` of a pair key."""
    return int(k >> 16 & 0xFFFF), int(k & 0xFFFF)


def _decoded(keys, bad, value):
    """``{(pc, store, i): frozenset of value(key)}`` of encoded keys, `bad` instructions
    left out."""
    out = {}
    for k in np.unique(np.concatenate(keys)) if keys else ():
        q = (int(k >> 36), bool(k >> 35 & 1), int(k >> 32 & 7))
        if q[0] not in bad:
            out.setdefault(q, set()).add(value(k))
    return {q: frozenset(v) for q, v in sorted(out.items())}


def _closed(image, cert, limit, inputs):
    """The :func:`~awhbitahl.certificate.closure` of `cert`'s calls from `image`, None
    where it does not close within `limit` calls on the certificate's accesses and edges."""
    shut = V.closure(flat(image), cert, limit, inputs=inputs)
    return shut if shut.end == "closed" and not shut.accesses and not shut.edges else None


# pylint: disable-next=too-many-arguments
def slot_values(
    image,
    pc,
    cert,
    facts,
    *,
    limit=LIMIT,
    max_cycles=MAX_CYCLES,
    inputs=(),
    calls=None,
    passes=None,
):
    """``(slots, pairs, how, open)``: :func:`slots` over the certificate's calls where their
    addresses per site are the certified ones (``how`` ``certificate``), else over the
    closure's calls to the state's repeat (``closure``); the instructions left open. `calls`
    as :func:`classes` takes them; `passes`, :class:`Passes` shared with :func:`cell_values`."""
    stored = footprint(facts, image)[1]
    if calls is None:
        calls = C.Calls(flat(image), pc, max_cycles=max_cycles)
    if passes is None:
        passes = Passes(image, pc, cert, facts, limit=limit, max_cycles=max_cycles, inputs=inputs)
    n = int(cert.calls)
    got = slots(image, pc, n, stored, max_cycles=max_cycles, ran=calls, pairs=passes.valued(n))
    left = differ(got[0], facts.accesses, got[2])
    if not left:
        return (*got[:2], "certificate", got[2])
    shut = passes.closed()
    if shut is not None:
        n = int(shut.calls)
        seen = passes.valued(n, cells=passes.open_cells())
        more = slots(image, pc, n, stored, max_cycles=max_cycles, ran=calls, pairs=seen)
        if not differ(more[0], facts.accesses, more[2]):
            return (*more[:2], "closure", more[2])
    kept = [{q: v for q, v in d.items() if q[0] not in left} for d in got[:2]]
    return (*kept, "certificate", sorted(left | set(got[2])))


def differ(got, known, bad):
    """The instructions but `bad` whose slots `got` do not join to their accesses `known`
    (``{(pc, store): addresses}``)."""
    seen = {}
    for (q, st, _), at in got.items():
        seen[(q, st)] = seen.get((q, st), frozenset()) | at
    return {q for (q, st), at in known.items() if q not in bad and seen.get((q, st)) != at}


def _slot(q):
    """The record key ``pc:store:i`` of slot ``(pc, store, i)``."""
    return f"{q[0]:04x}:{int(q[1])}:{q[2]}"


def _unslot(k):
    """Slot ``(pc, store, i)`` of record key ``pc:store:i``."""
    q, st, i = k.split(":")
    return int(q, 16), st == "1", int(i)


def slot_sets(facts):
    """``(slots, bases, state_slots, state_bases)`` of `facts` (certified with values):
    ``{(pc, store, i): frozenset}`` of addresses and of ``(base, index)`` over every start
    state, then per state its own; instructions any state leaves open are left out of all."""
    recs = facts.certificates
    shut = {int(q, 16) for r in recs for q in r.get("slots_open", ())}

    def kept(rec, name, value):
        return {
            _unslot(k): frozenset(map(value, v))
            for k, v in rec.get(name, {}).items()
            if int(k.split(":")[0], 16) not in shut
        }

    at = tuple(kept(r, "slots", int) for r in recs)
    per = tuple(kept(r, "pairs", tuple) for r in recs)
    return reduce(merge, at, {}), reduce(merge, per, {}), at, per


def scratch_set(facts):
    """frozenset of the bytes dead at entry in every call from every start state of `facts`
    (certified with values): stored and loaded, never loaded before a store in one call."""
    dead, live = set(), set()
    for rec in facts.certificates:
        dead.update(int(a, 16) for a in rec.get("scratch", ()))
        live.update(int(a, 16) for a in rec.get("live", ()))
    return frozenset(dead - live)


# pylint: disable-next=too-many-arguments,too-many-locals
def scratch(image, pc, cert, facts, volatile=(), *, max_cycles=MAX_CYCLES, calls=None):
    """``(dead, live)`` ascending: of the bytes `facts` both loads and stores (the stack page
    and `volatile` aside), those no call of `cert`'s from `image` loads before storing, and
    those some call does; each class's first call run once (`calls`, as :func:`classes`)."""
    loaded, stored, _ = footprint(facts, image)
    cand = loaded & stored
    for lo, hi in exclude(volatile):
        cand[lo:hi] = False
    early = np.zeros(0x10000, bool)
    first = loaded_first(image, pc, int(cert.calls), max_cycles=max_cycles, calls=calls)
    early[first] = True
    return np.flatnonzero(cand & ~early).tolist(), np.flatnonzero(cand & early).tolist()


def loaded_first(image, pc, n, *, max_cycles=MAX_CYCLES, calls=None):
    """The bytes, ascending, some one of `n` calls of entry `pc` from the flat `image` loads
    before it stores them; each class's first call run once (`calls`, as :func:`classes`)."""
    cen, k = classes(image, pc, n, max_cycles, calls)
    _, acc, counts = C.machine(flat(image)).class_accesses(cen, pc, 0, max_cycles, k)
    acc = acc.astype(np.int64)
    addr = acc & 0xFFFF
    call = np.repeat(np.arange(len(counts), dtype=np.int64), counts.astype(np.int64))
    _, first = np.unique(call << 16 | addr, return_index=True)
    return np.unique(addr[first][(acc[first] >> 16 & 1) == 0]).tolist()


def classes(image, pc, n, max_cycles=MAX_CYCLES, calls=None):
    """``(census, classes)`` of :func:`census` over `n` calls of entry `pc` from the flat
    `image` (`calls` a :class:`~.components.Calls` of them to run on, None for a new one);
    raises :class:`Unproven` where a call does not return."""
    if calls is None:
        calls = C.Calls(flat(image), pc, max_cycles=max_cycles)
    cen, k = census(calls, n)
    if cen is None:
        raise Unproven(f"play at ${pc:04X}: a call of {n} does not return")
    return cen, k


def cell_sets(facts):
    """``{addr: sorted values}`` of the cells over every start state of `facts` (certified
    with values), None where a state's record has none or leaves a cell open."""
    out = {}
    for rec in facts.certificates:
        if "cells" not in rec or rec["cells_open"]:
            return None
        for a, v in rec["cells"].items():
            out.setdefault(int(a, 16), set()).update(v)
    return {a: sorted(v) for a, v in sorted(out.items())}


def fetches(image, pc, calls, mask, *, max_cycles=MAX_CYCLES):
    """``(addr, value, operand)`` arrays: each fetch, over `calls` calls of entry `pc` from the
    flat `image`, of a byte of bool `mask` as an executed instruction's opcode or operand,
    the value it held then, and whether it formed an address or transfer."""
    m = C.machine(flat(image))
    cells = np.asarray(mask, np.uint8).tobytes()
    held = [flat(image)]
    out = ([], [], [])

    def run(n):
        stop, a, v, o, held[0] = m.fetch_calls(pc, 0, max_cycles, n, cells, held[0], *FETCH_TABLES)
        if a:
            out[0].append(np.frombuffer(a, np.uint16).astype(np.int64))
            out[1].append(np.frombuffer(v, np.uint8).copy())
            out[2].append(np.frombuffer(o, np.uint8).astype(bool))
        return stop

    _replayed(run, calls, "fetches")
    return tuple(np.concatenate(x) if x else np.zeros(0, np.int64) for x in out)


#: The per-opcode tables :meth:`~awhbitahl.native.MPU.fetch_calls` reads
#: operand bytes by: instruction length and whether they form an address or transfer.
FETCH_TABLES = (LEN.astype(np.uint8).tobytes(), ADDRESSING.astype(np.uint8).tobytes())


# pylint: disable-next=too-many-arguments
def cell_values(
    image, pc, cert, facts, *, limit=LIMIT, max_cycles=MAX_CYCLES, inputs=(), passes=None
):
    """``(values, how, unproven)`` of the cells of `facts` in `image`, its run instructions'
    bytes its stores may write: ``{addr: sorted values}`` held when fetched, start value
    included; ``how`` the run proving them (``certificate``, ``closure``); those left open.
    `passes`, :class:`Passes` shared with :func:`slot_values`."""
    if passes is None:
        passes = Passes(image, pc, cert, facts, limit=limit, max_cycles=max_cycles, inputs=inputs)
    mask = passes.mask
    values, open_ = _cells(passes.valued(int(cert.calls)), image, mask, cert.feed)
    values = {a: list(v) for a, v in widened(values, getattr(cert, "masks", ())).items()}
    if not open_:
        return values, "certificate", []
    shut = passes.closed()
    if shut is None:
        return values, "certificate", open_
    values, _ = _cells(passes.valued(int(shut.calls), pairs=False), image, mask, ())
    return values, "closure", []


# pylint: disable-next=too-many-arguments
def valued(image, pc, calls, mask, *, max_cycles=MAX_CYCLES, ran=None, pairs=True, stored=None):
    """The :class:`~awhbitahl.native.Valued` of one pass over `calls` calls of entry
    `pc` from the flat `image`: the fetches of the cells of bool `mask`, with `pairs` every
    call's pairs and, where given, the values the bytes of bool `stored` hold
    (:func:`stored_values`); `ran`, a :class:`~.components.Calls` of the entry yet to run, has
    its census run along."""
    space = flat(image)
    cells = np.asarray(mask, np.uint8).tobytes()
    got = Valued(cells, space, *FETCH_TABLES, space, *SLOT_TABLES, pairs)
    if stored is not None:
        got.store(np.asarray(stored, np.uint8).tobytes(), space)
    _pass(
        space,
        calls,
        ran,
        max_cycles,
        "values",
        lambda m, n, cen: m.value_calls(got, pc, 0, max_cycles, n, cen),
    )
    return got


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _pass(space, calls, ran, max_cycles, desc, run):
    """``run(machine, n, census)`` over `calls` calls from the flat image: on `ran`'s machine
    with its census run along where `ran` is a :class:`~.components.Calls` yet to run plainly
    (a call that does not return then fails it), else on a machine of its own without one."""
    plain = {"acc": 0, "max_cycles": max_cycles, "remap": None}
    if ran is None or ran.calls or ran.failed is not None or ran.kw != plain:
        m = C.machine(space)
        _replayed(lambda n: run(m, n, None), calls, desc)
        return
    try:
        C.drive(lambda n: run(ran.machine, n, ran.census), calls, desc)
    except RuntimeError as e:
        ran.failed = e


# pylint: disable-next=too-many-arguments
def stored_values(image, pc, calls, mask, *, max_cycles=MAX_CYCLES, ran=None):
    """``{addr: values}`` ascending: each byte of bool `mask` with the value it holds in the
    flat `image` and every value a write of `calls` calls of entry `pc` from it stores there,
    observed in one native pass (:class:`~awhbitahl.native.Stored`); `ran`, a
    :class:`~.components.Calls` of the entry yet to run, has its census run along."""
    space = flat(image)
    got = Stored(np.asarray(mask, np.uint8).tobytes(), space)
    _pass(
        space,
        calls,
        ran,
        max_cycles,
        "stored",
        lambda m, n, cen: m.stored_calls(got, pc, 0, max_cycles, n, cen),
    )
    return _stored_of(got.values())


def _stored_of(got):
    """``{addr: values}`` of the ``(cells, values)`` of a native ``Stored``."""
    cells, bits = got
    bits = bitsets(bits)
    return {
        a: tuple(np.flatnonzero(b).tolist())
        for a, b in zip(np.frombuffer(cells, np.uint16).tolist(), bits)
    }


# pylint: disable-next=too-many-arguments
def data_values(
    image, pc, cert, facts, volatile=(), *, max_cycles=MAX_CYCLES, calls=None, passes=None
):
    """``(values, open)``: of the bytes the stores of `facts` take, the stack page, `volatile`
    and the bytes of its run instructions in `image` no load of it reads aside, those in
    `cert`'s feed with every value they hold over its calls (:func:`stored_values`, `calls`
    its `ran`; in the first pass of `passes`, a :class:`Passes`, where given), and the others
    ascending."""
    loaded, data, code = footprint(facts, image)
    data &= ~code | loaded
    for lo, hi in exclude(volatile):
        data[lo:hi] = False
    feed = np.zeros(0x10000, bool)
    feed[[f for f in cert.feed if f < 0x10000]] = True
    if passes is None:
        values = stored_values(
            image, pc, int(cert.calls), data & feed, max_cycles=max_cycles, ran=calls
        )
    else:
        values = passes.stored(data & feed)
    return widened(values, getattr(cert, "masks", ())), np.flatnonzero(data & ~feed).tolist()


def widened(values, masks):
    """``values`` (``{addr: values}``) with each of ``masks``' locations (``(loc, mask)``,
    only the bits of ``mask`` certified) holding every byte that agrees with one of its values
    on those bits: the calls bound no other bit."""
    out = dict(values)
    for loc, mask in masks:
        if loc in out:
            seen = {v & mask for v in out[loc]}
            out[loc] = tuple(v for v in range(256) if v & mask in seen)
    return out


def _cells(got, image, mask, feed):
    """``(values, open)`` of the cells of bool `mask` from :func:`valued` `got`: each cell's
    values, start value included, and those a certificate of `feed` leaves unbounded (outside
    the feed, fetched other than as an address)."""
    cells, bits, fetched, other = got.cells()
    cells = np.frombuffer(cells, np.uint16).tolist()
    bits = bitsets(bits)
    start = np.frombuffer(flat(image), np.uint8)
    fed = {f for f in feed if f < 0x10000}
    values, open_ = {}, []
    for i, addr in enumerate(cells):
        values[addr] = sorted({int(start[addr]), *np.flatnonzero(bits[i]).tolist()})
        if addr not in fed and not (fetched[i] and not other[i]):
            open_.append(addr)
    return values, open_
