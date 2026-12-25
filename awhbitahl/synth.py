# pylint: disable=too-many-lines
"""Synthetic run facts: the branch sides the song set leaves unrun, taken from certified calls'
entries with only the bits each side needs changed, each accepted call certified.
Every frontier side ends closed, unreachable, needing a byte no state reads, or open
(docs/synth.md)."""

import dataclasses
import hashlib
import time
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
from cloudchaymber import frontier as FR
from cloudchaymber import masks
from cloudchaymber.isa import (
    MODE_LEN,
    OPCODES,
    STATUS_BITS,
    STORE_MNEMONICS,
    is_rmw,
    is_store,
)
from jennings.memory import NativeMemory
from tqdm import tqdm

from awhbitahl import banked
from awhbitahl import components as C
from awhbitahl import facts as F
from awhbitahl import planned as P
from awhbitahl import runfacts as R
from awhbitahl import synthconstant as K
from awhbitahl import synthexplain
from awhbitahl import synthmemo as M
from awhbitahl.facts import MAX_CYCLES, Facts, Unproven, footprint, kept_scratch, merge
from awhbitahl.layout import NO_DATA, ROOT_REGS, TAINT_REGS, access_fields, bitsets, flat
from awhbitahl.native import REG, Learner, Valued, mpu_of
from awhbitahl.synthcopies import Closing, copy_of, mapped
from awhbitahl.synthdomain import (
    Domain,
    accesses_of,
    base_key,
    dispatched,
    domain,
    memory,
    proof_args,
    selected,
)
from awhbitahl.synthexplain import GROUPS, Evidence

__all__ = [
    "ASSUMED",
    "OUTCOMES",
    "Run",
    "Side",
    "Synthesized",
    "certify_call",
    "explain",
    "join",
    "report",
    "synth",
]

#: The ways a frontier side ends.
OUTCOMES = ("closed", "unreachable", "unread", "open")
#: What a synthetic fact rests on, beside the certificate of its state's orbit.
ASSUMED = R.ASSUMED + (
    "a synthetic state is a certified call's entry with only bits the side needs changed, "
    "each within the values its kind of byte may hold",
)
#: Per register location of the taint that a state may change, ``(register, bit of P)``.
REGISTERS = TAINT_REGS
TIERS = 6
#: The tiers whose changes are to what decides the side's way: a situation repeats another's.
DECIDING = (1, 2, 3)
#: The most selector bytes in a row the selector tier sets.
SELECTS = 3
#: The most candidates refused for their reads a side keeps for the argument tier, and the
#: most indexes per misread it tries.
ARGUMENTS = 32
INDEXES = 8
#: The most calls the argument tier runs per side searching a byte's values, and the most
#: bytes the call loaded before a misread it searches besides those a candidate changed.
SEARCHES = 2048
NEAR = 4
#: The modes whose operand alone names the byte accessed, with their instructions' sizes.
_DIRECT = {"zp": 2, "abs": 3}
#: Per opcode, whether its operand names the address it accesses.
_NAMED = np.array([OPCODES[o][1] in _DIRECT if o in OPCODES else False for o in range(256)])
#: The phases :func:`synth` times.
PHASES = ("need", "situations", "candidates", "runs", "certification", "frontier")
_READS = "reads outside the song set"
_MISSES = "does not take the side"
_STORES = "stores outside play's stores and objects"
_CYCLES = "does not return within the cycle budget"
#: The mnemonics that end straight-line code besides the branches.
_ENDS = frozenset(("BRK", "JAM", "JMP", "JSR", "RTI", "RTS"))


class Side(NamedTuple):
    """A frontier side and how it ends: ``outcome`` one of :data:`OUTCOMES`, ``why`` its
    reason, ``tried`` the counts of what was tried and ``time`` its seconds per phase."""

    branch: int
    target: int
    outcome: str
    why: str
    tried: dict
    time: dict


class Run(NamedTuple):
    """An accepted run taking ``side`` from the entry of call class ``call`` of start state
    ``source`` (a song state's label or ``("synthetic", k)``), registers ``regs`` ``(x, y,
    p)``, ``changed`` ``((loc, mask, value), ...)``; ``state`` the image certified from;
    ``facts`` the :class:`~awhbitahl.facts.Facts` of its certified call, ``round`` the round
    of synth's rounds that accepted it, ``kinds`` the domain's kind
    (:meth:`~awhbitahl.synthdomain.Domain.kind`) of each ``changed`` location then, and
    ``admitted`` its stores ``(pc, address)`` at code no certified call runs (:func:`_free`),
    ``overreads`` its loads ``(pc, base, address)`` past the song set's reads at their bases."""

    side: tuple
    source: object
    call: int
    regs: tuple
    changed: tuple
    state: bytes
    facts: object = None
    round: int = 0
    kinds: tuple = ()
    admitted: tuple = ()
    overreads: tuple = ()


class Synthesized(NamedTuple):
    """:func:`synth`'s result: ``facts`` what the accepted states' certified calls give,
    ``sides`` a :class:`Side` per frontier side, ``runs`` the accepted :class:`Run`,
    ``rounds`` the frontiers tried, ``song`` the song set's facts, ``time`` the seconds
    spent per phase (:data:`PHASES`), ``volatile`` the ranges synth took as volatile and
    ``evidence`` what :func:`explain` reads (:class:`~awhbitahl.synthexplain.Evidence`)."""

    facts: Facts
    sides: tuple
    runs: tuple
    rounds: int
    song: Facts
    time: dict
    volatile: tuple = ()
    evidence: Evidence = None

    def provenance(self, kind, element):
        """``"song"`` where the song facts hold ``element`` of ``kind``, ``"synthetic"``
        where only the synthetic ones do, else None. ``executed`` and ``edges`` take the
        item; ``accesses``, ``slots`` and ``bases`` take ``(key, item)``."""
        for name, facts in (("song", self.song), ("synthetic", self.facts)):
            if kind in ("executed", "edges"):
                if element in getattr(facts, kind):
                    return name
            elif element[1] in getattr(facts, kind).get(element[0], ()):
                return name
        return None


def _machine(mem, regs):
    m = mpu_of(NativeMemory(mem))
    m.mpu.x, m.mpu.y, m.mpu.p = regs
    return m


def _run(mem, regs, pc):
    """``(pcs, log, returned)`` of one call of ``pc`` from ``mem`` and ``regs``."""
    m = _machine(mem, regs)
    trace, log = m.run_to_rts_accesses(pc, 0, MAX_CYCLES)
    return np.asarray(trace.pc, np.int64), np.asarray(log, np.int64), m.pc == 2


def _way(mem, regs, pc, known=frozenset()):
    """``(edges, returned)`` of one call of ``pc`` from ``mem`` and ``regs``, as :func:`_run`
    runs it: the ``pc << 16 | next`` of its consecutive instructions that are not in ``known``,
    ascending, and whether it returned. A call whose state repeats is not run to its budget."""
    m = _machine(mem, regs)
    edges = np.frombuffer(m.call_edges(pc, 0, MAX_CYCLES)[1], np.uint64).tolist()
    return tuple(e for e in edges if e not in known), m.pc == 2


def _based(mem, regs, pc):
    """``(pc, store, addr, base)`` per data access of one call of ``pc`` from ``mem`` and
    ``regs``: ``base`` an indexed mode's operand, ``(zp),Y``'s pointer word, else ``addr``."""
    _, log, bases = _machine(mem, regs).run_to_rts_accesses(pc, 0, MAX_CYCLES, bases=True)
    at, store, ea = access_fields(np.asarray(log, np.int64))
    return at, store, ea, np.asarray(bases, np.int64)


def _taint(mem, regs, pc, variable):
    """``{branch: {loc: bits}}``: the entry bits of the ``variable`` bytes and the registers
    each branch's way depends on in the call from ``mem`` and ``regs``, by data and address."""
    learner = Learner({}, list(variable) + [C.STACK], bits=True)
    _machine(mem, regs).learn(learner, pc, 0, MAX_CYCLES, 1)
    sites = np.frombuffer(learner.learned()["bit_sites"], np.uint64).astype(np.int64)
    sites = sites[sites >> 26 & 3 == 2]
    out = {}
    for b, loc, bits in zip(
        (sites >> 28).tolist(), (sites >> 8 & 0x3FFFF).tolist(), (sites & 0xFF).tolist()
    ):
        mine = out.setdefault(b, {})
        mine[loc] = mine.get(loc, 0) | bits
    return out


def certify_call(state, pc, volatile, regs=(0, 0, 0)):  # pylint: disable=too-many-locals
    """The :class:`~awhbitahl.facts.Facts` of one call of entry ``pc`` with ``A = 0`` from
    ``state`` and ``regs`` ``(x, y, p)``, its certificate the call run again and seen alike;
    :class:`~awhbitahl.facts.Unproven` where it does not return, loads a volatile byte or differs.
    """
    image = flat(state)
    pcs, log, returned = _run(image, regs, pc)
    if not returned:
        raise Unproven(f"entry ${pc:04X} does not return within {MAX_CYCLES} cycles")
    again, twice, _ = _run(image, regs, pc)
    if not (np.array_equal(pcs, again) and np.array_equal(log, twice)):
        raise Unproven(f"entry ${pc:04X}: the call run again differs")
    at, store, ea = log >> 17, log >> 16 & 1, log & 0xFFFF
    vol = masks.mask(volatile)
    loads = ea[(store == 0) & vol[ea]]
    if loads.size:
        raise Unproven(f"entry ${pc:04X} loads a volatile address ${int(loads[0]):04X}")
    acc = {}
    for q, w, a in set(zip(at.tolist(), store.astype(bool).tolist(), ea.tolist())):
        acc.setdefault((q, w), set()).add(a)
    acc = {k: frozenset(v) for k, v in sorted(acc.items())}
    edges = frozenset(zip(pcs[:-1].tolist(), pcs[1:].tolist()))
    _, wrote, code = footprint(Facts(acc, frozenset(pcs.tolist())), image)
    keep = ~vol
    keep[C.STACK.start : C.STACK.stop] = False
    fetched, cells, pairs = _valued(image, regs, pc, code & wrote, wrote & ~code & keep)
    k, more = _slot_keys(image, regs, pc)
    bad = {int(q) for q in np.unique(k >> 36) if code[q] and wrote[q]}
    slots = F._decoded([k], bad, F._address)  # pylint: disable=protected-access
    bases = F._decoded([pairs, more], bad, F._pair)  # pylint: disable=protected-access
    first = {}
    for w, a in zip(store.tolist(), ea.tolist()):
        first.setdefault(a, w)
    loaded = {a for a, w in zip(ea.tolist(), store.tolist()) if not w}
    record = {
        "how": "call",
        "state": hashlib.sha256(image + bytes(regs)).hexdigest(),
        "regs": list(regs),
        "calls": 1,
        "ok": True,
        "accesses": int(sum(len(v) for v in acc.values())),
        "edges": len(edges),
    }
    return Facts(
        accesses=acc,
        executed=frozenset(pcs.tolist()) | {pc},
        edges=edges,
        proven={pc: "call"},
        certificates=(record,),
        states=(acc,),
        assumed=R.ASSUMED,
        slots=slots,
        bases=bases,
        state_slots=(slots,),
        state_bases=(bases,),
        cells=cells,
        scratch=frozenset(a for a, w in first.items() if w and a in loaded and keep[a]),
        fetches=fetched,
    )


def _valued(image, regs, pc, code, data):
    """``(fetches, cells, pairs)`` of the call: each byte of bool ``code`` it fetches with the
    values it held then and in ``image``, each byte of bool ``data`` with its start value and
    every value the call stores, and the call's pair keys."""
    got = Valued(
        np.asarray(code, np.uint8).tobytes(), image, *F.FETCH_TABLES, image, *F.SLOT_TABLES, True
    )
    got.store(np.asarray(data, np.uint8).tobytes(), image)
    _machine(image, regs).value_calls(got, pc, 0, MAX_CYCLES, 1)
    addrs, raw, seen, _ = got.cells()
    addrs = np.frombuffer(addrs, np.uint16).tolist()
    rows = bitsets(raw) if addrs else np.zeros((0, 256), bool)
    fetched = {
        a: tuple(sorted(set(np.flatnonzero(r).tolist()) | {image[a]}))
        for a, r, s in zip(addrs, rows, seen)
        if s
    }
    cells = {
        a: tuple(v)
        for a, v in F._stored_of(got.stored()).items()  # pylint: disable=protected-access
    }
    return fetched, cells, np.frombuffer(got.pairs()[0], np.uint64).astype(np.int64)


def _slot_keys(image, regs, pc):
    """``(slots, pairs)``: the keys of the call's data accesses and pairs, as
    :data:`awhbitahl.facts.SLOT_TABLES` place them."""
    _, keys, pairs, _ = _machine(image, regs).slot_calls(
        pc, 0, MAX_CYCLES, 1, image, *F.SLOT_TABLES
    )
    return tuple(np.frombuffer(b, np.uint64).astype(np.int64) for b in (keys, pairs))


def _takes(pcs, branch, target):
    hit = np.flatnonzero(pcs[:-1] == branch)
    return bool(hit.size) and bool((pcs[hit + 1] == target).any())


class _Clock:
    """Seconds spent per phase (:data:`PHASES`), in all and per side."""

    def __init__(self):
        self.total = dict.fromkeys(PHASES, 0.0)

    @contextmanager
    def __call__(self, phase, side=None):
        start = time.perf_counter()
        try:
            yield
        finally:
            took = time.perf_counter() - start
            self.total[phase] += took
            if side is not None:
                side[phase] = side.get(phase, 0.0) + took


def _paged(counts):
    """``(starts, ends)`` of a log of calls' accesses, ``counts`` per call."""
    counts = np.asarray(counts, np.int64)
    ends = np.cumsum(counts)
    return ends - counts, ends


def _fields(log):
    """``(pc, store, addr)`` of an access log (:func:`~awhbitahl.layout.access_key`), as
    uint16, bool and uint16, taken from its little-endian 16-bit words."""
    words = np.ascontiguousarray(log).view(np.uint16).reshape(-1, 4)
    pcs = words[:, 1] >> 1
    pcs |= words[:, 2] << 15
    return pcs, (words[:, 1] & 1).astype(bool), words[:, 0].copy()


def _traced(m, pc):
    """``(pcs, log)``: the instruction trace and access log of one call of ``pc`` on ``m``."""
    trace, log = m.run_to_rts_accesses(pc, 0, MAX_CYCLES)
    return trace.pc, log


def _owners(ends, at):
    """The classes, ascending, holding positions ``at`` of a log paged at ``ends``."""
    return np.unique(np.searchsorted(ends, at, side="right")).tolist()


class _Log:
    """Calls' accesses as uint16 pc, bool store and uint16 addr arrays, paged by call, with
    each call's distinct instructions; gathered call by call, joined in blocks, then kind by
    kind."""

    BLOCK = 4096
    KINDS = (np.uint16, bool, np.uint16, np.uint16)

    def __init__(self):
        self.calls, self.blocks, self.counts = [], tuple([] for _ in self.KINDS), ([], [])

    def add(self, trace, log):
        """Add one call's instruction ``trace`` and access ``log``."""
        pcs, store, addr = _fields(np.asarray(log))
        ran = np.unique(np.asarray(trace)).astype(np.uint16, copy=False)
        self.calls.append((pcs, store, addr, ran))
        self.counts[0].append(pcs.size)
        self.counts[1].append(ran.size)
        if len(self.calls) == self.BLOCK:
            self._block()

    def _block(self):
        for k, parts in enumerate(self.blocks):
            if self.calls:
                parts.append(np.concatenate([c[k] for c in self.calls]))
        self.calls = []

    def done(self):
        """``(pcs, store, addr, starts, ends, traced)``: the calls' accesses as fields, where
        each call's start and end, and ``(instructions, ends)`` of their traces."""
        self._block()
        pcs, store, addr, ran = (self._joined(k) for k in range(len(self.KINDS)))
        return pcs, store, addr, *_paged(self.counts[0]), (ran, _paged(self.counts[1])[1])

    def _joined(self, k):
        """The blocks of kind ``k`` joined, then let go."""
        parts = self.blocks[k]
        out = np.concatenate(parts) if parts else np.zeros(0, self.KINDS[k])
        parts.clear()
        return out


class _Source:
    """A start state's certified calls as situations: the census of its certificate's calls
    holds each class's first call's entry state, restored on demand, and its accesses and
    instructions, run class by class; also the registers calls are entered with."""

    def __init__(self, label, mem, pc, calls):
        self.label, self.pc = label, pc
        ran = C.Calls(mem, pc, list(REGISTERS), max_cycles=MAX_CYCLES).run(max(calls, 1))
        self.census, self.m = ran.census, C.machine(mem)
        rows = ran.rows()
        self.regs = {loc: set(rows[:, k].tolist()) for k, loc in enumerate(REGISTERS)}
        log = _Log()
        for cls in tqdm(range(self.census.classes), desc="classes", unit="class", leave=False):
            self.m.restore(self.census, cls)
            log.add(*_traced(self.m, pc))
        self.pcs, self.store, self.addr, self.starts, self.ends, self.traced = log.done()
        self.peeked, self.branches = {}, {}

    def accesses(self, cls):
        """The access log of class ``cls``'s first call."""
        at = slice(self.starts[cls], self.ends[cls])
        pcs, store, addr = (f[at].astype(np.int64) for f in (self.pcs, self.store, self.addr))
        return pcs << 17 | store << 16 | addr

    def reaching(self, pcs, branch):
        """The classes whose call makes a data access at one of ``pcs``, or with none given,
        executes ``branch``."""
        if pcs:
            hit = np.zeros(0x10000, bool)
            hit[sorted(pcs)] = True
            return _owners(self.ends, np.flatnonzero(hit[self.pcs]))
        if branch not in self.branches:
            ran, ends = self.traced
            self.branches[branch] = _owners(ends, np.flatnonzero(ran == branch))
        return self.branches[branch]

    def _entry(self, cls):
        """The machine's memory and ``(x, y, p)`` restored to class ``cls``'s entry."""
        self.m.restore(self.census, cls)
        return self.m.mpu.memory, (self.m.mpu.x, self.m.mpu.y, self.m.mpu.p)

    def peek(self, cls, locs):
        """The values of ``locs`` (addresses and register locations) at class ``cls``'s
        entry, each restored once."""
        got = self.peeked.setdefault(cls, {})
        miss = [loc for loc in locs if loc not in got]
        if miss:
            mem, regs = self._entry(cls)
            got.update((loc, _value(mem, regs, loc)) for loc in miss)
        return [got[loc] for loc in locs]

    def situation(self, cls):
        """``(mem, (x, y, p))`` at the entry of class ``cls``'s first call."""
        mem, regs = self._entry(cls)
        return flat(mem), regs


class _Units(_Source):
    """A start state certified with a closed unit, as situations taken from the classes of run
    its one observation and closures met: each class's first run's feed laid on the image as a
    call's entry, entered with that run's registers where it starts a call. No call is replayed."""

    # pylint: disable-next=super-init-not-called
    def __init__(self, label, mem, pc, volatile):
        self.label, self.pc = label, pc
        seen = P._one(mem, pc, volatile, P.LIMIT)[1]  # pylint: disable=protected-access
        self.entries, log, at = [], _Log(), {}
        for got in tqdm(_entries(seen), desc="situations", unit="situation", leave=False):
            if got in at:
                continue
            at[got] = len(self.entries)
            log.add(*_traced(_machine(*got), pc))
            self.entries.append(got)
        self.regs = {}
        for _, regs in self.entries:
            for loc, (r, bit) in REGISTERS.items():
                v = regs["xyp".index(r)]
                self.regs.setdefault(loc, set()).add(v if bit is None else v >> bit & 1)
        self.pcs, self.store, self.addr, self.starts, self.ends, self.traced = log.done()
        self.peeked, self.branches = {}, {}

    def _entry(self, cls):
        return self.entries[cls]

    def situation(self, cls):
        return self.entries[cls]


def _xyp(regs):
    """``(x, y, p)`` of registers by PcodeVM index."""
    p = 0x30
    for i, bit in STATUS_BITS:
        p |= (regs[i] & 1) << bit
    return regs[1], regs[2], p


def _entries(seen):
    """``[(mem, (x, y, p))]``: per class of run ``seen`` (an :class:`~awhbitahl.observe.Watched`)
    met, its image with the class's feed off the stack laid on, entered with the registers of
    its run where that run starts a call, else with the start state's."""
    image = np.frombuffer(seen.state, np.uint8)
    m = C.machine(seen.state)
    start = (m.x, m.y, m.p)
    out = []
    for seg, _, regs, feed in seen.obs.classes():
        mem = image.copy()
        for a, v in feed:
            if not C.STACK.start <= a < C.STACK.stop:
                mem[a] = v
        out.append((mem.tobytes(), _xyp(bytes(regs)) if seg == 0 else start))
    return out


class _Call:
    """An accepted synthetic state as a source: its one certified call."""

    def __init__(self, label, mem, regs, pc):
        self.label, self.mem, self.state_regs = label, mem, regs
        pcs, self.log, _ = _run(mem, regs, pc)
        self.pcs, self.store, self.addr = _fields(self.log)
        self.starts, self.ends = _paged([self.log.size])
        self.executed = set(pcs.tolist())
        names = {"x": regs[0], "y": regs[1], "p": regs[2]}
        self.regs = {
            loc: {names[r] if bit is None else names[r] >> bit & 1}
            for loc, (r, bit) in REGISTERS.items()
        }

    def accesses(self, cls):  # pylint: disable=unused-argument
        return self.log

    def reaching(self, pcs, branch):
        if pcs:
            return [0] if np.isin(self.pcs, sorted(pcs)).any() else []
        return [0] if branch in self.executed else []

    def peek(self, cls, locs):  # pylint: disable=unused-argument
        return [_value(self.mem, self.state_regs, loc) for loc in locs]

    def situation(self, cls):  # pylint: disable=unused-argument
        return self.mem, self.state_regs


def _source(label, mem, pc, record, volatile):
    """The situations of a start state from its certificate ``record``: taken from the units
    where a closed unit certified it, else from its certified calls."""
    if record.get("closed"):
        return _Units(label, mem, pc, volatile)
    return _Source(label, mem, pc, record["calls"])


class _Covers:
    """A relation of :func:`cloudchaymber.frontier.need` whose covers are each evaluated once."""

    def __init__(self, relation):
        self.relation, self.kept = relation, {}

    def __getitem__(self, key):
        key = tuple(key)
        if key not in self.kept:
            try:
                self.kept[key] = self.relation[key]
            except KeyError:
                self.kept[key] = None
        if self.kept[key] is None:
            raise KeyError(key)
        return self.kept[key]


def _need(image, executed, edges, side, fetches, kept=None):
    """:func:`cloudchaymber.frontier.need` of ``side`` by rows, its relation's covers kept: by
    ``kept``, where given, for every need of the side with the same chain, roots and bytes."""
    need = FR.need(image, executed, edges, side, fetches=fetches, rows=True)
    if need.relation is None:
        return need
    covers = _Covers(need.relation)
    if kept is not None:
        code = {(q + i) & 0xFFFF for q in need.path for i in range(MODE_LEN[OPCODES[image[q]][1]])}
        forms = frozenset((a, tuple(fetches[a])) for a in code & set(fetches))
        key = (tuple(side[:2]), need.conditions, need.path, need.roots, forms)
        covers = kept.setdefault(key, covers)
    return need._replace(relation=covers)


class _Context(NamedTuple):
    image: bytes
    pc: int
    volatile: tuple
    dom: Domain
    entry_regs: dict
    variable: list
    bases: dict
    dispatch: tuple = ()
    runs: object = None
    handlers: dict = None
    ways: object = None
    known: frozenset = frozenset()


def _apply(mem, regs, changes):
    """``(mem, regs)`` with ``changes`` made."""
    mem, regs = bytearray(mem), list(regs)
    for loc, _, v in changes:
        if loc >= REG:
            r, bit = REGISTERS[loc]
            i = "xyp".index(r)
            regs[i] = v if bit is None else regs[i] & ~(1 << bit) | v << bit
        else:
            mem[loc] = v
    return bytes(mem), tuple(regs)


def _chooses(image, q, nxt):
    """Whether the chain's instruction at ``q``, followed in it by ``nxt``, chooses its way by
    data: a branch, an indirect ``JMP``, or a ``JMP`` or ``JSR`` its operand does not send
    to ``nxt`` (a patched transfer)."""
    op = image[q]
    if OPCODES[op][1] == "rel" or op == 0x6C:
        return True
    return op in (0x4C, 0x20) and nxt != image[(q + 1) & 0xFFFF] | image[(q + 2) & 0xFFFF] << 8


def _reach_pcs(image, need):
    """The instructions of the side's chain that access data after its last branch or
    patched transfer whose way the side does not need: a call that makes one of their
    accesses reaches the branch, or takes a way of the chain the side's cubes then take."""
    path, ways = list(need.path[:-1]), {c[0] for c in need.conditions}
    for k in range(len(path) - 1, -1, -1):
        if _chooses(image, path[k], need.path[k + 1]) and path[k] not in ways:
            path = path[k + 1 :]
            break
    return {q for q in path if OPCODES[image[q]][1] not in NO_DATA}


class _Search:
    """The candidates tried on one side, what refused them, and the time spent per phase."""

    def __init__(self, side, need, ctx):
        self.side, self.need, self.ctx = side, need, ctx
        self.tried = dict.fromkeys(
            (
                "situations",
                "keys",
                "untainted",
                "candidates",
                "certified",
                "selectors",
                "arguments",
                "repeats",
            ),
            0,
        )
        self.refused, self.unread, self.keys, self.sources = {}, set(), set(), 0
        self.time, self.carried = {}, set()
        self.seeds, self.site_pcs = set(), {}
        self.groups, self.proposed, self.overwritten, self.last = {}, {}, set(), None
        self.misread, self.misreads, self.searches, self.admitted = (), {}, 0, ()
        self.overreads = ()
        self.where = {}

    def situated(self, src, cls, mem):
        """Note ``mem`` as the memory of situation ``cls`` of ``src``, for :meth:`ran`."""
        self.where[id(mem)] = (mem, (_signature(src), cls))

    def ran(self, mem, regs, changes):
        """:func:`_run` of ``changes`` on situation ``mem`` and ``regs``: kept by the context's
        :class:`.synthmemo.Runs` per situation, registers, changes, entry and cycle budget
        where :meth:`situated` noted ``mem``."""
        where = self.where.get(id(mem))

        def run():
            return _run(*_apply(mem, regs, changes), self.ctx.pc)

        if where is None or where[0] is not mem or self.ctx.runs is None:
            return run()
        key = (where[1], tuple(regs), tuple(changes), self.ctx.pc, MAX_CYCLES)
        return self.ctx.runs.get(key, run)

    def refusal(self, mem, regs, changes):
        """Why the call of ``changes`` on situation ``mem`` and ``regs`` is refused before its
        accesses are looked at: it does not take the side, or does not return; else None. Its
        new edges (:func:`_way`) are kept by the context's ways as :meth:`ran` keeps runs."""
        code, known = self.side[0] << 16 | self.side[1], self.ctx.known
        if code in known:
            pcs, _, returned = self.ran(mem, regs, changes)
            taken = _takes(pcs, *self.side)
        else:
            where = self.where.get(id(mem))

            def run():
                return _way(*_apply(mem, regs, changes), self.ctx.pc, known)

            if where is None or where[0] is not mem or self.ctx.ways is None:
                new, returned = run()
            else:
                key = (where[1], tuple(regs), tuple(changes), self.ctx.pc, MAX_CYCLES)
                new, returned = self.ctx.ways.get(key, run)
            taken = code in new
        if not taken:
            return _MISSES
        return None if returned else _CYCLES

    def refuse(self, why, addrs=(), detail=""):
        self.refused[why] = self.refused.get(why, 0) + 1
        self.unread.update(addrs)
        self.last = f"{why} ({detail})" if detail else why

    def _note(self, changes):
        """Count a refused candidate under its changed locations and refusal, at most
        :data:`~awhbitahl.synthexplain.GROUPS` groups kept."""
        key = (tuple(loc for loc, _, _ in changes), self.last)
        if key in self.groups:
            self.groups[key][0] += 1
        elif len(self.groups) < GROUPS:
            self.groups[key] = [1, tuple(changes)]

    def overwrites(self, log, chain):
        """Note the bytes of ``chain`` the call of ``log`` stores before it reads them."""
        self.overwritten.update(a for a in chain if _writer(log, a) is not None)

    def situations(self, src):
        """``[cls]``: one class of ``src`` per situation not seen before, keyed on the needed
        bits at the value roots (:func:`_keys`)."""
        values = [r for r in self.need.roots if "value" in r.uses]
        reach = src.reaching(_reach_pcs(self.ctx.image, self.need), self.side[0])
        self.tried["situations"] += len(reach)
        out = []
        for key, cls in _keys(src, reach, values, self.need.mask):
            if key not in self.keys:
                self.keys.add(key)
                out.append(cls)
        self.tried["keys"] += len(out)
        return out

    def tier(self, k, mem, regs, log, taint):
        """Tier ``k`` of the changes to try from a situation, fewest bits first: 0, the side's
        value roots set to their covers (:meth:`_solved`) and a load root's index and entry
        together (:meth:`_indexed`); 1, each location ``taint()`` gives with its tainted bits
        flipped one at a time and together; 2, a relation's other roots over their values; 3,
        each tainted location with a cube's bits where its tainted bits hold the cube's mask;
        4, selector bytes of a resolved dispatch to a handler storing a byte the side's chain
        reads (:meth:`_selected`); 5, an earlier candidate's misread index set by its argument
        (:meth:`_arguments`)."""
        if k == 0:
            return self._solved(mem, regs, log) + self._indexed(mem, regs, log)
        if k == 1:
            bits = taint().get(self.side[0], {})
            if not bits:
                self.tried["untainted"] += 1
            return [c for loc, b in sorted(bits.items()) for c in self._flips(loc, mem, regs, b)]
        if k == 2:
            return self._related(mem, regs, log)
        if k == 4:
            return self._selected(mem, regs, log)
        if k == 5:
            return self._arguments(mem, regs)
        return self._passed_cubes(mem, regs, taint().get(self.side[0], {}))

    def unlike(self, changes, mem, regs, bits, alike):
        """The ``changes`` of situation ``mem`` and ``regs`` no situation in ``alike`` has
        where the entry bits ``bits`` (``{loc: bits}``) the side's branch depends on hold what
        they hold here, added to it: by data and address, such a call goes the same way there."""
        held = tuple((loc, int(_value(mem, regs, loc)) & b) for loc, b in sorted(bits.items()))
        out = [c for c in changes if (held, c) not in alike]
        alike.update((held, c) for c in out)
        self.tried["repeats"] += len(changes) - len(out)
        return out

    def _handlers(self, mem):
        """``[(loads, entries)]``: per resolved dispatch, its loads and the entries giving its
        handlers where ``mem``'s tables hold them: of the side's own dispatch, its target; of
        another, those whose straight-line code stores a byte the side's chain reads by name,
        not song data (:func:`_named_reads`)."""
        dom, image = self.ctx.dom, self.ctx.image
        cells = {
            r.at for r in self.need.roots if "value" in r.uses and r.kind in ("cell", "operand")
        } | _named_reads(image, self.need.path)
        stores = self.ctx.handlers if self.ctx.handlers is not None else {}
        cells = {a for a in cells if not dom.song[a]}
        out = []
        for d, (loads, by) in zip(self.ctx.dispatch, selected(self.ctx.dispatch, mem)):
            if d["pc"] == self.side[0]:
                values = sorted(by.get(self.side[1], ()))
            else:
                values = sorted(
                    i
                    for t, ix in by.items()
                    if cells & _stores_of(stores, image, dom.written, t)
                    for i in ix
                )
            if values:
                out.append((loads, values))
        return out

    def _selected(self, mem, regs, log):
        """Per dispatch of :meth:`_handlers`, each entry giving a handler set at each selector
        byte of the call (:meth:`_sites`) and the next ones its load reads
        (:meth:`_selects`)."""
        out = {}
        for loads, values in self._handlers(mem):
            for site, a in sorted(_sites(mem, log, loads)):
                for s in values:
                    out.update(dict.fromkeys(self._selects(mem, regs, site, a, s)))
        self.tried["selectors"] += len(out)
        return list(out)

    def seeded(self, src):
        """``[(cls, mem, regs, log)]``: for the selector tier, the classes of ``src`` whose call
        reads a selector byte before a dispatch of :meth:`_handlers`, one per selector load and
        byte not seen before; the selector loads are those of the first class dispatching."""
        out = {}
        for loads, _ in self._handlers(self.ctx.image):
            q = loads[0][0]
            hits = np.flatnonzero((src.pcs == q) & ~src.store.astype(bool))
            if not hits.size:
                continue
            classes = _owners(src.ends, hits)
            if q not in self.site_pcs:
                mem, _ = src.situation(classes[0])
                log = src.accesses(classes[0])
                self.site_pcs[q] = sorted({pc for pc, _ in _sites(mem, log, loads)})
            for cls in classes:
                for key in _selector_reads(src, cls, q, self.site_pcs[q]):
                    if key not in self.seeds:
                        self.seeds.add(key)
                        out.setdefault(cls, None)
        got = [(cls, *src.situation(cls), src.accesses(cls)) for cls in out]
        for cls, mem, _, _ in got:
            self.situated(src, cls, mem)
        return got

    def _selects(self, mem, regs, site, a, s):
        """The byte ``a`` load ``site`` reads set to ``s``, then with the call rerun so changed,
        the next byte it reads after ``a`` set too, and so on: one candidate per run length up to
        :data:`SELECTS`, each change one the domain allows, or any value of a byte only init
        varies (:meth:`_admits`)."""
        out, changes = [], ()
        for _ in range(SELECTS):
            if any(loc == a for loc, _, _ in changes):
                break
            if mem[a] != s:
                if not self._admits(a, s):
                    break
                changes += ((a, 0xFF, s),)
                out.append(changes)
            _, log, _ = self.ran(mem, regs, changes)
            ea = log & 0xFFFF
            reads = _data_reads(self.ctx.image, log, site)
            mine = reads[ea[reads] == a]
            later = reads[reads > mine[0]] if mine.size else reads[:0]
            if not later.size:
                break
            a = int(ea[later[0]])
        return out

    def _admits(self, a, v):
        """Whether selector byte ``a`` may be set to ``v``: where the domain allows it, or ``a``
        is a byte play never stores that only the states' inits vary, which a selector may set
        to any command."""
        return a in self.ctx.dom.init or self.ctx.dom.holds(a, v)

    def _passed_cubes(self, mem, regs, bits):
        """Each tainted location set to each cube of a single value root whose mask its
        tainted bits hold: a value the call passes to the root unchanged, such as a table
        entry it stores to a patched operand."""
        if self.need.relation is not None:
            return []
        cubes = self.need.cubes or ()
        return [
            c
            for loc, b in sorted(bits.items())
            for m, v in cubes
            if m and b & m == m
            for c in self._set(loc, mem, regs, m, v)
        ]

    def _locs(self, log):
        """The value roots' entry locations in this situation (:meth:`_entry`)."""
        values = [r for r in self.need.roots if "value" in r.uses]
        return [self._entry(self._loc(r, log), log) for r in values]

    def _cover(self, values):
        """First-root cubes for a concrete assignment of the remaining roots."""
        try:
            return self.need.relation[tuple(values)]
        except KeyError:
            return ()

    def _solved(self, mem, regs, log):
        """The first value root set to each cube of its cover, the others as they are."""
        locs = self._locs(log)
        if not locs or locs[0] is None:
            return []
        if self.need.relation is None:
            covers = self.need.cubes or ()
        elif None in locs:
            return []
        else:
            cur = tuple(int(_value(mem, regs, loc)) for loc in locs[1:])
            covers = self._cover(cur)
        return [c for m, b in covers for c in self._set(locs[0], mem, regs, m, b)]

    def _related(self, mem, regs, log):
        """Each other value root of a relation over the values of its kind where the first,
        as it is, is in the cover they give."""
        locs = self._locs(log)
        if self.need.relation is None or len(locs) < 2 or None in locs:
            return []
        cur = [int(_value(mem, regs, loc)) for loc in locs]
        out = []
        for k in range(1, len(locs)):
            for (change,) in self._flips(locs[k], mem, regs, 0xFF, every=True):
                key = list(cur[1:])
                key[k - 1] = change[2]
                cover = self._cover(key)
                if any(cur[0] & m == b for m, b in cover):
                    out.append((change,))
        return out

    def _indexed(self, mem, regs, log):
        """For a single load root, each index the song set reads its table at set at an
        address root, with the entry it reaches set to a cube of the cover where it is not
        in it already: one change per song-read entry, address root and cube."""
        values = [r for r in self.need.roots if "value" in r.uses]
        if len(values) > 1 and self.need.relation is not None:
            return self._indexed_alike(mem, regs, log, values)
        if len(values) != 1 or values[0].kind != "load" or not self.need.cubes:
            return []
        root = values[0]
        here, pairs = self._loc(root, log), self.ctx.bases.get(root.pc, ())
        wrap = 0xFF if OPCODES[self.ctx.image[root.pc]][1] in ("zpx", "zpy") else 0xFFFF
        now = {b for b, i in pairs if (b + i) & wrap == here}
        out, writers = [], None
        for ar in (r for r in self.need.roots if "address" in r.uses):
            at = self._entry(self._loc(ar, log), log)
            if at is None:
                continue
            cur = int(_value(mem, regs, at))
            for b, i in sorted(pairs):
                entry = (b + i) & wrap
                if b not in now or entry == here or not self._may(at, cur, i, regs):
                    continue
                if writers is None:
                    writers = _writers(log)
                if entry in writers:
                    continue
                index = () if i == cur else ((at, 0xFF, i),)
                held = int(mem[entry])
                if any(held & m == bits for m, bits in self.need.cubes):
                    out.append(index)
                    continue
                for m, bits in self.need.cubes:
                    v = held & ~m | bits
                    if v != held and self.ctx.dom.holds(entry, v):
                        out.append(index + ((entry, m, v),))
        return [c for c in out if c]

    def _indexed_alike(self, mem, regs, log, values):
        """For load roots of one index (a dispatch table's low and high bytes), each index
        the song set reads every one's table at, set at an address root, where the entries
        it reaches are in the relation's cover; the entries are never changed."""
        tables = []
        for root in values:
            here = self._loc(root, log) if root.kind == "load" else None
            if here is None:
                return []
            pairs = self.ctx.bases.get(root.pc, ())
            wrap = 0xFF if OPCODES[self.ctx.image[root.pc]][1] in ("zpx", "zpy") else 0xFFFF
            now = {b for b, i in pairs if (b + i) & wrap == here}
            if len(now) != 1:
                return []
            (b,) = now
            tables.append((b, wrap, {i for c, i in pairs if c == b}))
        common = set.intersection(*(ix for _, _, ix in tables))
        out, writers = [], _writers(log)
        for ar in (r for r in self.need.roots if "address" in r.uses):
            at = self._entry(self._loc(ar, log), log)
            if at is None:
                continue
            cur = int(_value(mem, regs, at))
            for i in sorted(common):
                if i == cur or not self._may(at, cur, i, regs):
                    continue
                entries = [(b + i) & wrap for b, wrap, _ in tables]
                if any(e in writers for e in entries):
                    continue
                vals = [int(mem[e]) for e in entries]
                cover = self._cover(vals[1:])
                if any(vals[0] & m == bits for m, bits in cover):
                    out.append(((at, 0xFF, i),))
        return out

    @staticmethod
    def _entry(loc, log):
        """``loc`` where the call reads its entry value, else None: a change at entry sets
        it only where no instruction of the call stores it before."""
        if loc is None or loc >= REG or _writer(log, loc) is None:
            return loc
        return None

    def _may(self, at, cur, v, regs):
        """Whether location ``at``, holding ``cur``, may be set to ``v``."""
        if v == cur:
            return True
        if at >= REG:
            return any(c[0][2] == v for c in self._reg(at, regs, lambda x: x == v))
        return self.ctx.dom.holds(at, v)

    def _loc(self, root, log):
        """The entry location a value root holds in this situation, None for a stack item."""
        if root.kind in ("cell", "operand"):
            return root.at
        if root.kind == "load":
            mine = log[(log >> 17 == root.pc) & (log >> 16 & 1 == 0)] & 0xFFFF
            return int(mine[-1]) if mine.size else None
        return ROOT_REGS.get(root.at) if root.kind == "register" else None

    def _set(self, loc, mem, regs, mask, bits):
        """The change setting ``loc``'s ``mask`` bits to ``bits`` where its domain allows."""
        if loc >= REG:
            return self._reg(loc, regs, lambda v: v & mask == bits)
        cur = int(mem[loc])
        v = cur & ~mask | bits
        return [((loc, mask, v),)] if v in self.ctx.dom.values(loc, cur, mask) else []

    def _flips(self, loc, mem, regs, bits, every=False):
        """Each tainted bit of ``loc`` flipped alone, then all of them, where its domain
        allows; with ``every``, each value its domain allows."""
        if loc >= REG:
            return self._reg(loc, regs, lambda v: True)
        cur = int(mem[loc])
        allowed = self.ctx.dom.values(loc, cur, bits)
        if every:
            return [((loc, bits, v),) for v in allowed]
        allowed = set(allowed)
        flips = [1 << i for i in range(8) if bits >> i & 1] + [bits]
        return [((loc, f, cur ^ f),) for f in dict.fromkeys(flips) if cur ^ f in allowed]

    def _reg(self, loc, regs, ok):
        """Changes of register location ``loc`` to the values calls are entered with."""
        if loc not in REGISTERS:
            return []
        r, bit = REGISTERS[loc]
        cur = regs["xyp".index(r)]
        cur = cur if bit is None else cur >> bit & 1
        vals = sorted(v for v in self.ctx.entry_regs.get(loc, ()) if v != cur and ok(v))
        return [((loc, 0xFF if bit is None else 1, v),) for v in vals]

    def carried_changes(self, template, mem, regs):
        """``template``'s changes (``(loc, mask, value)``) made on this situation: each
        location's ``mask`` bits set to ``value``'s, where its values allow; None where one
        does not, or none changes anything."""
        out = []
        for loc, mask, value in template:
            cur = int(_value(mem, regs, loc))
            v = cur & ~mask | value & mask
            if v == cur:
                continue
            if loc >= REG:
                if loc not in REGISTERS or v not in self.ctx.entry_regs.get(loc, ()):
                    return None
            elif not self.ctx.dom.holds(loc, v):
                return None
            out.append((loc, mask, v))
        return tuple(out) or None

    def attempt(self, mem, regs, changes, clock):
        """``(state, regs, facts)`` where ``changes`` on the situation give a call that takes
        the side, returns, loads no volatile byte and reads and stores only where the song set
        does, its one call then certified; else None, the refusal noted."""
        self.tried["candidates"] += 1
        base, self.misread = mem, ()
        with clock("runs", self.time):
            why = self.refusal(mem, regs, changes)
            if why is None:
                pcs, log, returned = self.ran(mem, regs, changes)
                mem, regs = _apply(mem, regs, changes)
                ok = self._checked(pcs, log, returned, changes, (mem, regs))
            else:
                self.refuse(why)
                ok = False
        if not ok:
            self._note(changes)
            if self.last == _READS and self.misread:
                self._keep_misread(base, changes, mem, regs)
            return None
        self.tried["certified"] += 1
        with clock("certification", self.time):
            try:
                facts = certify_call(mem, self.ctx.pc, self.ctx.volatile, regs)
            except Unproven as e:
                self.refuse(f"not certified ({str(e).split(':', maxsplit=1)[0]})")
                self._note(changes)
                return None
        return mem, regs, facts

    def _keep_misread(self, situation, changes, mem, regs):
        """Keep a candidate refused for its reads, with its call's accesses and their bases
        (:func:`_based`) and the indexed loads it misread, for :meth:`_arguments`, at most
        :data:`ARGUMENTS` per side."""
        if sum(len(v) for v in self.misreads.values()) < ARGUMENTS:
            based = _based(mem, regs, self.ctx.pc)
            self.misreads.setdefault(id(situation), []).append(
                (changes, mem, regs, based, self.misread[3])
            )

    def _arguments(self, mem, regs):
        """Each candidate of situation ``mem`` refused for an indexed or indirect load outside
        the song set's, with its index (address less base) moved to those the song set reads
        at that base (at most :data:`INDEXES`): by the byte the call last loaded holding it or
        a byte the candidate changed shifted as far, else by a byte searched
        (:meth:`_searched`); each kept where its call then reads there (:meth:`_lands`)."""
        out = {}
        image, dom = self.ctx.image, self.ctx.dom
        for changes, changed, _, (_, store, ea, bases), misread in self.misreads.get(id(mem), ()):
            done = {loc: (m, v) for loc, m, v in changes}
            pcs = {q for (q, _), _ in misread}
            got, near = {}, []
            for (q, a), k in misread:
                index = (a - int(bases[k])) & 0xFFFF
                want = sorted(
                    {(r - int(bases[k])) & 0xFFFF for r in dom.reach.get(base_key(image, q), ())}
                    & set(range(0x100)),
                    key=lambda w, i=index: abs(w - i),
                )[:INDEXES]
                prior = np.flatnonzero((store[:k] == 0) & (ea[:k] < REG))[::-1].tolist()
                near += [int(ea[j]) for j in prior]
                if index >= 0x100:
                    continue
                held = [int(ea[j]) for j in prior if changed[int(ea[j])] == index]
                srcs = [(src, 0) for src in held[:1] if not C.STACK.start <= src < C.STACK.stop]
                srcs += [(loc, changed[loc] - index) for loc in done if loc < REG]
                for src, shift in srcs:
                    m, v0 = done.get(src, (0, 0))
                    rest = tuple(c for c in changes if c[0] != src)
                    for w in want:
                        v = (w + shift) & 0xFF
                        if (v ^ v0) & m == 0 and self._admits(src, v):
                            got[rest + ((src, 0xFF, v),)] = None
            got = [c for c in got if self._lands(mem, regs, c, pcs)]
            if not got:
                near = [a for a in dict.fromkeys(near) if a not in done]
                near = [a for a in near if not C.STACK.start <= a < C.STACK.stop][:NEAR]
                got = self._searched(mem, regs, changes, changed, pcs, near)
            out.update(dict.fromkeys(got))
        self.tried["arguments"] += len(out)
        return list(out)

    def _lands(self, mem, regs, changes, pcs):
        """Whether ``changes`` on situation ``mem`` give a call taking the side whose loads at
        ``pcs`` all read where the song set does at their bases, one call run of at most
        :data:`SEARCHES` per side."""
        if self.searches >= SEARCHES:
            return False
        self.searches += 1
        if self.refusal(mem, regs, changes) is not None:
            return False
        image, dom = self.ctx.image, self.ctx.dom
        at, store, ea = access_fields(self.ran(mem, regs, changes)[1])
        return all(
            a in dom.reach.get(base_key(image, q), ())
            for q, a in set(zip(at[store == 0].tolist(), ea[store == 0].tolist()))
            if q in pcs
        )

    def _searched(self, mem, regs, changes, changed, pcs, near):
        """The candidates with a byte of ``near`` the call loaded before its misreads, or one
        ``changes`` changed (its changed bits kept), set to a value that :meth:`_lands`: at
        most :data:`INDEXES`."""
        out = []
        for loc, m, v0 in [(a, 0, 0) for a in near] + [c for c in changes if c[0] < REG]:
            rest = tuple(c for c in changes if c[0] != loc)
            for v in range(0x100):
                if self.searches >= SEARCHES or len(out) >= INDEXES:
                    return out
                if v == changed[loc] or (v ^ v0) & m or not self._admits(loc, v):
                    continue
                cand = rest + ((loc, 0xFF, v),)
                if self._lands(mem, regs, cand, pcs):
                    out.append(cand)
        return out

    def _checked(
        self, pcs, log, returned, changes, state=None
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        """Whether the call (from ``state``, memory and registers) takes the side, returns,
        loads no volatile byte, loads only where the song set does at the same base, a byte it
        stored before, a byte of an object play stores into, by a load whose operand names it
        a constant byte the changes leave alone, or past its reads (:meth:`_overreads`), and
        stores only where play may (:meth:`_named`); else the first refusal noted."""
        if not _takes(pcs, *self.side):
            self.refuse(_MISSES)
            return False
        if not returned:
            self.refuse(_CYCLES)
            return False
        dom, image = self.ctx.dom, self.ctx.image
        at, store, ea = access_fields(log)
        stack = (ea >= C.STACK.start) & (ea < C.STACK.stop)
        loads = (store == 0) & ~stack
        if dom.volatile[ea[loads]].any():
            self.refuse("loads a volatile address")
            return False
        free = dom.storable | dom.constant
        free[[loc for loc, _, _ in changes if loc < REG and not dom.storable[loc]]] = False
        named = _NAMED[np.frombuffer(image, np.uint8, 0x10000)[at]]
        constant = dom.constant[ea] & ~dom.storable[ea]
        loads &= ~(free[ea] & (named | ~constant)) & ~_stored_before(ea, store)
        bad = set()
        for q, a in set(zip(at[loads].tolist(), ea[loads].tolist())):
            reach = dom.reach.get(base_key(image, q))
            if a not in reach if reach is not None else not (dom.loaded[a] or dom.written[a]):
                bad.add(a)
        self.overreads = self._overreads(bad, (at, ea, loads), changes, state) if bad else ()
        if bad and not self.overreads:
            first = {}
            for k in np.flatnonzero(loads).tolist():
                if int(ea[k]) in bad:
                    first.setdefault((int(at[k]), int(ea[k])), k)
            self.misread = (at, store, ea, sorted(first.items(), key=lambda kv: kv[1]))
            self.refuse(_READS, bad)
            return False
        stores = (store == 1) & ~stack
        stores &= ~(dom.storable[ea] | dom.volatile[ea])
        pairs = set(zip(at[stores].tolist(), ea[stores].tolist()))
        pairs = {(q, a) for q, a in pairs if not self._named(q, a)}
        ran = _instruction_bytes(image, pcs)
        free = sorted((q, a) for q, a in pairs if not ran[a] and _free(dom, q, a))
        out = sorted(pairs - set(free))
        if out:
            self.refuse(_STORES, detail=_outside(out, dom))
            return False
        self.admitted = tuple(free)
        return True

    def _overreads(self, bad, log, changes, state):
        """``((pc, base, address), ...)``: the loads of ``bad`` bytes, read past the song set's
        reads where every one goes through a base (:func:`_based`) the song set reads through
        at that load and reads a byte the domain leaves alone at its image value: fixed, no
        code, volatile, stack, table or object byte, none a song loads or play stores, none the
        changes set; else ``()``."""
        dom, image = self.ctx.dom, self.ctx.image
        mine = {loc for loc, _, _ in changes}
        if state is None or any(a in mine or not _left_alone(dom, image, state[0], a) for a in bad):
            return ()
        at, ea, loads = log
        based = _based(*state, self.ctx.pc)
        if not (np.array_equal(based[0], at) and np.array_equal(based[2], ea)):
            return ()
        out = set()
        for k in np.flatnonzero(loads & np.isin(ea, sorted(bad))).tolist():
            q, base = int(at[k]), int(based[3][k])
            if base not in {b for b, _ in self.ctx.bases.get(q, ())}:
                return ()
            out.add((q, base, int(ea[k])))
        return tuple(sorted(out))

    def _named(self, q, a):
        """Whether the store at ``q`` to ``a`` is play's own store of a byte its code names:
        a direct store whose instruction bytes play never patches, to its operand's address."""
        image, dom = self.ctx.image, self.ctx.dom
        mode = OPCODES[image[q]][1]
        if mode not in _DIRECT:
            return False
        size = _DIRECT[mode]
        at = [(q + i) & 0xFFFF for i in range(size)]
        operand = int.from_bytes(bytes(image[b] for b in at[1:]), "little")
        return operand == a and not dom.written[at].any()

    def ended(self):
        """``(outcome, why)`` of a side no candidate closed."""
        t = self.tried
        if not t["situations"]:
            return "open", "no certified call executes the branch"
        reads = self.refused.get(_READS, 0)
        if reads and reads == t["candidates"] - self.refused.get(_MISSES, 0):
            return "unread", "needs " + ", ".join(f"${a:04X}" for a in sorted(self.unread))
        refused = ", ".join(f"{n} {w}" for w, n in sorted(self.refused.items()))
        return "open", (
            f"{t['situations']} situations, {t['keys']} distinct on the needed bits "
            f"({t['untainted']} with no variable entry bit reaching the branch), "
            f"{t['candidates']} candidates" + (f"; refused: {refused}" if refused else "")
        )


def _handler_stores(image, written, pc):
    """The addresses the direct stores of the straight-line code at ``pc`` name, up to its
    first branch, transfer or instruction play patches."""
    out, q, seen = set(), pc, set()
    while q not in seen and image[q] in OPCODES:
        seen.add(q)
        op = image[q]
        name, mode = OPCODES[op]
        at = [(q + i) & 0xFFFF for i in range(MODE_LEN[mode])]
        if mode == "rel" or name in _ENDS or written[at].any():
            break
        if mode in _DIRECT and (is_store(op) or is_rmw(op)):
            out.add(image[at[1]] | (image[at[2]] << 8 if len(at) > 2 else 0))
        q = (q + len(at)) & 0xFFFF
    return out


def _stores_of(kept, image, written, pc):
    """:func:`_handler_stores` of ``pc``, kept in ``kept`` (per image and ``written``)."""
    if pc not in kept:
        kept[pc] = frozenset(_handler_stores(image, written, pc))
    return kept[pc]


def _data_reads(image, log, site):
    """The positions in ``log`` of the data loads of the instruction at ``site``: of an
    indirect one, not its pointer's."""
    at, store, _ = access_fields(log)
    mine = np.flatnonzero((at == site) & (store == 0))
    return mine[2::3] if OPCODES[image[site]][1] in ("indx", "indy") else mine


def _instruction_bytes(image, pcs):
    """The mask of the bytes of the instructions run at ``pcs``."""
    out = np.zeros(0x10000, bool)
    starts = np.unique(np.asarray(pcs, np.int64))
    sizes = np.array([MODE_LEN[OPCODES[image[q]][1]] for q in starts.tolist()], np.int64)
    for k in range(3):
        out[(starts + k)[k < sizes] & 0xFFFF] = True
    return out


def _left_alone(dom, image, mem, a):
    """Whether byte ``a`` is one the domain leaves alone and ``mem`` holds at its image value:
    fixed, no code, volatile, stack, table or object byte, none a song loads or play stores."""
    return not (
        dom.kind(a) != "fixed"
        or dom.volatile[a]
        or dom.code[a]
        or dom.loaded[a]
        or dom.written[a]
        or C.STACK.start <= a < C.STACK.stop
        or (dom.owned is not None and dom.owned[a])
        or mem[a] != image[a]
    )


def _free(dom, q, a):
    """Whether a store at ``q`` to ``a`` is one a run alone shows: its instruction no
    certified call runs nor play patches, its address no code, song data, dispatch table,
    object or table byte, nor one the song set loads (stack and volatile checked apart)."""
    return not (
        dom.code[q]
        or dom.written[q : q + 3].any()
        or dom.code[a]
        or dom.song[a]
        or dom.loaded[a]
        or (dom.pointers is not None and dom.pointers[a])
        or (dom.owned is not None and dom.owned[a])
    )


def _outside(stores, dom):
    """``stores`` (``[(pc, address)]``) outside play's stores and objects for reading: each
    store's instruction and address, and the address's domain kind."""
    return ", ".join(f"${q:04X} to ${a:04X} {dom.kind(a)}" for q, a in stores[:4]) + (
        ", ..." if len(stores) > 4 else ""
    )


def _selector_reads(src, cls, q, sites):
    """``{(pc, address)}``: per load at ``q`` in class ``cls``'s call of ``src``, the latest load
    before it by one of ``sites`` and the address it read."""
    at = slice(src.starts[cls], src.ends[cls])
    pcs, addr = src.pcs[at], src.addr[at]
    loads = ~src.store[at].astype(bool)
    reads = np.flatnonzero(np.isin(pcs, sites) & loads)
    prev = np.searchsorted(reads, np.flatnonzero((pcs == q) & loads)) - 1
    picked = reads[prev[prev >= 0]]
    return set(zip(pcs[picked].tolist(), addr[picked].tolist()))


def _chain(image, need):
    """The bytes the side's chain reads: its cell and operand value roots and the bytes its
    instructions read by name (:func:`_named_reads`)."""
    roots = {r.at for r in need.roots if r.kind in ("cell", "operand")}
    return roots | _named_reads(image, need.path)


def _named_reads(image, path):
    """The bytes the instructions of ``path`` read by name: an immediate operand, or the
    address a direct operand names."""
    out = set()
    for q in path:
        name, mode = OPCODES[image[q]]
        if mode == "imm":
            out.add((q + 1) & 0xFFFF)
        elif mode in _DIRECT and name not in STORE_MNEMONICS and name not in ("JMP", "JSR"):
            out.add(
                image[(q + 1) & 0xFFFF] | (image[(q + 2) & 0xFFFF] << 8 if mode == "abs" else 0)
            )
    return out


def _sites(mem, log, loads):
    """``{(pc, address)}``: per dispatch of the call through the table ``loads``
    (``(pc, base)``), the latest load before it, of no table, whose byte the call has not
    stored and holds the index the table load takes."""
    at, store, ea = access_fields(log)
    entry = np.frombuffer(mem, np.uint8, 0x10000)
    ok = (store == 0) & ~_stored_before(ea, store) & ~np.isin(at, [q for q, _ in loads])
    ok &= (ea < C.STACK.start) | (ea >= C.STACK.stop)
    q, base = loads[0]
    out = set()
    for p in np.flatnonzero((at == q) & (store == 0)).tolist():
        hit = np.flatnonzero(ok[:p] & (entry[ea[:p]] == (int(ea[p]) - base) & 0xFF))
        if hit.size:
            out.add((int(at[hit[-1]]), int(ea[hit[-1]])))
    return out


def _writer(log, loc):
    """The instruction that last stores ``loc`` in the call before its first load, else
    None."""
    mine = np.flatnonzero(log & 0xFFFF == loc)
    store = log[mine] >> 16 & 1
    reads = mine[store == 0]
    first = reads[0] if reads.size else len(log)
    wrote = mine[(store == 1) & (mine < first)]
    return int(log[wrote[-1]] >> 17) if wrote.size else None


def _stored_before(ea, store):
    """Per access of a call, whether an earlier access of it stored its address."""
    pos = np.arange(ea.size)
    first = np.full(0x10000, ea.size, np.int64)
    np.minimum.at(first, ea[store == 1], pos[store == 1])
    return first[ea] < pos


def _writers(log):
    """``{loc: pc}``: :func:`_writer` of every location the call stores before its first
    load of it."""
    addr, store = log & 0xFFFF, (log >> 16 & 1).astype(bool)
    pos = np.arange(log.size)
    first = np.full(0x10000, log.size, np.int64)
    loaded, at = np.unique(addr[~store], return_index=True)
    first[loaded] = pos[~store][at]
    before = np.flatnonzero(store & (pos < first[addr]))[::-1]
    locs, last = np.unique(addr[before], return_index=True)
    return dict(zip(locs.tolist(), (log[before[last]] >> 17).tolist()))


def _keys(src, classes, values, needed):
    """``[(key, cls)]`` per class of ``classes``: per value root, its location (a load
    root's last address read), the instruction that last stores it in the call before it is
    first read and then the class itself, its entry value deciding nothing, and where none
    does, its ``needed`` bits at entry. Lazy relations have no global dependence mask,
    so distinct entry values remain separate situations."""
    if needed is None:
        needed = (0xFF,) * len(values)
    out = []
    for cls in classes:
        s, e = src.starts[cls], src.ends[cls]
        call = src.pcs[s:e], src.store[s:e], src.addr[s:e]
        cols = [_root_key(*call, root) for root in values]
        peek = [k for k, (loc, w) in enumerate(cols) if w < 0 <= loc]
        got = dict(zip(peek, src.peek(cls, [cols[k][0] for k in peek]) if peek else ()))
        key = tuple(
            (loc, w, int(got[k]) & m if k in got else cls if w >= 0 else None)
            for k, ((loc, w), m) in enumerate(zip(cols, needed))
        )
        out.append((key, cls))
    return out


def _root_key(pcs, store, addr, root):
    """``(loc, writer)`` of value root ``root`` in one call's accesses: its location (-1
    where none) and the instruction that last stores it before the call first loads it
    (-1 where none does)."""
    loc = -1
    if root.kind in ("cell", "operand"):
        loc = root.at
    elif root.kind == "load":
        mine = np.flatnonzero((pcs == root.pc) & ~store)
        loc = int(addr[mine[-1]]) if mine.size else -1
    elif root.kind == "register":
        loc = ROOT_REGS.get(root.at, -1)
    if not 0 <= loc < REG:
        return loc, -1
    hit = addr == loc
    loads = np.flatnonzero(hit & ~store)
    wrote = np.flatnonzero(hit & store)
    wrote = wrote[wrote < (loads[0] if loads.size else addr.size)]
    return loc, int(pcs[wrote[-1]]) if wrote.size else -1


def _search(search, sources, ctx, taints, clock):
    """``(run, facts)``: the first run ``search`` accepts from the situations of the
    ``sources`` it has not tried, else ``(None, None)``. Source by source and tier by tier
    (:meth:`_Search.tier`), each situation's first change is tried before any's second, and
    a change to what decides the side's way once per value of the bits deciding it
    (:meth:`_Search.unlike`)."""
    fixed = K.constants(search.need, ctx.image, ctx.pc, *taints[-1])
    for src in sources[search.sources :]:
        search.misreads = {}
        still = None if fixed is None else K.settled(src, fixed)
        with clock("situations", search.time):
            reps = search.situations(src)
        for loc, v in src.regs.items():
            ctx.entry_regs.setdefault(loc, set()).update(v)
        sits = []
        chain = _chain(ctx.image, search.need)
        for cls in reps:
            with clock("situations", search.time):
                sits.append((cls, *src.situation(cls), src.accesses(cls)))
                search.situated(src, cls, sits[-1][1])
                search.overwrites(sits[-1][3], chain)
        seen, alike = set(), set()
        for k in range(TIERS):
            tries = []
            if k == 4:
                with clock("situations", search.time):
                    have = {s[0] for s in sits}
                    sits += [s for s in search.seeded(src) if s[0] not in have]
            for cls, mem, regs, log in sits:
                if still is not None and still[cls]:
                    taint = _untainted(src, cls, fixed, taints)
                else:
                    taint = _tainted(search, src, cls, mem, regs, ctx, taints)
                with clock("candidates", search.time):
                    cands = search.tier(k, mem, regs, log, taint)
                    fresh = [c for c in cands if (cls, c) not in seen]
                    if fresh and k in DECIDING:
                        bits = taint().get(search.side[0], {})
                        fresh = search.unlike(fresh, mem, regs, bits, alike)
                tries.append((cls, mem, regs, fresh))
                search.proposed[k] = search.proposed.get(k, 0) + len(tries[-1][3])
                seen.update((cls, c) for c in cands)
            got = _attempts(search, tries, clock)
            if got is not None:
                cls, ch, (state, after, facts) = got
                search.sources = sources.index(src) + 1
                return Run(search.side, src.label, cls, after, ch, state), facts
    search.sources = len(sources)
    return None, None


def _carry(search, closings, sources, ctx, clock):
    """``(run, facts, closing)``: the first run taking ``search``'s side from the changes
    of a closed side whose chain it ends a copy of (:func:`.synthcopies.copy_of`), mapped
    to the copy (:func:`.synthcopies.mapped`), each within its location's values, tried at
    each situation of the side's sources distinct on the side's needed bits and the changed
    locations; else ``(None, None, None)``. Each closing is tried once per side."""
    for closing in closings:
        if closing.side in search.carried:
            continue
        search.carried.add(closing.side)
        copy = copy_of(ctx.image, closing, search.side)
        if copy is None:
            continue
        template = [(mapped(loc, *copy), m, v) for loc, m, v in closing.changed]
        locs = [loc for loc, _, _ in template]
        for src in sources:
            for loc, v in src.regs.items():
                ctx.entry_regs.setdefault(loc, set()).update(v)
            values = [r for r in search.need.roots if "value" in r.uses]
            with clock("situations", search.time):
                reach = src.reaching(_reach_pcs(ctx.image, search.need), search.side[0])
                keys = _keys(src, reach, values, search.need.mask)
            seen = set()
            for key, cls in keys:
                here = tuple(int(v) for v in src.peek(cls, locs))
                if (key, here) in seen:
                    continue
                seen.add((key, here))
                with clock("situations", search.time):
                    mem, regs = src.situation(cls)
                    search.situated(src, cls, mem)
                changes = search.carried_changes(template, mem, regs)
                if changes is None:
                    continue
                got = search.attempt(mem, regs, changes, clock)
                if got is not None:
                    state, after, facts = got
                    return Run(search.side, src.label, cls, after, changes, state), facts, closing
    return None, None, None


def _attempts(search, tries, clock):
    """``(cls, change, accepted)``: the first change of ``tries`` ``search`` accepts, each
    situation's first before any's second, else None."""
    for rank in range(max((len(t[3]) for t in tries), default=0)):
        for cls, mem, regs, cands in tries:
            if rank < len(cands):
                got = search.attempt(mem, regs, cands[rank], clock)
                if got is not None:
                    return cls, cands[rank], got
    return None


def _tainted(search, src, cls, mem, regs, ctx, taints):
    """A thunk of the taint of the side's branch way at situation ``cls`` of ``src``,
    computed once per situation and its variable bytes; the bytes it reads and the side's
    branch's taint noted in ``read``."""
    taints, variable, memo, read, _ = taints

    def get():
        if (src.label, cls) not in taints:
            taints[(src.label, cls)] = _situation_taint(src, cls, (mem, regs), ctx, variable, memo)
        got, reads = taints[(src.label, cls)]
        read[(_signature(src), cls)] = (reads, got.get(search.side[0], {}))
        return got

    return get


def _untainted(src, cls, fixed, taints):
    """As :func:`_tainted` where the call sets all the branch reads from constants (``fixed``,
    :func:`.synthconstant.constants`): the empty taint, the bytes that rests on ``read``."""
    taints[3][(_signature(src), cls)] = (fixed.reads, {})
    return dict


def _situation_taint(src, cls, at, ctx, variable, memo):
    """``(taint, reads)``: :func:`_taint` of situation ``cls`` of ``src`` (``at`` its memory
    and registers), kept by ``memo`` per the ``variable`` bytes among ``reads``, the bytes
    its call reads and fetches: the learner asks only those whether they vary."""
    key = ((_signature(src), cls), tuple(at[1]), (), ctx.pc, MAX_CYCLES)
    pcs, log, _ = ctx.runs.get(key, lambda: _run(*at, ctx.pc)) if ctx.runs else _run(*at, ctx.pc)
    reads = np.unique(np.concatenate([log & 0xFFFF, pcs, (pcs + 1) & 0xFFFF, (pcs + 2) & 0xFFFF]))
    key = (_signature(src), cls, reads[variable[reads]].tobytes())
    return memo.taint(key, lambda: _taint(*at, ctx.pc, ctx.variable)), reads


def _value(mem, regs, loc):
    if loc < REG:
        return mem[loc]
    if loc not in REGISTERS:
        return 0
    r, bit = REGISTERS[loc]
    v = regs["xyp".index(r)]
    return v if bit is None else v >> bit & 1


def _song_values(song, synthetic, name, unproved):
    """The value sets ``name`` of the song facts, with the synthetic facts' values for each
    byte the song facts neither bound nor read and no synthetic call stores unproven; for
    ``fetches``, a byte the song facts bind holds besides its own values those of the
    synthetic calls' fetches there that a certified call stores (``cells``)."""
    mine, theirs = getattr(song, name), getattr(synthetic, name)
    if mine is None:
        return None
    out = dict(mine)
    code = name == "fetches"
    stored = song.cells or {}
    for a, v in (theirs or {}).items():
        if a in mine:
            if code:
                out[a] = tuple(sorted(set(mine[a]) | (set(v) & set(stored.get(a, ())))))
        elif a not in unproved and not song.reads(a, code):
            out[a] = tuple(v)
    return dict(sorted(out.items()))


def _stored(facts):
    """Every address a store of ``facts`` takes."""
    return frozenset().union(*(a for (_, store), a in facts.accesses.items() if store))


def _volatile_bytes(ranges):
    """The addresses of ``ranges`` (``(lo, hi)``)."""
    return frozenset(a for lo, hi in ranges for a in range(lo, min(hi, 0x10000)))


def unproven(song, synthesized):
    """``{pc: addresses}`` a synthetic call stores that no certified call of the song facts
    stores and that are not volatile: stores the certified runs never make, which the join
    leaves out (docs/synth.md#the-join); ``synthesized`` a :class:`Synthesized` or its
    ``facts``, which name no volatile memory."""
    syn = _synthetic(synthesized)
    if song.banks is not None:
        return banked._group((pc, a) for pc, _, a in banked.omitted(song, syn))
    volatile = synthesized.volatile if isinstance(synthesized, Synthesized) else ()
    held = _stored(song) | _volatile_bytes(volatile)
    out = {}
    for (pc, store), addrs in syn.accesses.items():
        left = addrs - held
        if store and left:
            out[pc] = frozenset(left)
    return dict(sorted(out.items()))


def _synthetic(synthesized):
    """The synthetic facts of a :class:`Synthesized` or of the facts themselves."""
    return synthesized.facts if isinstance(synthesized, Synthesized) else synthesized


def _proven_stores(sets, unproven_at):
    """``sets`` (``{(pc, store, ...): frozenset}``) without the stores ``unproven_at``
    (``{pc: addresses}``) names; for ``bases``, ``(base, index)`` pairs whose address it
    names."""
    out = {}
    for key, got in sets.items():
        pc, store = key[0], key[1]
        if store and pc in unproven_at:
            bad = unproven_at[pc]
            got = frozenset(
                x for x in got if (sum(x) & 0xFFFF if isinstance(x, tuple) else x) not in bad
            )
        if got:
            out[key] = got
    return out


def _all(song, syn):
    """The song facts with every one of the synthetic facts ``syn``, its stores among them,
    as synth's own frontier and proofs take them."""
    return _joined(song, syn, {}, _all_fetches(song, syn))


def _all_fetches(song, syn):
    """``fetches`` of the song facts with every synthetic value: a byte both bound holds
    both's values."""
    if song.fetches is None:
        return None
    out = dict(song.fetches)
    for a, v in (syn.fetches or {}).items():
        if a in out:
            out[a] = tuple(sorted(set(out[a]) | set(v)))
        elif not song.reads(a, True):
            out[a] = tuple(v)
    return dict(sorted(out.items()))


def join(song, synthesized):
    """The song facts with the synthetic ones (a :class:`Synthesized` or its ``facts``), for
    the paths a lifter takes (docs/synth.md#the-join): play stays proven by the song facts,
    whose records, per-state facts and cells are kept; code, edges, loads and the stores a
    certified call also makes are joined. A store only synthetic calls make
    (:func:`unproven`) is left out, so that it makes no byte variable."""
    syn = _synthetic(synthesized)
    if song.banks is not None:
        return banked.join(song, syn)
    bad = unproven(song, synthesized)
    every = frozenset().union(*bad.values())
    return _joined(song, syn, bad, _song_values(song, syn, "fetches", every))


def _joined(song, syn, bad, fetches):
    """The song facts with the synthetic facts ``syn`` but the stores ``bad`` names
    (:func:`unproven`), the joined ``fetches`` given."""
    every = frozenset().union(*bad.values())
    both = kept_scratch(song, syn), kept_scratch(syn, song)
    return dataclasses.replace(
        song,
        accesses=merge(song.accesses, _proven_stores(syn.accesses, bad)),
        executed=song.executed | syn.executed,
        edges=song.edges | syn.edges,
        slots=(
            None if song.slots is None else merge(song.slots, _proven_stores(syn.slots or {}, bad))
        ),
        bases=(
            None if song.bases is None else merge(song.bases, _proven_stores(syn.bases or {}, bad))
        ),
        cells=_song_values(song, syn, "cells", every),
        scratch=None if None in both else both[0] | both[1],
        fetches=fetches,
    )


def _facts(pc, runs, synthetic):
    """The :class:`~awhbitahl.facts.Facts` union of the synthetic states' facts, with
    no per-state facts and a record per run naming its state."""
    acc, slots, bases, cells, fetches = {}, {}, {}, {}, {}
    executed, edges, records = set(), set(), []
    for run, f in zip(runs, synthetic):
        acc, slots, bases = merge(acc, f.accesses), merge(slots, f.slots), merge(bases, f.bases)
        executed |= f.executed
        edges |= f.edges
        for into, got in ((cells, f.cells), (fetches, f.fetches)):
            for a, v in got.items():
                into[a] = tuple(sorted(set(into.get(a, ())) | set(v)))
        records.append(
            {
                "how": "synthetic",
                "side": list(run.side),
                "from": [str(run.source), run.call],
                "changed": [list(c) for c in run.changed],
                "ok": all(c["ok"] for c in f.certificates),
                "calls": sum(c["calls"] for c in f.certificates),
            }
        )
    return Facts(
        accesses=acc,
        executed=frozenset(executed),
        edges=frozenset(edges),
        proven={pc: "synthetic"} if runs else {},
        certificates=tuple(records),
        states=(),
        assumed=ASSUMED,
        slots=slots,
        bases=bases,
        state_slots=(),
        state_bases=(),
        cells=cells,
        scratch=_scratch(synthetic),
        fetches=fetches,
    )


def _scratch(synthetic):
    """The bytes some call of ``synthetic`` holds scratch that each call holds scratch too
    or never loads (:func:`~awhbitahl.facts.kept_scratch`)."""
    out = Facts(scratch=frozenset().union(*(f.scratch for f in synthetic)))
    for f in synthetic:
        out = Facts(scratch=kept_scratch(out, f))
    return out.scratch


def _closed(run):
    changed = ", ".join(
        f"${loc:04X}&{m:02X}={v:02X}" if loc < REG else f"{REGISTERS[loc][0]}&{m:02X}={v:02X}"
        for loc, m, v in run.changed
    )
    admitted = ", ".join(f"${q:04X} to ${a:04X}" for q, a in run.admitted)
    over = ", ".join(f"${a:04X} at ${q:04X} through ${b:04X}" for q, b, a in run.overreads)
    return (
        f"{run.source}#{run.call}: {changed}"
        + (f"; admits {admitted}" if admitted else "")
        + (f"; reads past the song set {over}" if over else "")
    )


def synth(
    states,
    pc,
    volatile,
    facts,
    *,
    objects=(),
    dispatch=(),
    tables=(),
    quiet=False,
    machine=None,
    verify=None,
):  # pylint: disable=too-many-arguments
    """The :class:`Synthesized` facts of entry ``pc`` for the frontier of ``facts``, the
    certified facts (:func:`awhbitahl.planned.certify`) of the song set ``states`` with
    ``volatile`` ranges, to a fixpoint: each accepted call's new code gives a new frontier.
    ``objects`` are the song set's memory objects (collections of addresses): a run may
    store anywhere in one play stores into; ``dispatch`` darc-cyty's dispatch tables give
    the patched transfers' targets, the entries a run may read; ``tables`` each load's table
    bytes, the song data among them a run may read there (docs/synth.md, *Objects and
    dispatch tables*)."""
    if facts.banks is not None or machine is not None:
        from awhbitahl import banksynth  # pylint: disable=import-outside-toplevel,cyclic-import

        if machine is None:
            raise ValueError("mapped synthesis requires the certificate's machine")
        return banksynth.solve(states, pc, tuple(volatile), facts, machine, verify, quiet)
    clock = _Clock()
    mems = [memory(s) for s in states]
    image = mems[0]
    with clock("situations"):
        sources = [
            _source(getattr(s, "label", i), m, pc, c, volatile)
            for i, (s, m, c) in enumerate(zip(states, mems, facts.certificates))
        ]
    bases = {}
    for (q, store, _), pairs in facts.bases.items():
        if not store:
            bases.setdefault(q, set()).update(pairs)
    for q, (base, entries) in dispatched(dispatch)[1].items():
        bases.setdefault(q, set()).update((base, i) for i in entries)
    played, rounds, memo = frozenset(), 0, M.Memo()
    while True:
        with clock("frontier"):
            dom = domain(
                states, facts, volatile, pc, objects, dispatch, tables, played, memo.solved
            )
        memo.begin(dom)
        done, runs, synthetic, more, explained, held = _rounds(
            _Context(
                image,
                pc,
                tuple(volatile),
                dom,
                {},
                dom.variable(),
                bases,
                tuple(dispatch),
                memo.runs,
                memo.handlers,
                memo.ways,
                frozenset(a << 16 | b for a, b in facts.edges),
            ),
            facts,
            mems,
            list(sources),
            clock,
            quiet,
            memo,
        )
        rounds += more
        stores = accesses_of(_facts(pc, runs, synthetic), True).values()
        song = frozenset(a for addrs in stores for a in addrs if _varied_unstored(dom, a)) - played
        if not song:
            break
        played |= song
    return Synthesized(
        _facts(pc, runs, synthetic),
        tuple(done[k] for k in sorted(done)),
        tuple(runs),
        rounds,
        facts,
        {k: round(v, 3) for k, v in clock.total.items()},
        tuple((lo, hi) for lo, hi in volatile),
        Evidence(bytes(image), pc, held, dom.init, dom.song.tobytes(), explained),
    )


def _varied_unstored(dom, a):
    """Whether byte ``a``, which an accepted run stores, is one no certified call stores that
    the domain varies: song data, or a byte of an object play stores into."""
    return bool(dom.song[a]) or (a in dom.held and not dom.written[a])


def _rounds(
    ctx, facts, mems, sources, clock, quiet, memo=None
):  # pylint: disable=too-many-locals,too-many-arguments,too-many-positional-arguments
    """Synth's rounds over the domain ``ctx.dom`` to a fixpoint: ``(done, runs, synthetic,
    rounds, explained, held)``, each side's :class:`Side`, the accepted runs, their facts, the
    rounds, each side not closed's :func:`~awhbitahl.synthexplain.record` and the stored bits."""
    image, pc, volatile, dom = mems[0], ctx.pc, ctx.volatile, ctx.dom
    done, runs, synthetic, taints, searches, rounds = {}, [], [], {}, {}, 0
    explained, memo = {}, memo or _fresh(dom)
    variable = memo.variable
    closings = []
    held, held_for = {**dom.held, **(dom.kept or {})}, 0
    while True:
        rounds += 1
        with clock("frontier"):
            joined = _all(facts, _facts(pc, runs, synthetic))
            executed, edges, fetches = joined.executed, joined.edges, joined.fetches
            args = proof_args(mems, joined, volatile, dom.stored | set(dom.kept or ()), dom.fixed)
            ran = (frozenset(executed), frozenset((a, tuple(v)) for a, v in fetches.items()))
            proved = (*ran, frozenset(edges), frozenset(args["stored"]), args["fixed"])
            if len(synthetic) != held_for:
                writes = accesses_of(joined, True)
                held = memo.solve(
                    (
                        "held",
                        *proved,
                        frozenset(args["reads"].items()),
                        frozenset(writes.items()),
                        frozenset(held.items()),
                    ),
                    lambda held=held, writes=writes: FR.stored_bits(
                        image,
                        executed,
                        edges,
                        [pc],
                        **args,
                        writes=writes,
                        start=held,
                        targets=dom.targets,
                    ),
                )
                held_for = len(synthetic)
            sides = FR.frontier(image, executed, edges, fetches, dom.targets)
            todo = [f for f in sides if f[:2] not in done or done[f[:2]].outcome in OUTCOMES[2:]]
            proof = FR.unreachable(
                image,
                executed,
                edges,
                [pc],
                held=held,
                **args,
                only={f[:2] for f in todo},
                targets=dom.targets,
            )
            if any(f.branch in dom.targets for f in todo):
                bound = memo.solve(
                    ("bound", *proved),
                    lambda: FR.stored_bits(
                        image, executed, edges, [pc], **{**args, "reads": None}, targets=dom.targets
                    ),
                )
                proof.update(_unheld(image, todo, bound, dom.targets))
        added, into = 0, K.preceding(joined.edges)
        varying = variable.copy()
        varying[list(fetches)] = True
        sides_bar = tqdm(todo, desc=f"synth round {rounds}", unit="side", disable=quiet)
        for f in sides_bar:
            key = (f.branch, f.target)
            sides_bar.set_postfix_str(f"${f.branch:04X}->${f.target:04X}")
            if key in edges:
                continue
            search = searches.setdefault(key, _Search(key, None, ctx))
            with clock("need", search.time):
                search.need = memo.need(
                    (f, *ran, frozenset(edges)),
                    lambda f=f: _need(image, executed, edges, f, fetches, memo.covers),
                )
            if key in proof:
                done[key] = Side(*key, "unreachable", proof[key], {}, {})
                explained[key] = synthexplain.record(
                    search, "unreachable", proof[key], image, _chain(image, search.need)
                )
                continue
            search, (run, got, closing) = _step(
                search, (closings, sources, ctx, taints, variable, (into, varying)), memo, clock
            )
            searches[key] = search
            if run is None:
                done[key] = Side(*key, *search.ended(), dict(search.tried), dict(search.time))
                explained[key] = synthexplain.record(
                    search, *done[key][2:4], image, _chain(image, search.need)
                )
                continue
            kinds = tuple(
                "register" if loc in REGISTERS else ctx.dom.kind(loc) for loc, _, _ in run.changed
            )
            run = run._replace(
                facts=got,
                round=rounds,
                kinds=kinds,
                admitted=search.admitted,
                overreads=search.overreads,
            )
            runs.append(run)
            synthetic.append(got)
            K.preceding(got.edges, into)
            closings.append(Closing(key, search.need.path, run.changed))
            added += 1
            why = _closed(run)
            if closing is not None:
                why += f", carried from ${closing.side[0]:04X}->${closing.side[1]:04X}"
            done[key] = Side(*key, "closed", why, dict(search.tried), dict(search.time))
            explained.pop(key, None)
            sources.append(_Call(("synthetic", len(runs) - 1), run.state, run.regs, pc))
            for other in sides:
                okey = (other.branch, other.target)
                if okey != key and okey in got.edges and okey not in edges:
                    edges = edges | {okey}
                    done[okey] = Side(
                        *okey, "closed", f"by the run closing ${f.branch:04X}", {}, {}
                    )
                    explained.pop(okey, None)
        if not added:
            break
    return done, runs, synthetic, rounds, explained, held


def _fresh(dom):
    memo = M.Memo()
    memo.begin(dom)
    return memo


def _step(search, at, memo, clock):
    """``(search, (run, facts, closing))``: ``search``'s side carried (:func:`_carry`) else
    searched (:func:`_search`) from ``at`` (the closings, sources, context, taints, variable
    mask, and the :func:`.synthconstant.preceding` code with the bytes that vary in it), or the
    step an earlier pass took where :class:`.synthmemo.Memo` finds nothing it read changed,
    searched on over the sources it had not seen."""
    closings, sources, ctx, taints, variable, code = at
    copies = tuple(
        c
        for c in closings
        if memo.copy((c, search.side), lambda c=c: copy_of(ctx.image, c, search.side) is not None)
    )
    inputs = (search.need, copies, M.frozen(ctx.entry_regs))
    sigs = tuple(_signature(s) for s in sources)
    step, more = memo.reuse(
        search.side, inputs, sigs, lambda sig, cls: _retaint(sources, sig, cls, ctx, memo)
    )
    asked, read, start = {}, {}, search.sources
    if step is not None:
        search = M.snapshot(step.after)
        search.ctx = ctx
        ctx.entry_regs.clear()
        ctx.entry_regs.update({k: set(v) for k, v in step.regs.items()})
        if not more:
            return search, step.found
        asked.update(step.asked)
        read.update(step.read)
        start = step.start
    watched = ctx._replace(dom=M.Watched(ctx.dom, asked))
    search.ctx = watched
    try:
        run, got, closing = (
            (None, None, None) if more else _carry(search, closings, sources, watched, clock)
        )
        if run is None:
            run, got = _search(
                search, sources, watched, (taints, variable, memo, read, code), clock
            )
    finally:
        search.ctx, search.where = ctx, {}
    regs = {k: frozenset(v) for k, v in ctx.entry_regs.items()}
    memo.keep(
        search.side,
        M.Step(
            inputs,
            start,
            sigs[start : search.sources],
            run is not None,
            sigs if copies else None,
            asked,
            read,
            (run, got, closing),
            M.snapshot(search),
            regs,
        ),
    )
    return search, (run, got, closing)


def _retaint(sources, sig, cls, ctx, memo):
    """The taint now of class ``cls`` of the source with signature ``sig``, or None."""
    src = next((s for s in sources if _signature(s) == sig), None)
    if src is None:
        return None
    return _situation_taint(src, cls, src.situation(cls), ctx, memo.variable, memo)[0]


def _signature(src):
    if not hasattr(src, "signature"):
        src.signature = M.signature(src)
    return src.signature


def _unheld(image, sides, held, targets):
    """``{(branch, target): why}``: the sides of ``sides`` a patched ``JMP`` or ``JSR`` of
    ``targets`` would take where an operand byte holds the target's, which the stored bits
    ``held`` never let it hold: :func:`cloudchaymber.frontier.stored_bits` by the code alone,
    no certified reads or writes taken, so a dominating guard of the table's index bounds it."""
    out = {}
    for f in sides:
        q = f.branch
        if f.target not in targets.get(q, ()) or OPCODES[image[q]][1] != "abs":
            continue
        for a, v in (((q + 1) & 0xFFFF, f.target & 0xFF), ((q + 2) & 0xFFFF, f.target >> 8)):
            if a in held and not held[a] >> v & 1:
                out[(q, f.target)] = f"operand ${a:04X} never holds ${v:02X}"
                break
    return out


def report(got):
    """JSON-ready: the counts per outcome, the seconds per phase, and each side with its
    outcome, reason, tries and seconds per phase."""
    counts = dict.fromkeys(OUTCOMES, 0)
    for s in got.sides:
        counts[s.outcome] += 1
    return {
        "rounds": got.rounds,
        "counts": counts,
        "time": got.time,
        "runs": len(got.runs),
        "sides": [
            {
                "branch": f"${s.branch:04X}",
                "target": f"${s.target:04X}",
                "outcome": s.outcome,
                "why": s.why,
                "tried": s.tried,
                "time": {k: round(v, 3) for k, v in s.time.items()},
            }
            for s in got.sides
        ],
    }


def explain(synthesized, pc, target):
    """The :class:`~awhbitahl.synthexplain.Explanation` of the frontier side from branch
    ``pc`` to ``target`` of ``synthesized``: why it ends as it does, its condition's operands
    with their domains and stores, and the certificates' call scope."""
    if synthesized.song.banks is not None:
        return synthesized.evidence.records[pc, target]
    return synthexplain.explain(synthesized, pc, target, _all(synthesized.song, synthesized.facts))
