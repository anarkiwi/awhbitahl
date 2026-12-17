"""Synthetic run facts: the branch sides the song set leaves unrun, taken from certified calls'
entries with only the bits each side needs changed, each accepted call certified.
Every frontier side ends closed, unreachable, needing a byte no state reads, or open
(docs/synth.md)."""

import dataclasses
import functools
import operator
import time
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
from cloudchaymber import frontier as FR
from cloudchaymber import masks
from cloudchaymber.flow.lattice import ByteSet
from cloudchaymber.flow.memory import INDEXED
from cloudchaymber.isa import OPCODES
from jennings.memory import NativeMemory
from tqdm import tqdm

from awhbitahl import components as C
from awhbitahl import facts as F
from awhbitahl import runfacts as R
from awhbitahl.facts import MAX_CYCLES, Facts, footprint, kept_scratch, merge
from awhbitahl.native import REG, Learner, mpu_of

__all__ = [
    "ASSUMED",
    "OUTCOMES",
    "Domain",
    "Run",
    "Side",
    "Synthesized",
    "domain",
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
REGISTERS = {
    REG + 1: ("x", None),
    REG + 2: ("y", None),
    REG + 8: ("p", 0),
    REG + 9: ("p", 1),
    REG + 10: ("p", 2),
    REG + 11: ("p", 3),
    REG + 13: ("p", 6),
    REG + 14: ("p", 7),
}
_ROOT_REGS = {"X": REG + 1, "Y": REG + 2, "C": REG + 8, "Z": REG + 9, "I": REG + 10}
_ROOT_REGS.update({"D": REG + 11, "V": REG + 13, "N": REG + 14})
TIERS = 3
_NO_DATA = ("imm", "impl", "acc", "rel")
#: The phases :func:`synth` times.
PHASES = ("need", "situations", "candidates", "runs", "certification", "frontier")
_READS = "reads outside the song set"
_MISSES = "does not take the side"
_STORES = "stores outside the song set's objects"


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
    p)``, ``changed`` ``((loc, mask, value), ...)``; ``state`` the image certified from."""

    side: tuple
    source: object
    call: int
    regs: tuple
    changed: tuple
    state: bytes


class Synthesized(NamedTuple):
    """:func:`synth`'s result: ``facts`` what the accepted states' certified calls give,
    ``sides`` a :class:`Side` per frontier side, ``runs`` the accepted :class:`Run`,
    ``rounds`` the frontiers tried, ``song`` the song set's facts and ``time`` the seconds
    spent per phase (:data:`PHASES`)."""

    facts: Facts
    sides: tuple
    runs: tuple
    rounds: int
    song: Facts
    time: dict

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


class Domain(NamedTuple):
    """What a synthetic state may change (:func:`domain`): ``held`` each stored byte's values,
    ``song`` the song data init leaves alone, ``init`` the values of the init-only bytes the
    states disagree on, ``fixed`` the init-only bytes every state holds alike, the song
    set's footprint, ``storable`` the bytes a synthetic run may store outside the stack
    page and the volatile ranges, and ``targets`` ``{pc: targets}`` the patched transfers'
    targets of the dispatch tables."""

    stored: frozenset
    held: dict
    song: np.ndarray
    init: dict
    fixed: frozenset
    loaded: np.ndarray
    written: np.ndarray
    reach: dict
    volatile: np.ndarray
    storable: np.ndarray
    targets: dict

    def variable(self):
        """The addresses a synthetic state may change, as ascending ranges."""
        mask = self.song.copy()
        mask[sorted(set(self.stored) | set(self.init))] = True
        return [range(lo, hi + 1) for lo, hi in F.runs(mask)]

    def values(self, a, cur, bits):
        """The values but ``cur`` byte ``a`` may take that differ from it in ``bits`` only."""
        if a in self.init:
            pool = self.init[a]
        elif a in self.held:
            pool = ByteSet.values(self.held[a])
        elif self.song[a]:
            pool = range(256)
        else:
            return []
        keep = ~bits & 0xFF
        return [v for v in pool if v != cur and (v ^ cur) & keep == 0]

    def holds(self, a, v):
        """Whether byte ``a`` may take value ``v`` (:meth:`values` with every bit free, and
        its current value)."""
        if a in self.init:
            return v in self.init[a]
        if a in self.held:
            return bool(self.held[a] >> v & 1)
        return bool(self.song[a])

    def kind(self, a):
        """``stored``, ``init-only``, ``song data`` or ``fixed``."""
        if a in self.init:
            return "init-only"
        if a in self.held:
            return "stored"
        return "song data" if self.song[a] else "fixed"


def _mem(state):
    """The address space of a start state: a :class:`~awhbitahl.provenance.State` or bytes."""
    return bytes(getattr(state, "memory", state))[:0x10000]


def _base(image, q):
    """The key a load at ``q`` shares its song reach under: an indexed or indirect load's
    index register and base operand, else its instruction."""
    mode = OPCODES[image[q]][1]
    if mode in INDEXED or mode in ("indx", "indy"):
        lo, hi = image[(q + 1) & 0xFFFF], image[(q + 2) & 0xFFFF]
        return (mode, lo | hi << 8 if mode in ("absx", "absy") else lo)
    return ("at", q)


def _sites(facts, store):
    """``{pc: addresses}`` of the loads (or stores) of ``facts``."""
    return {q: frozenset(a) for (q, w), a in facts.accesses.items() if w == store}


def _proof_args(mems, facts, volatile, stored, fixed):
    """The arguments :func:`cloudchaymber.frontier.unreachable` and ``stored_bits`` share."""
    return {
        "stored": stored,
        "volatile": tuple(volatile),
        "fetches": {a: tuple(v) for a, v in facts.fetches.items()},
        "states": mems[1:],
        "fixed": fixed,
        "reads": _sites(facts, False),
    }


def _storable(written, keep, objects):
    """The mask of the bytes play stores (``written``) and of every object of ``objects``
    (collections of addresses) holding one it stores outside the stack page and the
    volatile ranges (``keep`` false)."""
    out, own = written.copy(), written & keep
    for o in objects:
        at = np.fromiter(o, np.int64) & 0xFFFF
        if at.size and own[at].any():
            out[at] = True
    return out


def _mates(written, keep, objects):
    """``{byte: {stored bytes}}``: each byte play never stores of an object of ``objects``
    holding bytes it stores (outside the stack page and the volatile ranges, ``keep``
    false), with those bytes."""
    own, out = written & keep, {}
    for o in objects:
        at = np.unique(np.fromiter(o, np.int64) & 0xFFFF)
        mine = at[own[at]]
        if mine.size:
            for a in at[~own[at] & keep[at]].tolist():
                out.setdefault(a, set()).update(mine.tolist())
    return out


def _dispatched(dispatch):
    """``(targets, reads)`` of darc-cyty's dispatch tables ``dispatch``: ``{pc: targets}``
    of each patched transfer, and ``{load pc: (base, entries)}`` of each load its operand
    takes, its entries within its table's extent."""
    targets, reads = {}, {}
    for d in dispatch:
        targets.setdefault(d["pc"], set()).update(d["targets"])
        for q, base, _, _ in d["loads"]:
            reads.setdefault(q, (base, set()))[1].update(d["entries"])
    return {k: sorted(v) for k, v in targets.items()}, reads


def domain(states, facts, volatile, pc, objects=(), dispatch=()):
    """The :class:`Domain` of the song set ``states`` (start states, the first the image)
    whose certified facts of entry ``pc`` are ``facts``; ``objects`` the memory objects
    (collections of addresses) a run may store into where play stores into them, their
    bytes play never stores variable over the values of those it does; ``dispatch``
    darc-cyty's dispatch tables (docs/synth.md, *Objects and dispatch tables*)."""
    mems = [_mem(s) for s in states]
    loaded, written, code = footprint(facts, mems[0])
    vol = masks.mask(volatile)
    keep = ~vol
    keep[C.STACK.start : C.STACK.stop] = False
    at = np.stack([np.frombuffer(m, np.uint8) for m in mems])
    differ = (at != at[0]).any(axis=0)
    by_init = set(np.flatnonzero(differ).tolist())
    for s in states:
        by_init.update(getattr(s, "stored", None) or ())
    song = loaded & ~written & ~code & keep
    song[sorted(by_init)] = False
    mates = {a: m for a, m in _mates(written, keep, objects).items() if not song[a]}
    stored = frozenset(np.flatnonzero(written & keep).tolist()) | frozenset(mates)
    init_only = [a for a in sorted(by_init) if keep[a] and a not in stored and not code[a]]
    init = {a: tuple(sorted(set(at[:, a].tolist()))) for a in init_only if differ[a]}
    fixed = frozenset(a for a in init_only if not differ[a])
    targets, reads = _dispatched(dispatch)
    held = FR.stored_bits(
        mems[0],
        facts.executed,
        facts.edges,
        [pc],
        **_proof_args(mems, facts, volatile, stored, fixed),
        writes=_sites(facts, True),
        targets=targets,
    )
    for a, mine in mates.items():
        held[a] = held.get(a, 0) | functools.reduce(operator.or_, (held.get(b, 0) for b in mine))
    reach = {}
    for q, addrs in _sites(facts, False).items():
        reach.setdefault(_base(mems[0], q), set()).update(addrs)
    for q, (base, entries) in reads.items():
        reach.setdefault(_base(mems[0], q), set()).update((base + i) & 0xFFFF for i in entries)
    reach = {k: frozenset(v) for k, v in reach.items()}
    room = _storable(written, keep, objects)
    return Domain(stored, held, song, init, fixed, loaded, written, reach, vol, room, targets)


def _machine(mem, regs):
    m = mpu_of(NativeMemory(mem))
    m.mpu.x, m.mpu.y, m.mpu.p = regs
    return m


def _run(mem, regs, pc):
    """``(pcs, log, returned)`` of one call of ``pc`` from ``mem`` and ``regs``."""
    m = _machine(mem, regs)
    trace, log = m.run_to_rts_accesses(pc, 0, MAX_CYCLES)
    return np.asarray(trace.pc, np.int64), np.asarray(log, np.int64), m.pc == 2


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


def _paged(log, n, counts):
    """``(starts, ends, owner)`` of a log of ``n`` calls' accesses, ``counts`` per call."""
    counts = np.asarray(counts, np.int64)
    ends = np.cumsum(counts)
    return ends - counts, ends, np.repeat(np.arange(n, dtype=np.int64), counts)


class _Source:
    """A start state's certified calls as situations: the census of its certificate's calls
    holds each class's first call's entry state, restored on demand, and one native pass
    gives every class's data accesses; also the registers calls are entered with."""

    def __init__(self, label, mem, pc, calls):
        self.label, self.pc = label, pc
        ran = C.Calls(mem, pc, list(REGISTERS), max_cycles=MAX_CYCLES).run(max(calls, 1))
        self.census, self.m = ran.census, C.machine(mem)
        rows = ran.rows()
        self.regs = {loc: set(rows[:, k].tolist()) for k, loc in enumerate(REGISTERS)}
        n = self.census.classes
        _, log, counts = self.m.class_accesses(self.census, pc, 0, MAX_CYCLES, n)
        self.log = log.astype(np.int64)
        self.pcs = self.log >> 17
        self.starts, self.ends, self.owner = _paged(self.log, n, counts)
        self.traced = None

    def accesses(self, cls):
        """The access log of class ``cls``'s first call."""
        return self.log[self.starts[cls] : self.ends[cls]]

    def reaching(self, pcs, branch):
        """The classes whose call makes a data access at one of ``pcs``, or with none given,
        executes ``branch``."""
        if pcs:
            return np.unique(self.owner[np.isin(self.pcs, sorted(pcs))]).tolist()
        if self.traced is None:
            ran = []
            for cls in range(self.census.classes):
                self.m.restore(self.census, cls)
                ran.append(np.asarray(self.m.run_to_rts_traced(self.pc, 0, MAX_CYCLES).pc))
            sizes = [len(r) for r in ran]
            self.traced = (
                np.concatenate(ran) if ran else np.zeros(0, np.uint16),
                np.repeat(np.arange(len(ran), dtype=np.int64), sizes),
            )
        pcs, owner = self.traced
        return np.unique(owner[pcs == branch]).tolist()

    def _entry(self, cls):
        """The machine's memory and ``(x, y, p)`` restored to class ``cls``'s entry."""
        self.m.restore(self.census, cls)
        return self.m.mpu.memory, (self.m.mpu.x, self.m.mpu.y, self.m.mpu.p)

    def peek(self, cls, locs):
        """The values of ``locs`` (addresses and register locations) at class ``cls``'s
        entry."""
        mem, regs = self._entry(cls)
        return [_value(mem, regs, loc) for loc in locs]

    def situation(self, cls):
        """``(mem, (x, y, p))`` at the entry of class ``cls``'s first call."""
        mem, regs = self._entry(cls)
        return bytes(mem)[:0x10000], regs


class _Call:
    """An accepted synthetic state as a source: its one certified call."""

    def __init__(self, label, mem, regs, pc):
        self.label, self.mem, self.state_regs = label, mem, regs
        pcs, self.log, _ = _run(mem, regs, pc)
        self.starts, self.ends, self.owner = _paged(self.log, 1, [self.log.size])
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
            return [0] if np.isin(self.log >> 17, sorted(pcs)).any() else []
        return [0] if branch in self.executed else []

    def peek(self, cls, locs):  # pylint: disable=unused-argument
        return [_value(self.mem, self.state_regs, loc) for loc in locs]

    def situation(self, cls):  # pylint: disable=unused-argument
        return self.mem, self.state_regs


class _Context(NamedTuple):
    image: bytes
    pc: int
    volatile: tuple
    dom: Domain
    entry_regs: dict
    variable: list
    bases: dict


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


def _reach_pcs(image, need):
    """The instructions of the side's chain that access data after its last branch whose way
    the side does not need: a call that makes one of their accesses reaches the branch, or
    takes a branch of the chain the other way, which the side's cubes then take its way."""
    path, ways = list(need.path[:-1]), {c[0] for c in need.conditions}
    for k in range(len(path) - 1, -1, -1):
        if OPCODES[image[path[k]]][1] == "rel" and path[k] not in ways:
            path = path[k + 1 :]
            break
    return {q for q in path if OPCODES[image[q]][1] not in _NO_DATA}


class _Search:
    """The candidates tried on one side, what refused them, and the time spent per phase."""

    def __init__(self, side, need, ctx):
        self.side, self.need, self.ctx = side, need, ctx
        self.tried = dict.fromkeys(
            ("situations", "keys", "untainted", "candidates", "certified"), 0
        )
        self.refused, self.unread, self.keys, self.sources = {}, set(), set(), 0
        self.time = {}

    def refuse(self, why, addrs=()):
        self.refused[why] = self.refused.get(why, 0) + 1
        self.unread.update(addrs)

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
        flipped one at a time and together; 2, a relation's other roots over their values."""
        if k == 0:
            return self._solved(mem, regs, log) + self._indexed(mem, regs, log)
        if k == 1:
            bits = taint().get(self.side[0], {})
            if not bits:
                self.tried["untainted"] += 1
            return [c for loc, b in sorted(bits.items()) for c in self._flips(loc, mem, regs, b)]
        return self._related(mem, regs, log)

    def _locs(self, log):
        """The value roots' entry locations in this situation (:meth:`_entry`)."""
        values = [r for r in self.need.roots if "value" in r.uses]
        return [self._entry(self._loc(r, log), log) for r in values]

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
            covers = self.need.relation.get(cur, ())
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
                cover = self.need.relation.get(tuple(key), ())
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
        out, writers = [], {}
        for ar in (r for r in self.need.roots if "address" in r.uses):
            at = self._entry(self._loc(ar, log), log)
            if at is None:
                continue
            cur = int(_value(mem, regs, at))
            for b, i in sorted(pairs):
                entry = (b + i) & wrap
                if b not in now or entry == here or not self._may(at, cur, i, regs):
                    continue
                if entry not in writers:
                    writers[entry] = _writer(log, entry)
                if writers[entry] is not None:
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
        out = []
        for ar in (r for r in self.need.roots if "address" in r.uses):
            at = self._entry(self._loc(ar, log), log)
            if at is None:
                continue
            cur = int(_value(mem, regs, at))
            for i in sorted(common):
                if i == cur or not self._may(at, cur, i, regs):
                    continue
                entries = [(b + i) & wrap for b, wrap, _ in tables]
                if any(_writer(log, e) is not None for e in entries):
                    continue
                vals = [int(mem[e]) for e in entries]
                cover = self.need.relation.get(tuple(vals[1:]), ())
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
        return _ROOT_REGS.get(root.at) if root.kind == "register" else None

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

    def attempt(self, mem, regs, changes, clock):
        """``(state, regs, facts)`` where ``changes`` on the situation give a call that takes
        the side, returns, loads no volatile byte and reads and stores only where the song set
        does, its one call then certified; else None, the refusal noted."""
        self.tried["candidates"] += 1
        mem, regs = _apply(mem, regs, changes)
        with clock("runs", self.time):
            pcs, log, returned = _run(mem, regs, self.ctx.pc)
            ok = self._checked(pcs, log, returned)
        if not ok:
            return None
        self.tried["certified"] += 1
        with clock("certification", self.time):
            try:
                facts = R.certify_call(mem, self.ctx.pc, self.ctx.volatile, regs)
            except R.Unproven as e:
                self.refuse(f"not certified ({str(e).split(':', maxsplit=1)[0]})")
                return None
        return mem, regs, facts

    def _checked(self, pcs, log, returned):
        """Whether the call takes the side, returns, loads no volatile byte, loads only where
        the song set does at the same base and stores only where it does; else the first
        refusal noted."""
        if not _takes(pcs, *self.side):
            self.refuse(_MISSES)
            return False
        if not returned:
            self.refuse("does not return within the cycle budget")
            return False
        dom, image = self.ctx.dom, self.ctx.image
        at, store, ea = log >> 17, log >> 16 & 1, log & 0xFFFF
        stack = (ea >= C.STACK.start) & (ea < C.STACK.stop)
        loads = (store == 0) & ~stack
        if dom.volatile[ea[loads]].any():
            self.refuse("loads a volatile address")
            return False
        bad = set()
        for q, a in set(zip(at[loads].tolist(), ea[loads].tolist())):
            if dom.storable[a]:
                continue
            reach = dom.reach.get(_base(image, q))
            if a not in reach if reach is not None else not (dom.loaded[a] or dom.written[a]):
                bad.add(a)
        if bad:
            self.refuse(_READS, bad)
            return False
        stores = ea[(store == 1) & ~stack]
        if (~(dom.storable[stores] | dom.volatile[stores])).any():
            self.refuse(_STORES)
            return False
        return True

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


def _writer(log, loc):
    """The instruction that last stores ``loc`` in the call before its first load, else
    None."""
    mine = np.flatnonzero(log & 0xFFFF == loc)
    store = log[mine] >> 16 & 1
    reads = mine[store == 0]
    first = reads[0] if reads.size else len(log)
    wrote = mine[(store == 1) & (mine < first)]
    return int(log[wrote[-1]] >> 17) if wrote.size else None


def _keys(src, classes, values, needed):
    """``[(key, cls)]`` per class of ``classes``: per value root, its location (a load
    root's last address read), the instruction that last stores it in the call before it is
    first read, and where none does, its ``needed`` bits at entry."""
    if len(classes) == 0:
        return []
    owner, log = src.owner, src.log
    pos = np.arange(log.size)
    pcs, store, addr = log >> 17, log >> 16 & 1, log & 0xFFFF
    count = len(src.starts)
    cols = []
    for root, mask in zip(values, needed):
        loc = np.full(count, -1, np.int64)
        if root.kind in ("cell", "operand"):
            loc[:] = root.at
        elif root.kind == "load":
            mine = (pcs == root.pc) & (store == 0)
            last = np.full(count, -1, np.int64)
            np.maximum.at(last, owner[mine], pos[mine])
            loc[last >= 0] = addr[last[last >= 0]]
        elif root.kind == "register":
            loc[:] = _ROOT_REGS.get(root.at, -1)
        writer = np.full(count, -1, np.int64)
        if ((loc >= 0) & (loc < REG)).any():
            hit = addr == loc[owner]
            first = np.full(count, log.size, np.int64)
            np.minimum.at(first, owner[hit & (store == 0)], pos[hit & (store == 0)])
            before = hit & (store == 1) & (pos < first[owner])
            last = np.full(count, -1, np.int64)
            np.maximum.at(last, owner[before], pos[before])
            writer[last >= 0] = pcs[last[last >= 0]]
        cols.append((loc, writer, mask))
    out = []
    for cls in classes:
        peek = [k for k, (loc, w, _) in enumerate(cols) if w[cls] < 0 <= loc[cls]]
        got = dict(zip(peek, src.peek(cls, [int(cols[k][0][cls]) for k in peek]) if peek else ()))
        key = tuple(
            (int(loc[cls]), int(w[cls]), int(got[k]) & m if k in got else None)
            for k, (loc, w, m) in enumerate(cols)
        )
        out.append((key, cls))
    return out


def _search(search, sources, ctx, taints, clock):
    """``(run, facts)``: the first run ``search`` accepts from the situations of the
    ``sources`` it has not tried, else ``(None, None)``. Source by source and tier by tier
    (:meth:`_Search.tier`), each situation's first change is tried before any's second."""
    for src in sources[search.sources :]:
        with clock("situations", search.time):
            reps = search.situations(src)
        for loc, v in src.regs.items():
            ctx.entry_regs.setdefault(loc, set()).update(v)
        sits = []
        for cls in reps:
            with clock("situations", search.time):
                sits.append((cls, *src.situation(cls), src.accesses(cls)))
        seen = set()
        for k in range(TIERS):
            tries = []
            for cls, mem, regs, log in sits:
                with clock("candidates", search.time):
                    cands = search.tier(
                        k, mem, regs, log, _tainted(search, src, cls, mem, regs, ctx, taints)
                    )
                tries.append((cls, mem, regs, [c for c in cands if (cls, c) not in seen]))
                seen.update((cls, c) for c in cands)
            got = _attempts(search, tries, clock)
            if got is not None:
                cls, ch, (state, after, facts) = got
                search.sources = sources.index(src) + 1
                return Run(search.side, src.label, cls, after, ch, state), facts
    search.sources = len(sources)
    return None, None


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
    computed once per situation."""

    def get():
        if (src.label, cls) not in taints:
            taints[(src.label, cls)] = _taint(mem, regs, ctx.pc, ctx.variable)
        return taints[(src.label, cls)]

    return get


def _value(mem, regs, loc):
    if loc < REG:
        return mem[loc]
    if loc not in REGISTERS:
        return 0
    r, bit = REGISTERS[loc]
    v = regs["xyp".index(r)]
    return v if bit is None else v >> bit & 1


def _song_values(song, synthetic, name):
    """The value sets ``name`` of the song facts, with the synthetic facts' values for each
    byte the song facts neither bound nor read; for ``fetches``, a byte both bound holds the
    values of both, since every form a certified call fetched is code that runs."""
    mine, theirs = getattr(song, name), getattr(synthetic, name)
    if mine is None:
        return None
    out = dict(mine)
    code = name == "fetches"
    for a, v in (theirs or {}).items():
        if a in mine:
            if code:
                out[a] = tuple(sorted(set(mine[a]) | set(v)))
        elif not song.reads(a, code):
            out[a] = tuple(v)
    return dict(sorted(out.items()))


def join(song, synthesized):
    """The song facts with the synthetic ones (a :class:`Synthesized` or its ``facts``), for
    the paths a lifter takes (docs/synth.md#the-join): play stays proven by the song facts,
    whose records, per-state facts and cells are kept; code, edges and accesses are joined."""
    syn = synthesized.facts if isinstance(synthesized, Synthesized) else synthesized
    both = kept_scratch(song, syn), kept_scratch(syn, song)
    return dataclasses.replace(
        song,
        accesses=merge(song.accesses, syn.accesses),
        executed=song.executed | syn.executed,
        edges=song.edges | syn.edges,
        slots=None if song.slots is None else merge(song.slots, syn.slots or {}),
        bases=None if song.bases is None else merge(song.bases, syn.bases or {}),
        cells=_song_values(song, syn, "cells"),
        scratch=None if None in both else both[0] | both[1],
        fetches=_song_values(song, syn, "fetches"),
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
    return f"{run.source}#{run.call}: {changed}"


def synth(states, pc, volatile, facts, *, objects=(), dispatch=(), quiet=False):
    """The :class:`Synthesized` facts of entry ``pc`` for the frontier of ``facts``, the
    certified facts (:func:`awhbitahl.runfacts.certify`) of the song set ``states`` with
    ``volatile`` ranges, to a fixpoint: each accepted call's new code gives a new frontier.
    ``objects`` are the song set's memory objects (collections of addresses): a run may
    store anywhere in one play stores into; ``dispatch`` darc-cyty's dispatch tables give
    the patched transfers' targets, the entries a run may read (docs/synth.md, *Objects and
    dispatch tables*)."""
    clock = _Clock()
    mems = [_mem(s) for s in states]
    with clock("frontier"):
        image, dom = mems[0], domain(states, facts, volatile, pc, objects, dispatch)
    with clock("situations"):
        sources = [
            _Source(getattr(s, "label", i), m, pc, c["calls"])
            for i, (s, m, c) in enumerate(zip(states, mems, facts.certificates))
        ]
    bases = {}
    for (q, store, _), pairs in facts.bases.items():
        if not store:
            bases.setdefault(q, set()).update(pairs)
    for q, (base, entries) in _dispatched(dispatch)[1].items():
        bases.setdefault(q, set()).update((base, i) for i in entries)
    ctx = _Context(image, pc, tuple(volatile), dom, {}, dom.variable(), bases)
    done, runs, synthetic, taints, searches, rounds = {}, [], [], {}, {}, 0
    held, held_for = dom.held, 0
    while True:
        rounds += 1
        with clock("frontier"):
            joined = join(facts, _facts(pc, runs, synthetic))
            executed, edges, fetches = joined.executed, joined.edges, joined.fetches
            args = _proof_args(mems, joined, volatile, dom.stored, dom.fixed)
            if len(synthetic) != held_for:
                held = FR.stored_bits(
                    image,
                    executed,
                    edges,
                    [pc],
                    **args,
                    writes=_sites(joined, True),
                    start=held,
                    targets=dom.targets,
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
        added = 0
        sides_bar = tqdm(todo, desc=f"synth round {rounds}", unit="side", disable=quiet)
        for f in sides_bar:
            key = (f.branch, f.target)
            sides_bar.set_postfix_str(f"${f.branch:04X}->${f.target:04X}")
            if key in edges:
                continue
            if key in proof:
                done[key] = Side(*key, "unreachable", proof[key], {}, {})
                continue
            search = searches.setdefault(key, _Search(key, None, ctx))
            with clock("need", search.time):
                search.need = FR.need(image, executed, edges, f, fetches=fetches)
            run, got = _search(search, sources, ctx, taints, clock)
            if run is None:
                done[key] = Side(*key, *search.ended(), dict(search.tried), dict(search.time))
                continue
            runs.append(run)
            synthetic.append(got)
            added += 1
            done[key] = Side(*key, "closed", _closed(run), dict(search.tried), dict(search.time))
            sources.append(_Call(("synthetic", len(runs) - 1), run.state, run.regs, pc))
            for other in sides:
                okey = (other.branch, other.target)
                if okey != key and okey in got.edges and okey not in edges:
                    edges = edges | {okey}
                    done[okey] = Side(
                        *okey, "closed", f"by the run closing ${f.branch:04X}", {}, {}
                    )
        if not added:
            break
    return Synthesized(
        _facts(pc, runs, synthetic),
        tuple(done[k] for k in sorted(done)),
        tuple(runs),
        rounds,
        facts,
        {k: round(v, 3) for k, v in clock.total.items()},
    )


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
