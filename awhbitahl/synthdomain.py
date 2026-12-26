"""What a synthetic state of a song set may change, and where its runs may load and store:
the song set's footprint, its stored bytes' values and the bounds of its memory model
(docs/synth.md, *What a synthetic state may change*)."""

import functools
import operator
from typing import NamedTuple

import numpy as np
from cloudchaymber import frontier as FR
from cloudchaymber import masks
from cloudchaymber.flow.lattice import ByteSet
from cloudchaymber.flow.memory import INDEXED
from cloudchaymber.isa import OPCODES, s8

from awhbitahl import components as C
from awhbitahl.facts import footprint
from awhbitahl.layout import flat
from awhbitahl.native import Bounds, Values

__all__ = [
    "Domain",
    "base_key",
    "dispatched",
    "domain",
    "memory",
    "proof_args",
    "accesses_of",
    "selected",
]


class Domain(NamedTuple):
    """What a synthetic state may change (:func:`domain`): ``held`` each stored byte's values,
    ``song`` the song data init leaves alone, ``init`` the values of the init-only bytes the
    states disagree on, ``fixed`` the init-only bytes every state holds alike, the song
    set's footprint, ``storable`` the bytes a synthetic run may store outside the stack
    page and the volatile ranges, ``targets`` ``{pc: targets}`` the patched transfers'
    targets of the dispatch tables, ``constant`` the bytes play never stores that every
    state holds alike outside the stack page and the volatile ranges, ``code`` the song set's
    instruction bytes, ``pointers`` the dispatch tables' bytes (:func:`_pointers`) and ``kept``
    the values of the played bytes no certified call stores, stored for the proof only;
    ``owned`` the bytes of every object and table extent."""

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
    constant: np.ndarray
    code: np.ndarray
    pointers: np.ndarray = None
    kept: dict = None
    owned: np.ndarray = None

    def unmet(self):
        """The volatile bytes no certified call loads: a run loads none of them."""
        return self.volatile & ~self.loaded

    def variable(self):
        """The addresses a synthetic state may change, as ascending ranges."""
        mask = self.song.copy()
        mask[sorted(set(self.stored) | set(self.init))] = True
        return [range(lo, lo + n) for lo, n in masks.runs(mask)]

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

    def native(self):
        """:meth:`values` of every byte as :class:`~awhbitahl.native.Values`."""
        of = self.song.astype(np.uint32)
        rows = {ByteSet.top: 1}
        for a, held in self.held.items():
            of[a] = rows.setdefault(held, len(rows) + 1)
        for a, values in self.init.items():
            of[a] = rows.setdefault(sum(1 << v for v in set(values)), len(rows) + 1)
        return Values(of.tobytes(), b"".join(row.to_bytes(32, "little") for row in rows))

    def bounds(self, image, bases):
        """Where a synthetic run of ``image`` may load, as :class:`~awhbitahl.native.Bounds`:
        a load by its instruction's song reach (:func:`base_key`), and the bytes left alone:
        fixed, no code, volatile, stack, table or object byte, none a song loads or play
        stores; and the ``bases`` (``{instruction: {(base, index)}}``) the song set reads
        through."""
        modes = [OPCODES[o][1] if o in OPCODES else "" for o in range(256)]
        code = np.frombuffer(image, np.uint8, 0x10000)
        base = np.roll(code, -1) | np.roll(code, -2).astype(np.int64) << 8
        met = self.loaded | self.written
        left = ~(self.song | met | self.volatile | self.code)
        for mask in (self.pointers, self.owned):
            if mask is not None:
                left &= ~mask
        left[sorted({*self.init, *self.held, *(self.kept or ())})] = False
        left[C.STACK.start : C.STACK.stop] = False
        named = np.array([m in ("zp", "abs") for m in modes])[code]
        marks = np.zeros(0x10000, np.uint8)
        for mark, mask in (
            (Bounds.VOLATILE, self.unmet()),
            (Bounds.STORABLE, self.storable),
            (Bounds.CONSTANT, self.constant),
            (Bounds.MET, met),
            (Bounds.LEFT, left),
            (Bounds.NAMED, named),
        ):
            marks[mask] |= mark
        of = np.zeros(0x10000, np.uint32)
        for k, (mode, at) in enumerate(self.reach, 1):
            if mode == "at":
                of[at] = k
                continue
            ops = np.array([m == mode for m in modes])[code]
            of[ops & ((base if mode in ("absx", "absy") else base & 0xFF) == at)] = k
        reach = [sorted(r) for r in self.reach.values()]
        through = {q: sorted({b for b, _ in pairs}) for q, pairs in bases.items()}
        return Bounds(marks.tobytes(), of.tobytes(), reach, image, through)

    def holds(self, a, v):
        """Whether byte ``a`` may take value ``v`` (:meth:`values` with every bit free, and
        its current value)."""
        if a in self.init:
            return v in self.init[a]
        if a in self.held:
            return bool(self.held[a] >> v & 1)
        return bool(self.song[a])

    def kind(self, a):
        """``stored``, ``init-only``, ``played``, ``song data``, ``dispatch table`` or
        ``fixed``."""
        if a in self.init:
            return "init-only"
        if a in self.held:
            return "stored"
        if a in (self.kept or ()):
            return "played"
        if self.song[a]:
            return "song data"
        return "dispatch table" if self.pointers is not None and self.pointers[a] else "fixed"


def memory(state):
    """The address space of a start state: a :class:`~awhbitahl.provenance.State` or bytes."""
    return flat(getattr(state, "memory", state))


def base_key(image, q):
    """The key a load at ``q`` shares its song reach under: an indexed or indirect load's
    index register and base operand, else its instruction."""
    mode = OPCODES[image[q]][1]
    if mode in INDEXED or mode in ("indx", "indy"):
        lo, hi = image[(q + 1) & 0xFFFF], image[(q + 2) & 0xFFFF]
        return (mode, lo | hi << 8 if mode in ("absx", "absy") else lo)
    return ("at", q)


def accesses_of(facts, store):
    """``{pc: addresses}`` of the loads (or stores) of ``facts``."""
    return {q: frozenset(a) for (q, w), a in facts.accesses.items() if w == store}


def proof_args(mems, facts, volatile, stored, fixed):
    """The arguments :func:`cloudchaymber.frontier.unreachable` and ``stored_bits`` share."""
    return {
        "stored": stored,
        "volatile": tuple(volatile),
        "fetches": {a: tuple(v) for a, v in facts.fetches.items()},
        "states": mems[1:],
        "fixed": fixed,
        "reads": accesses_of(facts, False),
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


def dispatched(dispatch):
    """``(targets, reads)`` of darc-cyty's dispatch tables ``dispatch``: ``{pc: targets}``
    of each patched transfer, and ``{load pc: (base, entries)}`` of each load its operand
    takes, its entries within its table's extent."""
    targets, reads = {}, {}
    for d in dispatch:
        targets.setdefault(d["pc"], set()).update(d["targets"])
        for q, base, _, _ in d["loads"]:
            reads.setdefault(q, (base, set()))[1].update(d["entries"])
    return {k: sorted(v) for k, v in targets.items()}, reads


def selected(dispatch, image):
    """Per dispatch table of ``dispatch``: ``(loads, {target: entries})``, each operand byte's
    load as ``(pc, base)`` and the entries giving each target where ``image``'s tables hold
    them, the operand bytes no load takes as ``image`` holds them."""
    out = []
    for d in dispatch:
        pc = d["pc"]
        rel = OPCODES[image[pc]][1] == "rel"
        by = {}
        for i in d["entries"]:
            opd = [image[(pc + k) & 0xFFFF] for k in range(1, 2 if rel else 3)]
            for a, (_, base, _, _) in zip(d["operands"], d["loads"]):
                opd[a - pc - 1] = image[(base + i) & 0xFFFF]
            t = (pc + 2 + s8(opd[0])) & 0xFFFF if rel else opd[0] | opd[1] << 8
            by.setdefault(t, []).append(i)
        out.append((tuple((q, base) for q, base, _, _ in d["loads"]), by))
    return out


def _pointers(dispatch, tables):
    """The mask of the handler tables' bytes: each dispatch load's entries and extent, and the
    table bytes (``tables``) of a load that is a dispatch's."""
    out = np.zeros(0x10000, bool)
    _, reads = dispatched(dispatch)
    for base, entries in reads.values():
        out[[(base + i) & 0xFFFF for i in entries]] = True
    for d in dispatch:
        for _, _, lo, hi in d["loads"]:
            out[np.arange(lo, hi) & 0xFFFF] = True
    for q, at in tables:
        if q in reads:
            out[np.asarray(at, np.int64) & 0xFFFF] = True
    return out


def domain(
    states,
    facts,
    volatile,
    pc,
    objects=(),
    dispatch=(),
    tables=(),
    played=(),
    solved=None,
    proofs=None,
):  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    """The :class:`Domain` of the song set ``states`` (start states, the first the image)
    whose certified facts of entry ``pc`` are ``facts``; ``objects`` the memory objects
    (collections of addresses) a run may store into where play stores into them, their
    bytes play never stores variable over the values of those it does; ``dispatch``
    darc-cyty's dispatch tables; ``tables`` ``[(pc, addresses)]`` each load's table bytes,
    those of them that are song data loads there may read (docs/synth.md, *Objects and
    dispatch tables*), a dispatch's handler tables never song data nor varied; ``played`` bytes
    some run of play stores, certified or not, which are then neither song data nor an object's
    varied bytes: where no certified call stores one, it holds the states' values. ``solved``
    keeps the stored bits per the stored and fixed bytes, for one song set's domains, and
    ``proofs`` (a :class:`cloudchaymber.kept.Kept`) what their analyses share."""
    mems, played = [memory(s) for s in states], frozenset(played)
    loaded, written, code = footprint(facts, mems[0])
    vol = masks.mask(volatile)
    keep = ~vol
    keep[C.STACK.start : C.STACK.stop] = False
    at = np.stack([np.frombuffer(m, np.uint8) for m in mems])
    differ = (at != at[0]).any(axis=0)
    by_init = set(np.flatnonzero(differ).tolist())
    for s in states:
        by_init.update(getattr(s, "stored", None) or ())
    pointers = _pointers(dispatch, tables)
    song = loaded & ~written & ~code & keep & ~pointers
    song[sorted(by_init)] = False
    song[sorted(played)] = False
    mates = {
        a: m
        for a, m in _mates(written, keep, objects).items()
        if not song[a] and a not in played and not pointers[a]
    }
    stored = frozenset(np.flatnonzero(written & keep).tolist()) | frozenset(mates)
    kept = frozenset(a for a in played if keep[a] and not written[a] and not code[a]) - stored
    init_only = [
        a
        for a in sorted(by_init)
        if keep[a] and a not in stored and not code[a] and not pointers[a]
    ]
    init = {a: tuple(sorted(set(at[:, a].tolist()))) for a in init_only if differ[a]}
    fixed = frozenset(a for a in init_only if not differ[a])
    fixed |= frozenset(np.flatnonzero(pointers & keep & ~written & ~differ).tolist())
    targets, reads = dispatched(dispatch)
    key = ("domain", frozenset(stored | kept), fixed)
    if solved is None or key not in solved:
        got = FR.stored_bits(
            mems[0],
            facts.executed,
            facts.edges,
            [pc],
            **proof_args(mems, facts, volatile, stored | kept, fixed),
            writes=accesses_of(facts, True),
            targets=targets,
            kept=proofs,
        )
        if solved is None:
            solved = {}
        solved[key] = got
    held = dict(solved[key])
    for a, mine in mates.items():
        held[a] = held.get(a, 0) | functools.reduce(operator.or_, (held.get(b, 0) for b in mine))
    kept = {a: held.pop(a) for a in kept if a in held}
    reach = {}
    for q, addrs in accesses_of(facts, False).items():
        reach.setdefault(base_key(mems[0], q), set()).update(addrs)
    for q, (base, entries) in reads.items():
        reach.setdefault(base_key(mems[0], q), set()).update((base + i) & 0xFFFF for i in entries)
    free = ~written & ~code & keep
    free[sorted(by_init)] = False
    for q, at in tables:
        at = np.asarray(at, np.int64) & 0xFFFF
        reach.setdefault(base_key(mems[0], q), set()).update(at[free[at]].tolist())
    reach = {k: frozenset(v) for k, v in reach.items()}
    room = _storable(written, keep, objects)
    owned = np.zeros(0x10000, bool)
    for o in list(objects) + [at for _, at in tables]:
        owned[np.fromiter(o, np.int64) & 0xFFFF] = True
    constant = keep & ~room & ~differ
    return Domain(
        stored,
        held,
        song,
        init,
        fixed,
        loaded,
        written,
        reach,
        vol,
        room,
        targets,
        constant,
        code,
        pointers,
        kept,
        owned,
    )
