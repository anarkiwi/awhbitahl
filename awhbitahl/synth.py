"""Synthetic run facts: the branch sides the song set leaves unrun, taken from certified calls'
entries with only the bits each side needs changed, each accepted state's orbit certified.
Every frontier side ends closed, infeasible, needing a byte no state reads, or open
(docs/synth.md)."""

from typing import NamedTuple

import numpy as np
from cloudchaymber import frontier as FR
from cloudchaymber import masks
from cloudchaymber.flow.lattice import ByteSet
from cloudchaymber.isa import OPCODES
from jennings.memory import NativeMemory
from tqdm import tqdm

from awhbitahl import components as C
from awhbitahl import facts as F
from awhbitahl import runfacts as R
from awhbitahl.facts import MAX_CYCLES, footprint, union
from awhbitahl.native import REG, Learner, mpu_of

__all__ = [
    "ASSUMED",
    "OUTCOMES",
    "Domain",
    "Run",
    "Side",
    "Synthesized",
    "domain",
    "report",
    "synth",
]

#: The ways a frontier side ends.
OUTCOMES = ("closed", "infeasible", "unread", "open")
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
_INDEXED = {"absx", "absy", "zpx", "zpy", "indx", "indy"}
_READS = "reads outside the song set"
_MISSES = "does not take the side"


class Side(NamedTuple):
    """A frontier side and how it ends: ``outcome`` one of :data:`OUTCOMES`, ``why`` its
    reason and ``tried`` the counts of what was tried."""

    branch: int
    target: int
    outcome: str
    why: str
    tried: dict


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
    """:func:`synth`'s result: ``facts`` what the synthetic states' certified orbits give,
    ``sides`` a :class:`Side` per frontier side, ``runs`` the accepted :class:`Run`,
    ``rounds`` the frontiers tried and ``song`` the song set's facts."""

    facts: R.Certified
    sides: tuple
    runs: tuple
    rounds: int
    song: R.Certified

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
    states disagree on, ``fixed`` every init-only byte (held to the states' values), and the
    song set's footprint."""

    stored: frozenset
    held: dict
    song: np.ndarray
    init: dict
    fixed: frozenset
    loaded: np.ndarray
    written: np.ndarray
    reach: dict
    volatile: np.ndarray

    def variable(self):
        """The addresses a synthetic state may change, as ascending ranges."""
        mask = self.song.copy()
        mask[sorted(set(self.stored) | set(self.init))] = True
        return [range(lo, hi + 1) for lo, hi in F.runs(mask)]

    def values(self, a, cur, bits):
        """The values but ``cur`` byte ``a`` may take that differ from it in ``bits`` only."""
        if a in self.held:
            pool = ByteSet.values(self.held[a])
        elif a in self.init:
            pool = self.init[a]
        elif self.song[a]:
            pool = range(256)
        else:
            return []
        keep = ~bits & 0xFF
        return [v for v in pool if v != cur and (v ^ cur) & keep == 0]

    def kind(self, a):
        """``stored``, ``init-only``, ``song data`` or ``fixed``."""
        if a in self.held:
            return "stored"
        if a in self.init:
            return "init-only"
        return "song data" if self.song[a] else "fixed"


def _mem(state):
    """The address space of a start state: a :class:`~awhbitahl.provenance.State` or bytes."""
    return bytes(getattr(state, "memory", state))[:0x10000]


def _base(image, q):
    """The key a load at ``q`` shares its song reach under: an indexed or indirect load's
    index register and base operand, else its instruction."""
    mode = OPCODES[image[q]][1]
    if mode in _INDEXED:
        lo, hi = image[(q + 1) & 0xFFFF], image[(q + 2) & 0xFFFF]
        return (mode, lo | hi << 8 if mode in ("absx", "absy") else lo)
    return ("at", q)


def _sites(facts, store):
    """``{pc: addresses}`` of the loads (or stores) of ``facts``."""
    return {q: frozenset(a) for (q, w), a in facts.accesses.items() if w == store}


def _proof_args(mems, facts, volatile, stored, fixed):
    """The arguments :func:`cloudchaymber.frontier.infeasible` and ``stored_bits`` share."""
    return {
        "stored": stored,
        "volatile": tuple(volatile),
        "fetches": {a: tuple(v) for a, v in facts.fetches.items()},
        "states": mems[1:],
        "fixed": fixed,
        "reads": _sites(facts, False),
    }


def domain(states, facts, volatile, pc):
    """The :class:`Domain` of the song set ``states`` (start states, the first the image)
    whose certified facts of entry ``pc`` are ``facts``."""
    mems = [_mem(s) for s in states]
    loaded, written, code = footprint(facts, mems[0])
    vol = masks.mask(volatile)
    keep = ~vol
    keep[C.STACK.start : C.STACK.stop] = False
    stored = frozenset(np.flatnonzero(written & keep).tolist())
    at = np.stack([np.frombuffer(m, np.uint8) for m in mems])
    differ = (at != at[0]).any(axis=0)
    by_init = set(np.flatnonzero(differ).tolist())
    for s in states:
        by_init.update(getattr(s, "stored", None) or ())
    init_only = [a for a in sorted(by_init) if keep[a] and a not in stored and not code[a]]
    init = {a: tuple(sorted(set(at[:, a].tolist()))) for a in init_only if differ[a]}
    fixed = frozenset(init_only)
    held = FR.stored_bits(
        mems[0],
        facts.executed,
        facts.edges,
        [pc],
        **_proof_args(mems, facts, volatile, stored, fixed),
        writes=_sites(facts, True),
    )
    song = loaded & ~written & ~code & keep
    song[sorted(by_init)] = False
    reach = {}
    for q, addrs in _sites(facts, False).items():
        reach.setdefault(_base(mems[0], q), set()).update(addrs)
    reach = {k: frozenset(v) for k, v in reach.items()}
    return Domain(stored, held, song, init, fixed, loaded, written, reach, vol)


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


class _Source:
    """A start state's certified calls as situations: the first call of each census class,
    restored, and the registers calls are entered with."""

    def __init__(self, label, mem, pc, calls):
        self.label, self.mem, self.pc = label, mem, pc
        ran = C.Calls(mem, pc, list(REGISTERS), max_cycles=MAX_CYCLES).run(max(calls, 1))
        self.census, self.m = ran.census, C.machine(mem)
        rows = ran.rows()
        self.regs = {loc: set(rows[:, k].tolist()) for k, loc in enumerate(REGISTERS)}
        self.reaching = None

    def classes(self, branch):
        """The classes whose call executes ``branch``, in order of first call."""
        if self.reaching is None:
            self.reaching = {}
            for cls in range(self.census.classes):
                self.m.restore(self.census, cls)
                trace, _ = self.m.run_to_rts_accesses(self.pc, 0, MAX_CYCLES)
                for b in np.unique(np.asarray(trace.pc, np.int64)).tolist():
                    self.reaching.setdefault(b, []).append(cls)
        return self.reaching.get(branch, ())

    def situation(self, cls):
        """``(mem, (x, y, p))`` at the entry of class ``cls``'s first call."""
        self.m.restore(self.census, cls)
        regs = (self.m.mpu.x, self.m.mpu.y, self.m.mpu.p)
        return bytes(self.m.mpu.memory)[:0x10000], regs


class _Context(NamedTuple):
    image: bytes
    pc: int
    volatile: tuple
    dom: Domain
    entry_regs: dict
    variable: list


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


class _Search:
    """The candidates tried on one side, and what refused them."""

    def __init__(self, side, need, ctx):
        self.side, self.need, self.ctx = side, need, ctx
        self.tried = dict.fromkeys(
            ("situations", "keys", "untainted", "candidates", "certified"), 0
        )
        self.refused, self.unread, self.keys, self.sources = {}, set(), set(), 0

    def refuse(self, why, addrs=()):
        self.refused[why] = self.refused.get(why, 0) + 1
        self.unread.update(addrs)

    def candidates(self, mem, regs, log, taint):
        """The changes to try from a situation: the side's value roots solved (:meth:`_solved`),
        then each tainted location's tainted bits flipped one at a time and together."""
        out = self._solved(mem, regs, log)
        for loc, bits in sorted(taint.items()):
            out += self._flips(loc, mem, regs, bits)
        return list(dict.fromkeys(out))

    def _solved(self, mem, regs, log):
        """Changes of one value root each: the first set to each cube of its cover with the
        others as they are, then each other over its values where the first, as it is, is in
        the cover the relation gives them."""
        values = [r for r in self.need.roots if "value" in r.uses]
        locs = [self._loc(r, log) for r in values]
        if not values or locs[0] is None:
            return []
        if self.need.relation is None:
            covers = self.need.cubes or ()
            return [c for m, b in covers for c in self._set(locs[0], mem, regs, m, b)]
        if None in locs:
            return []
        cur = [int(_value(mem, regs, loc)) for loc in locs]
        out = [
            c
            for m, b in self.need.relation.get(tuple(cur[1:]), ())
            for c in self._set(locs[0], mem, regs, m, b)
        ]
        for k in range(1, len(locs)):
            for (change,) in self._flips(locs[k], mem, regs, 0xFF, every=True):
                key = list(cur[1:])
                key[k - 1] = change[2]
                cover = self.need.relation.get(tuple(key), ())
                if any(cur[0] & m == b for m, b in cover):
                    out.append((change,))
        return out

    def key(self, mem, regs, log):
        """The situation on the needed bits: per value root, its location, the last
        instruction of the call to store it before it is read, and else its needed bits."""
        out = []
        values = [r for r in self.need.roots if "value" in r.uses]
        for root, mask in zip(values, self.need.mask):
            loc = self._loc(root, log)
            if loc is None or loc >= REG:
                out.append((root.kind, loc, None if loc is None else _value(mem, regs, loc) & mask))
                continue
            ea, store = log & 0xFFFF, log >> 16 & 1
            mine = np.flatnonzero(ea == loc)
            reads = mine[store[mine] == 0]
            first = reads[0] if reads.size else len(log)
            wrote = mine[(store[mine] == 1) & (mine < first)]
            writer = int(log[wrote[-1]] >> 17) if wrote.size else None
            out.append((loc, writer, int(mem[loc]) & mask if writer is None else None))
        return tuple(out)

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

    def attempt(self, mem, regs, changes):
        """``(state, regs, facts)`` where ``changes`` on the situation take the side within
        the song set's footprint and the state's certified orbit does too, else None."""
        self.tried["candidates"] += 1
        mem, regs = _apply(mem, regs, changes)
        pcs, log, returned = _run(mem, regs, self.ctx.pc)
        if not returned:
            self.refuse("does not return within the cycle budget")
            return None
        if not _takes(pcs, *self.side):
            self.refuse(_MISSES)
            return None
        if not self._within(log):
            return None
        self.tried["certified"] += 1
        try:
            facts = R.certify([mem], self.ctx.pc, self.ctx.volatile)
        except R.Unproven as e:
            self.refuse(f"orbit not certified ({str(e).split(':', maxsplit=1)[0]})")
            return None
        if self.side not in facts.edges:
            self.refuse("its certified orbit does not take the side")
            return None
        keys = [q << 17 | int(w) << 16 | a for (q, w), at in facts.accesses.items() for a in at]
        if not self._within(np.asarray(keys, np.int64), "orbit "):
            return None
        return mem, regs, facts

    def _within(self, log, what=""):
        """Whether accesses ``log`` load no volatile byte, load only where the song set does
        at the same base, and store only where it does; a refusal noted otherwise."""
        dom, image = self.ctx.dom, self.ctx.image
        at, store, ea = log >> 17, log >> 16 & 1, log & 0xFFFF
        stack = (ea >= C.STACK.start) & (ea < C.STACK.stop)
        loads = (store == 0) & ~stack
        if dom.volatile[ea[loads]].any():
            self.refuse(what + "loads a volatile address")
            return False
        bad = set()
        for q, a in set(zip(at[loads].tolist(), ea[loads].tolist())):
            reach = dom.reach.get(_base(image, q))
            if a not in reach if reach is not None else not (dom.loaded[a] or dom.written[a]):
                bad.add(a)
        if bad:
            self.refuse(what + _READS, bad)
            return False
        stores = ea[(store == 1) & ~stack]
        if (~(dom.written[stores] | dom.volatile[stores])).any():
            self.refuse(what + "stores outside the song set")
            return False
        return True

    def ended(self):
        """``(outcome, why)`` of a side no candidate closed."""
        t = self.tried
        if not t["situations"]:
            return "open", "no certified call executes the branch"
        reads = sum(n for w, n in self.refused.items() if w.endswith(_READS))
        if reads and reads == t["candidates"] - self.refused.get(_MISSES, 0):
            return "unread", "needs " + ", ".join(f"${a:04X}" for a in sorted(self.unread))
        refused = ", ".join(f"{n} {w}" for w, n in sorted(self.refused.items()))
        return "open", (
            f"{t['situations']} situations, {t['keys']} distinct on the needed bits "
            f"({t['untainted']} with no variable entry bit reaching the branch), "
            f"{t['candidates']} candidates" + (f"; refused: {refused}" if refused else "")
        )


def _search(search, sources, ctx, taints):
    """``(run, facts)``: the first run ``search`` accepts from the situations of the
    ``sources`` it has not tried, keyed on the needed bits, else ``(None, None)``."""
    branch = search.side[0]
    for src in sources[search.sources :]:
        reaching = src.classes(branch)
        for loc, v in src.regs.items():
            ctx.entry_regs.setdefault(loc, set()).update(v)
        for cls in reaching:
            search.tried["situations"] += 1
            mem, regs = src.situation(cls)
            _, log, _ = _run(mem, regs, ctx.pc)
            key = search.key(mem, regs, log)
            if key in search.keys:
                continue
            search.keys.add(key)
            search.tried["keys"] += 1
            if (src.label, cls) not in taints:
                taints[(src.label, cls)] = _taint(mem, regs, ctx.pc, ctx.variable)
            taint = taints[(src.label, cls)].get(branch, {})
            if not taint:
                search.tried["untainted"] += 1
            for ch in search.candidates(mem, regs, log, taint):
                got = search.attempt(mem, regs, ch)
                if got is not None:
                    state, after, facts = got
                    return Run(search.side, src.label, cls, after, ch, state), facts
    search.sources = len(sources)
    return None, None


def _value(mem, regs, loc):
    if loc < REG:
        return mem[loc]
    if loc not in REGISTERS:
        return 0
    r, bit = REGISTERS[loc]
    v = regs["xyp".index(r)]
    return v if bit is None else v >> bit & 1


def _joined(song, synthetic):
    """``(executed, edges, fetches)`` of the song facts with the synthetic ones."""
    executed, edges, fetches = set(song.executed), set(song.edges), dict(song.fetches)
    for f in synthetic:
        executed |= f.executed
        edges |= f.edges
        for a, v in f.fetches.items():
            fetches[a] = tuple(sorted(set(fetches.get(a, ())) | set(v)))
    return frozenset(executed), frozenset(edges), fetches


def _facts(pc, runs, synthetic):
    """The :class:`~awhbitahl.runfacts.Certified` union of the synthetic states' facts, with
    no per-state facts and a record per run naming its state."""
    acc, slots, bases, cells, fetches = {}, {}, {}, {}, {}
    executed, edges, scratch, records = set(), set(), None, []
    for run, f in zip(runs, synthetic):
        acc, slots, bases = union(acc, f.accesses), union(slots, f.slots), union(bases, f.bases)
        executed |= f.executed
        edges |= f.edges
        scratch = f.scratch if scratch is None else scratch & f.scratch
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
    return R.Certified(
        acc,
        frozenset(executed),
        frozenset(edges),
        {pc: "synthetic"} if runs else {},
        tuple(records),
        (),
        ASSUMED,
        slots,
        bases,
        (),
        (),
        cells,
        frozenset(scratch or ()),
        fetches,
    )


def _closed(run):
    changed = ", ".join(
        f"${loc:04X}&{m:02X}={v:02X}" if loc < REG else f"{REGISTERS[loc][0]}&{m:02X}={v:02X}"
        for loc, m, v in run.changed
    )
    return f"{run.source}#{run.call}: {changed}"


def synth(states, pc, volatile, facts, *, quiet=False):
    """The :class:`Synthesized` facts of entry ``pc`` for the frontier of ``facts``, the
    certified facts (:func:`awhbitahl.runfacts.certify`) of the song set ``states`` with
    ``volatile`` ranges, to a fixpoint: each accepted orbit's new code gives a new frontier."""
    mems = [_mem(s) for s in states]
    image, dom = mems[0], domain(states, facts, volatile, pc)
    sources = [
        _Source(getattr(s, "label", i), m, pc, c["calls"])
        for i, (s, m, c) in enumerate(zip(states, mems, facts.certificates))
    ]
    ctx = _Context(image, pc, tuple(volatile), dom, {}, dom.variable())
    done, runs, synthetic, taints, searches, rounds = {}, [], [], {}, {}, 0
    while True:
        rounds += 1
        executed, edges, fetches = _joined(facts, synthetic)
        joined = facts._replace(executed=executed, edges=edges, fetches=fetches)
        args = _proof_args(mems, joined, volatile, dom.stored, dom.fixed)
        held = FR.stored_bits(image, executed, edges, [pc], **args, writes=_sites(facts, True))
        proof = FR.infeasible(image, executed, edges, [pc], held=held, **args)
        sides = FR.frontier(image, executed, edges, fetches)
        todo = [f for f in sides if f[:2] not in done or done[f[:2]].outcome in OUTCOMES[2:]]
        added = 0
        sides_bar = tqdm(todo, desc=f"synth round {rounds}", unit="side", disable=quiet)
        for f in sides_bar:
            key = (f.branch, f.target)
            sides_bar.set_postfix_str(f"${f.branch:04X}->${f.target:04X}")
            if key in edges:
                continue
            if key in proof:
                done[key] = Side(*key, "infeasible", proof[key], {})
                continue
            need = FR.need(image, executed, edges, f, fetches=fetches)
            search = searches.setdefault(key, _Search(key, need, ctx))
            search.need = need
            run, got = _search(search, sources, ctx, taints)
            if run is None:
                done[key] = Side(*key, *search.ended(), dict(search.tried))
                continue
            runs.append(run)
            synthetic.append(got)
            added += 1
            done[key] = Side(*key, "closed", _closed(run), dict(search.tried))
            sources.append(_Source(("synthetic", len(runs) - 1), run.state, pc, _calls(got)))
            for other in sides:
                okey = (other.branch, other.target)
                if okey != key and okey in got.edges and okey not in edges:
                    edges = edges | {okey}
                    done[okey] = Side(*okey, "closed", f"by the run closing ${f.branch:04X}", {})
        if not added:
            break
    return Synthesized(
        _facts(pc, runs, synthetic),
        tuple(done[k] for k in sorted(done)),
        tuple(runs),
        rounds,
        facts,
    )


def _calls(facts):
    return max(c["calls"] for c in facts.certificates)


def report(got):
    """JSON-ready: the counts per outcome and each side with its outcome, reason and tries."""
    counts = dict.fromkeys(OUTCOMES, 0)
    for s in got.sides:
        counts[s.outcome] += 1
    return {
        "rounds": got.rounds,
        "counts": counts,
        "runs": len(got.runs),
        "sides": [
            {
                "branch": f"${s.branch:04X}",
                "target": f"${s.target:04X}",
                "outcome": s.outcome,
                "why": s.why,
                "tried": s.tried,
            }
            for s in got.sides
        ],
    }
