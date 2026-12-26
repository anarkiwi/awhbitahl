"""The run facts of a host-driven program, from the jennings native core (docs/trace.md).

:func:`collect` runs a host-supplied driver twice over a copy of an entry-state image: a traced
pass for instruction starts and ``(pc, next pc)`` transfers, then a second pass for the
values stored to each address and the instructions whose accesses other than pushes and pulls
reach page 1. Heights are SP at an instruction's start minus SP at its call's entry. With
``ea=True`` the second pass also records each memory instruction's effective addresses
(:class:`EA`) as strided intervals, a fixed size per instruction however long the run.
"""

from __future__ import annotations

import json
import weakref
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from cloudchaymber.isa import OPCODES, is_memory
from cloudchaymber.strided import Strided, fold
from jennings.devices.mpu6502 import NativeMPU
from jennings.memory import NativeMemory
from tqdm import tqdm

from awhbitahl import copies as _copies
from awhbitahl.layout import N_ACC, edge_key

__all__ = ["EA", "Facts", "Session", "collect"]


@dataclass
class Facts:
    """Executed ``starts``, ``(pc, next)`` transfer ``edges``, stored values ``writes``, the
    ``page1`` instructions whose accesses reached $0100-$01FF with the ``[lo, hi]`` page-1
    addresses each reached, the stack
    ``heights`` each start was seen at (relative to its call's entry, pushes negative), and
    the ``entry_sp`` values (SP after the call's return address) each entry was called at; on a
    banked host, the bank configuration indices ``banks`` each start ran in (CPU port bits
    0–2, asserted EXROM and GAME in bits 3 and 4, cartridge RAM in bit 5, cartridge
    present in bit 6, bank number from bit 7), the ROML/ROMH addresses ``cart_reads``
    read by each ``(pc, cartridge bank)``, and the
    ``entry_port`` ``[dir, data]`` port register values each entry was called with; with
    ``collect(..., ea=True)`` the effective-address evidence ``ea`` (:meth:`EA.records`); from
    a free-running machine (:mod:`awhbitahl.freerun`) the opcodes ``fetches`` per start, data
    ``accesses`` per ``(pc, store)``, the interrupt ``entries`` ``{pc: kind}``, the
    ``entry_beams`` ``[line, line cycle]`` each handler was entered at, the ``io_beams``
    each I/O access ``(pc, addr, "read" | "write")`` was made at, the ``drives``
    ``{unit: Facts}`` of each attached drive's CPU, in its own address space, and the
    ``copies`` runs ``[dst, src, length, under_io]`` with the ``copies_dropped`` count, also
    by storing ``(pc, mapping)`` in ``copy_pcs`` and, of those loaded from a cartridge, by
    storing PC and the cartridge bank loaded from in ``cart_copies``."""

    starts: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    writes: dict = field(default_factory=dict)
    page1: dict = field(default_factory=dict)
    heights: dict = field(default_factory=dict)
    entry_sp: dict = field(default_factory=dict)
    banks: dict = field(default_factory=dict)
    entry_port: dict = field(default_factory=dict)
    ea: dict = field(default_factory=dict)
    fetches: dict = field(default_factory=dict)
    accesses: dict = field(default_factory=dict)
    entries: dict = field(default_factory=dict)
    entry_beams: dict = field(default_factory=dict)
    io_beams: dict = field(default_factory=dict)
    drives: dict = field(default_factory=dict)
    copies: list = field(default_factory=list)
    copies_dropped: int = 0
    cart_reads: dict = field(default_factory=dict)

    bank_edges: list = field(default_factory=list)
    bank_fetches: dict = field(default_factory=dict)
    bank_accesses: dict = field(default_factory=dict)
    bank_entry_beams: dict = field(default_factory=dict)
    bank_io_beams: dict = field(default_factory=dict)

    copy_pcs: dict = field(default_factory=dict)
    cart_copies: dict = field(default_factory=dict)

    def for_bank(self, mapping):
        """Code facts for one packed mapping, including its outgoing transfers."""
        sites = {k: v for k, v in self.copy_pcs.items() if k[1] == mapping}
        starts = sorted(pc for pc, banks in self.banks.items() if mapping in banks)
        edges = [e for e in self.bank_edges if e[1] == mapping]
        fetches = {k: v for k, v in self.bank_fetches.items() if k[1] == mapping}
        accesses = {k: v for k, v in self.bank_accesses.items() if k[2] == mapping}
        io = {k: v for k, v in self.bank_io_beams.items() if k[-1] == mapping}
        entry = {k: v for k, v in self.bank_entry_beams.items() if k[-1] == mapping}
        return Facts(
            copy_pcs=sites,
            copies=_copies.aggregate(sites),
            starts=starts,
            io_beams={k[:-1]: v for k, v in io.items()},
            entry_beams={p: v for (p, _), v in entry.items()},
            bank_io_beams=io,
            bank_entry_beams=entry,
            banks={pc: [mapping] for pc in starts},
            edges=sorted({(p, q) for p, _, q, _ in edges}),
            fetches={p: v for (p, _), v in fetches.items()},
            accesses={(p, w): v for (p, w, _), v in accesses.items()},
            bank_edges=edges,
            bank_fetches=fetches,
            bank_accesses=accesses,
        )

    def union(self, other):
        """The facts of both runs: every set field merged, ``page1`` ranges widened, ``drives``
        joined per unit, ``copies`` merged per pair and ``copies_dropped`` summed. ``ea`` is not
        merged: it is kept only where one side has none."""
        out = Facts(starts=sorted(set(self.starts) | set(other.starts)))
        out.edges = sorted(set(map(tuple, self.edges)) | set(map(tuple, other.edges)))
        out.bank_edges = sorted(set(self.bank_edges) | set(other.bank_edges))
        for name in (
            "bank_fetches",
            "bank_accesses",
            "writes",
            "heights",
            "entry_sp",
            "banks",
            "fetches",
            "accesses",
            "cart_reads",
        ):
            a, b = getattr(self, name), getattr(other, name)
            setattr(out, name, {k: sorted(set(a.get(k, ())) | set(b.get(k, ()))) for k in a | b})
        ports = defaultdict(set)
        for src in (self.entry_port, other.entry_port):
            for k, vs in src.items():
                ports[k].update(map(tuple, vs))
        out.entry_port = {k: sorted(map(list, v)) for k, v in ports.items()}
        for name in ("entry_beams", "io_beams", "bank_entry_beams", "bank_io_beams"):
            beams = defaultdict(set)
            for src in (getattr(self, name), getattr(other, name)):
                for k, vs in src.items():
                    beams[k].update(map(tuple, vs))
            setattr(out, name, {k: sorted(map(list, v)) for k, v in sorted(beams.items())})
        out.page1 = dict(self.page1)
        for pc, (lo, hi) in other.page1.items():
            old = out.page1.get(pc, (lo, hi))
            out.page1[pc] = [min(old[0], lo), max(old[1], hi)]
        out.entries = {**self.entries, **other.entries}
        out.ea = self.ea or other.ea
        out.drives = dict(self.drives)
        for u, f in other.drives.items():
            out.drives[u] = out.drives[u].union(f) if u in out.drives else f
        for name in ("copy_pcs", "cart_copies"):
            a, b = getattr(self, name), getattr(other, name)
            setattr(out, name, {k: _copies.union(a.get(k, []), b.get(k, [])) for k in a | b})
        out.copies = _copies.union(self.copies, other.copies)
        out.copies_dropped = self.copies_dropped + other.copies_dropped
        return out

    def to_dict(self):
        d = {
            "starts": list(self.starts),
            "edges": [list(e) for e in self.edges],
            "writes": {int(a): sorted(v) for a, v in self.writes.items()},
            "page1": {int(a): list(r) for a, r in self.page1.items()},
            "heights": {int(a): sorted(v) for a, v in self.heights.items()},
            "entry_sp": {int(a): sorted(v) for a, v in self.entry_sp.items()},
            "banks": {int(a): sorted(v) for a, v in self.banks.items()},
            "entry_port": {int(a): sorted(map(list, v)) for a, v in self.entry_port.items()},
        }
        if self.ea:
            d["ea"] = {
                int(pc): {int(op): dict(r) for op, r in v.items()} for pc, v in self.ea.items()
            }
        if self.fetches:
            d["fetches"] = {int(a): sorted(v) for a, v in self.fetches.items()}
        if self.accesses:
            d["accesses"] = [[int(p), bool(st), sorted(v)] for (p, st), v in self.accesses.items()]
        if self.bank_edges:
            d["bank_edges"] = list(map(list, self.bank_edges))
        for name in ("bank_fetches", "bank_accesses", "bank_entry_beams", "bank_io_beams"):
            rows = getattr(self, name)
            if rows:
                d[name] = [[*key, sorted(v)] for key, v in sorted(rows.items())]
        if self.cart_reads:
            d["cart_reads"] = [
                [int(p), int(bank), sorted(v)] for (p, bank), v in sorted(self.cart_reads.items())
            ]
        if self.entries:
            d["entries"] = {int(a): k for a, k in self.entries.items()}
        if self.entry_beams:
            d["entry_beams"] = {int(a): sorted(map(list, v)) for a, v in self.entry_beams.items()}
        if self.io_beams:
            d["io_beams"] = [
                [int(p), int(a), k, sorted(map(list, v))] for (p, a, k), v in self.io_beams.items()
            ]
        if self.drives:
            d["drives"] = {int(u): f.to_dict() for u, f in self.drives.items()}
        for name in ("copy_pcs", "cart_copies"):
            sites = getattr(self, name)
            if sites:
                d[name] = [[pc, bank, rows] for (pc, bank), rows in sorted(sites.items())]
        if self.copies:
            d["copies"] = [[int(a), int(s), int(n), bool(u)] for a, s, n, u in self.copies]
        if self.copies_dropped:
            d["copies_dropped"] = int(self.copies_dropped)
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(
            starts=[int(s) for s in d.get("starts", [])],
            edges=[(int(p), int(q)) for p, q in d.get("edges", [])],
            writes={int(a): sorted(int(x) for x in v) for a, v in d.get("writes", {}).items()},
            page1={int(a): [int(lo), int(hi)] for a, (lo, hi) in d.get("page1", {}).items()},
            heights={int(a): sorted(int(x) for x in v) for a, v in d.get("heights", {}).items()},
            entry_sp={int(a): sorted(int(x) for x in v) for a, v in d.get("entry_sp", {}).items()},
            banks={int(a): sorted(int(x) for x in v) for a, v in d.get("banks", {}).items()},
            entry_port={
                int(a): sorted([int(p), int(q)] for p, q in v)
                for a, v in d.get("entry_port", {}).items()
            },
            ea={
                int(pc): {int(op): dict(r) for op, r in v.items()}
                for pc, v in d.get("ea", {}).items()
            },
            fetches={int(a): sorted(int(x) for x in v) for a, v in d.get("fetches", {}).items()},
            accesses={
                (int(p), bool(st)): sorted(int(x) for x in v) for p, st, v in d.get("accesses", [])
            },
            bank_io_beams={(p, a, k, b): v for p, a, k, b, v in d.get("bank_io_beams", [])},
            bank_entry_beams={(p, b): v for p, b, v in d.get("bank_entry_beams", [])},
            bank_edges=[tuple(e) for e in d.get("bank_edges", [])],
            bank_fetches={(p, b): v for p, b, v in d.get("bank_fetches", [])},
            bank_accesses={(p, w, b): v for p, w, b, v in d.get("bank_accesses", [])},
            cart_reads={
                (int(p), int(bank)): sorted(map(int, v)) for p, bank, v in d.get("cart_reads", [])
            },
            entries={int(a): k for a, k in d.get("entries", {}).items()},
            entry_beams={
                int(a): sorted([int(p), int(q)] for p, q in v)
                for a, v in d.get("entry_beams", {}).items()
            },
            io_beams={
                (int(p), int(a), str(k)): sorted([int(x), int(y)] for x, y in v)
                for p, a, k, v in d.get("io_beams", [])
            },
            drives={int(u): cls.from_dict(f) for u, f in d.get("drives", {}).items()},
            copies=[[int(a), int(s), int(n), bool(u)] for a, s, n, u in d.get("copies", [])],
            copy_pcs={(pc, bank): rows for pc, bank, rows in d.get("copy_pcs", [])},
            cart_copies={(pc, bank): rows for pc, bank, rows in d.get("cart_copies", [])},
            copies_dropped=int(d.get("copies_dropped", 0)),
        )

    def dumps(self):
        return json.dumps(self.to_dict())

    @classmethod
    def loads(cls, s):
        return cls.from_dict(json.loads(s))


#: Effective-address modes of :class:`EA`, by code.
MODES = ("zp", "abs", "zpx", "zpy", "absx", "absy", "indx", "indy")
_MODE = np.full(256, -1, np.int64)
for _op, (_, _md) in OPCODES.items():
    if _md in MODES and is_memory(_op):
        _MODE[_op] = MODES.index(_md)
_K = np.where(_MODE >= 0, N_ACC, 1)


class EA:
    """Effective-address evidence per executed ``(pc, opcode)``: the data addresses
    (``addr``), and for indexed and indirect modes the ``index`` register's values, the
    ``base`` (an indexed operand, or the zero-page pointer's address) and for indirect modes
    the pointer values ``ptr``, each a :class:`~cloudchaymber.strided.Strided`."""

    LIMIT = 1 << 16

    def __init__(self):
        self.buf = []
        self.n = defaultdict(int)
        self.si = {f: {} for f in ("addr", "index", "base", "ptr")}

    def fold(self):
        """Fold the buffered accesses ``(pc, address, x, y, opcode)`` into the intervals."""
        if not self.buf:
            return
        pc, ad, x, y, op = np.array(self.buf, np.int64).T
        self.buf.clear()
        keep = _MODE[op] >= 0
        pc, ad, x, y, op = pc[keep], ad[keep], x[keep], y[keep], op[keep]
        key = pc << 8 | op
        run = np.r_[True, key[1:] != key[:-1]]
        starts = np.flatnonzero(run)
        pos = np.arange(len(key)) - starts[np.cumsum(run) - 1]
        first = np.flatnonzero(pos % _K[op] == 0)
        key, md, loc, x, y = key[first], _MODE[op[first]], ad[first], x[first], y[first]
        ea = ad[first + np.where(md >= 6, 2, 0)]
        idx = np.where(md % 2 == 0, x, y)
        base = np.select(
            [md < 2, md < 4, md < 6, md == 6],
            [ea, (ea - idx) & 0xFF, (ea - idx) & 0xFFFF, (loc - x) & 0xFF],
            loc,
        )
        ptr = np.where(md == 7, (ea - y) & 0xFFFF, ea)
        k, c = np.unique(key, return_counts=True)
        for a, b in zip(k.tolist(), c.tolist()):
            self.n[a] += b
        m = md >= 2
        fold(self.si["addr"], key, ea)
        fold(self.si["base"], key[m], base[m])
        fold(self.si["index"], key[m], idx[m])
        m = md >= 6
        fold(self.si["ptr"], key[m], ptr[m])

    def records(self):
        """``{pc: {opcode: {"mode", "n", "addr", ...}}}``, intervals as ``Strided.to_list``."""
        self.fold()
        out = defaultdict(dict)
        for key, n in sorted(self.n.items()):
            r = {"mode": MODES[_MODE[key & 0xFF]], "n": n}
            r |= {f: v[key].to_list() for f, v in self.si.items() if key in v}
            out[key >> 8][key & 0xFF] = r
        return dict(out)

    @staticmethod
    def strided(record, f):
        """Field ``f`` of a record as a :class:`~cloudchaymber.strided.Strided` (or None)."""
        return Strided.from_list(record[f]) if f in record else None


class Session:
    """A native core over a copy of the image; ``call(pc, a)`` is ``run_to_rts``."""

    def __init__(self, image, max_cycles, traced, pbar, ea=None):
        self.ea = ea
        self.mem = NativeMemory(bytes(image))
        self.mpu = NativeMPU(memory=self.mem)
        self.max_cycles = max_cycles
        self.traces = [] if traced else None
        self.keys = np.zeros(1 << 25, bool)
        self.edges = np.zeros(0, np.uint32)
        self.pending = 0
        self._bar = pbar
        self.entry_sp = defaultdict(set)

    def call(self, pc, a=0):
        if self.traces is None:
            self.mpu.run_to_rts(pc, a, self.max_cycles)
        else:
            sp0 = (self.mpu.sp - 2) & 0xFF
            self.entry_sp[pc].add(sp0)
            pcs, _, regs = self.mpu._core.run_to_rts_traced(pc, a, self.max_cycles, True)
            self.traces.append((pcs, regs[3], sp0))
            self.pending += len(regs[3])
            if self.pending > 1 << 20:
                self.fold()
        if self.ea is not None and len(self.ea.buf) > EA.LIMIT:
            self.ea.fold()
        if self._bar is not None:
            self._bar.update()

    def fold(self):
        """``(height keys, edges)``: the unique ``pc << 9 | height + 256`` and
        ``pc << 16 | next`` over every traced call so far."""
        if self.traces:
            pcs, sps, sp0 = zip(*self.traces)
            n = np.fromiter(map(len, sps), np.int64, len(sps))
            first = (np.cumsum(n) - n)[n > 0]
            pc = np.frombuffer(b"".join(pcs), np.uint16).astype(np.int32)
            sp = np.frombuffer(b"".join(sps), np.uint8).astype(np.int32)
            h = np.empty_like(sp)
            h[1:] = sp[:-1]
            h -= np.repeat(np.array(sp0, np.int32), n)
            h[first] = 0
            p32 = pc.astype(np.uint32)
            edges = edge_key(p32[:-1], p32[1:])
            keep = np.ones(len(edges), bool)
            keep[first[1:] - 1] = False
            self.keys[(pc << 9) | (h + 0x100)] = True
            self.edges = np.unique(np.concatenate((self.edges, edges[keep])))
            self.traces, self.pending = [], 0
        return np.flatnonzero(self.keys), self.edges


def heights_of(keys):
    """``{pc: heights}`` ascending of the height keys :meth:`Session.fold` gives."""
    out = defaultdict(list)
    for k, v in zip((keys >> 9).tolist(), ((keys & 0x1FF) - 0x100).tolist()):
        out[k].append(v)
    return dict(out)


def collect(image, driver, max_cycles=10_000_000, progress=False, total=None, ea=False):
    """Facts from running ``driver(session)`` twice on the full memory ``image``.

    ``progress`` shows calls per pass (``total`` per pass, if known); ``ea`` records
    effective-address evidence (:class:`EA`) in the second pass.
    """
    pbar = tqdm(total=total, desc="facts trace", unit="call") if progress else None
    s = traced = Session(image, max_cycles, True, pbar)
    driver(s)
    if pbar is not None:
        pbar.close()
    ph, edges = s.fold()
    starts = np.unique(ph >> 9)
    heights = heights_of(ph)
    writes = defaultdict(set)
    page1 = {}

    pbar = tqdm(total=total, desc="facts writes", unit="call") if progress else None
    s = Session(image, max_cycles, False, pbar, EA() if ea else None)
    mpu = weakref.proxy(s.mpu)

    def on_page1(a):
        lo, hi = page1.get(mpu.pc, (a, a))
        page1[mpu.pc] = (min(lo, a), max(hi, a))

    def on_write(a, v):
        if 0x100 <= a < 0x200:
            on_page1(a)
        writes[a].add(v)

    if ea:
        core, mem, rec = s.mpu._core, s.mem, s.ea.buf.append

        def on_ea(a):
            if 0x100 <= a < 0x200:
                on_page1(a)
            pc = core.pc
            rec((pc, a, core.x, core.y, mem[pc]))

        def on_ea_write(a, v):
            on_ea(a)
            writes[a].add(v)

        s.mem.observe_data_access(on_read=on_ea, on_write=on_ea_write)
    else:
        s.mem.observe_data_access(
            on_read=on_page1,
            on_write=on_write,
            reads=range(0x100, 0x200),
        )
    try:
        driver(s)
    finally:
        s.mem.observe_data_access()
    if pbar is not None:
        pbar.close()
    return Facts(
        starts=starts.tolist(),
        edges=[(int(e >> 16), int(e & 0xFFFF)) for e in edges],
        writes={a: sorted(v) for a, v in sorted(writes.items())},
        page1={p: list(r) for p, r in sorted(page1.items())},
        heights=heights,
        entry_sp={a: sorted(v) for a, v in traced.entry_sp.items()},
        ea=s.ea.records() if ea else {},
    )
