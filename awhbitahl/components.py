"""Calls of a repeatedly called routine on the native core and the autonomous components a
learner result gives: a :class:`Calls` census runs on as more calls are asked for, and
:func:`_components` reads persistent cells, dependences, closures, sites and bit masks off a
learner result.
"""

from dataclasses import dataclass, field, replace

import numpy as np
from cloudchaymber.flow.semantics import REGISTERS
from jennings.devices.mpu6502 import NativeMPU
from jennings.memory import NativeMemory
from tqdm import tqdm

from awhbitahl.native import CONST, MPU, REG, Census, Digraph, mpu_of

__all__ = [
    "REG",
    "CONST",
    "STACK",
    "LOAD",
    "STORE",
    "CONTROL",
    "VALUE",
    "ACCESSES",
    "SITE_BITS",
    "Components",
    "location",
    "machine",
    "Calls",
    "Graph",
    "closures",
    "site_taints",
    "closure_order",
    "drive",
    "edge_pairs",
    "excluded",
    "bit_masks",
    "spans",
]

STACK = range(0x100, 0x200)
MAX_CYCLES = 1_000_000
CHUNK = 4096
LOAD, STORE, CONTROL, VALUE = "r", "w", "b", "v"
#: A census access's kind, by its number in ``pc << 19 | kind << 16 | address``.
ACCESSES = ("load", "stack load", "store", "stack store", "read", "write")
_KINDS = (LOAD, STORE, CONTROL, VALUE)
#: A learner site key is ``(pc << 2 | kind) << SITE_BITS | loc``.
SITE_BITS = 18


def location(loc):
    """``loc`` as text: ``$hhhh`` for an address, the register name for :data:`REG` + index,
    ``#$hhhh`` for :data:`CONST` + pc, a constant loaded at ``pc``."""
    if loc >= CONST:
        return "#$%04X" % (loc - CONST)
    return REGISTERS.get(loc - REG, "r%d" % (loc - REG)) if loc >= REG else "$%04X" % loc


@dataclass(frozen=True)
class Components:
    """What a learner result gives over ``calls`` calls (:func:`_components`); locations as
    :func:`location` names them.

    Attributes:
        persistent: the locations some call reads before writing and some call writes.
        deps: each location's entry locations its end-of-call value depends on.
        closures: autonomous sets, each a sink SCC of ``deps`` over ``persistent`` with its
            ancestors.
        feed: the persistent locations tainting a site, with their ancestors.
        feeding: the indices of the closures containing a location that taints a site.
        edges: ``(pc, next)`` of consecutive instructions within a call.
        sites: ``(pc, kind)`` to the locations tainting the address of a load (:data:`LOAD`) or
            store (:data:`STORE`) there, where control goes from it (:data:`CONTROL`), or the
            byte a data store there stores (:data:`VALUE`).
        calls: the calls learned from.
        masks: each persistent location's bits some site or such bits of a location depend on,
            where not every bit (:func:`bit_masks`); a location's other bits take no part in a
            repeat.
    """

    persistent: tuple
    deps: dict
    closures: tuple
    feed: frozenset
    feeding: tuple
    edges: frozenset = field(repr=False)
    sites: dict = field(repr=False)
    calls: int = 0
    masks: dict = field(default_factory=dict, repr=False)


def machine(state):
    """An :class:`~awhbitahl.native.MPU` on a flat copy of ``state``: an MPU (RAM and
    registers) or 64 KiB of RAM (bytes-like or :class:`NativeMemory`)."""
    mpu = isinstance(state, (NativeMPU, MPU))
    ram = bytes(state.memory if mpu else state)
    if len(ram) != 0x10000:
        raise ValueError("state holds 64 KiB of RAM")
    m = mpu_of(NativeMemory(ram))
    if mpu:
        m.a, m.x, m.y, m.sp, m.p = state.a, state.x, state.y, state.sp, state.p
    return m


def drive(run, calls, desc, update=None):
    """``run(n)`` over ``calls`` calls in chunks of at most :data:`CHUNK`, each returning how
    its last call stopped; raises :class:`RuntimeError` where that is not ``"sp"`` (its RTS).

    Progress is a bar named ``desc``, or ``update(n)`` after each chunk where given."""

    def chunks(update):
        done = 0
        while done < calls:
            n = min(CHUNK, calls - done)
            stop = run(n)
            if stop != "sp":
                raise RuntimeError("a call after %d ended at %r, not its RTS" % (done, stop))
            done += n
            update(n)

    if update is not None:
        chunks(update)
        return
    with tqdm(
        total=calls, desc=desc, unit="call", disable=calls <= CHUNK, mininterval=1
    ) as progress:
        chunks(progress.update)


def excluded(locs, bounds):
    """Whether each of the locations ``locs`` is an address in one of the half-open
    ``(lo, hi)`` ``bounds`` (as :func:`spans` gives them)."""
    locs = np.asarray(locs, np.int64)
    out = np.zeros(locs.shape, bool)
    for lo, hi in bounds:
        out |= (locs >= lo) & (locs < hi) & (locs < REG)
    return out


def spans(exclude):
    """``exclude`` (``range`` objects or ``(lo, hi)`` pairs) as sorted half-open ``(lo, hi)``
    tuples; a range of another step than 1 as one span per address in it."""
    out = []
    for r in exclude:
        if isinstance(r, range):
            out.extend([(r.start, r.stop)] if r.step == 1 else [(a, a + 1) for a in r])
        else:
            out.append((int(r[0]), int(r[1])))
    return tuple(sorted(out))


class Graph:
    """The graph of ``deps`` (``src -> loc``) over ``cells``, condensed natively to its
    strongly connected components, numbered sinks first: their ``members``, sinks,
    predecessors and the cells with their ancestors."""

    def __init__(self, deps, cells):
        self.cells = sorted(set(cells))
        self.index = {c: i for i, c in enumerate(self.cells)}
        src, dst = [], []
        for i, c in enumerate(self.cells):
            for s in deps.get(c, ()):
                j = self.index.get(s)
                if j is not None and j != i:
                    src.append(j)
                    dst.append(i)
        self.edges = tuple(zip((self.cells[j] for j in src), (self.cells[i] for i in dst)))
        self._g = Digraph(len(self.cells), src, dst)
        self.components = self._g.components()
        self.members = [tuple(self.cells[i] for i in m) for m in self._g.members()]

    def __len__(self):
        return len(self.members)

    def sinks(self):
        """The components no edge leaves, ascending."""
        return self._g.sinks()

    def predecessors(self, n):
        """The components with an edge into component ``n``, ascending."""
        return self._g.predecessors(n)

    def closed(self, nodes):
        """Per component of ``nodes``, its members with its ancestors'."""
        return [frozenset(self.cells[i] for i in m) for m in self._g.closed([[n] for n in nodes])]

    def ancestors(self, cells):
        """``cells`` (each in the graph) with all their ancestors."""
        seeds = sorted({self.components[self.index[c]] for c in cells})
        return frozenset(self.cells[i] for i in self._g.closed([seeds])[0])

    def depth(self):
        """The edges on the longest path between components, 0 without components."""
        return self._g.longest()


def closure_order(cells):
    """The sort key of a set of locations: smallest first, then by its members ascending, a
    total order on distinct sets."""
    return len(cells), sorted(cells)


def closures(deps, cells):
    """``(closures, graph)``: each sink SCC of the ``deps`` graph (``src -> loc``) over
    ``cells`` with its ancestors, in :func:`closure_order`, and the :class:`Graph`."""
    g = Graph(deps, cells)
    return tuple(sorted(g.closed(g.sinks()), key=closure_order)), g


def _feeding(cls, tainted):
    return tuple(i for i, c in enumerate(cls) if c & tainted)


def site_taints(comps):
    """``(pc, locations)`` of each load, store and control site of ``comps``: what taints its
    address or where control goes from it."""
    return [(pc, v) for (pc, kind), v in comps.sites.items() if kind != VALUE]


def _tainted(comps):
    return set().union(*(v for _pc, v in site_taints(comps))) & set(comps.persistent)


def edge_pairs(keys):
    """``(pc, next)`` of edge keys ``pc << 16 | next`` (an array, or uint64 bytes)."""
    e = np.frombuffer(keys, np.uint64) if isinstance(keys, bytes) else np.asarray(keys, np.int64)
    return list(zip((e >> 16).tolist(), (e & 0xFFFF).tolist()))


class Calls:
    """The calls of ``pc`` with ``A = acc`` from ``state`` (see :func:`machine`), ``remap``
    applied: a census recording ``cells`` that runs on as more calls are asked for."""

    # pylint: disable-next=too-many-arguments
    def __init__(self, state, pc, cells=(), *, acc=0, max_cycles=MAX_CYCLES, remap=None):
        self.state, self.pc, self.cells = state, pc, tuple(cells)
        self.kw = {"acc": acc, "max_cycles": max_cycles, "remap": remap}
        self.census, self.machine = Census(list(self.cells)), machine(state)
        self.failed = None

    @property
    def calls(self):
        """The calls run."""
        return self.census.calls

    def run(self, calls):
        """These calls run on to ``calls``; raises where a call fails, the
        census then holding it as its last, and on any call asked for after it."""
        if self.failed is not None and calls > self.calls:
            raise self.failed
        m, kw = self.machine, self.kw
        try:
            drive(
                lambda n: m.census(
                    self.census, self.pc, kw["acc"], kw["max_cycles"], n, kw["remap"]
                ),
                calls - self.calls,
                "census",
            )
        except RuntimeError as e:
            self.failed = e
            raise
        return self

    def rows(self, calls=None, cells=None):
        """uint8 ``[calls, len(cells)]``: the ``cells`` (of these calls' cells; all where None)
        at the entry of each of the first ``calls`` calls run (all where None), by column."""
        rows = _rows(self.census, self.cells)[:calls]
        if cells is None or tuple(cells) == self.cells:
            return rows
        col = {c: i for i, c in enumerate(self.cells)}
        return rows[:, [col[c] for c in cells]]

    def seen(self, name, calls):
        """``(items, at)``: the items of :meth:`~awhbitahl.native.Census.firsts`
        ``name`` first seen in the first ``calls`` calls, in order of first sight, and the call
        each was first seen in."""
        items, at = self.census.firsts()[name]
        at = np.frombuffer(at, np.uint32)
        n = int(np.searchsorted(at, calls))
        dtype = np.uint64 if name in ("edges", "accesses") else np.uint16
        return np.frombuffer(items, dtype)[:n], at[:n]


def _rows(cen, cells):
    """The census' rows of its ``cells`` as uint8 ``[calls, len(cells)]``, by column."""
    return np.frombuffer(cen.columns(), np.uint8).reshape(len(cells), cen.calls).T


def bit_facts(got):
    """``(sites, deps)`` of a bit-tracking ``Learner`` result ``got``: ``{loc: bits}`` some
    address or control site depends on, and ``{dst: [(src, rows)]}`` its end-of-call values'
    8x8 bit rows."""
    s = np.frombuffer(got.get("bit_sites", b""), np.uint64).astype(np.int64)
    s = s[(s >> 26) & 3 != 3]
    sites = {}
    for loc, bits in zip(((s >> 8) & 0x3FFFF).tolist(), (s & 0xFF).tolist()):
        sites[loc] = sites.get(loc, 0) | bits
    keys = np.frombuffer(got.get("bit_deps", b""), np.uint64).astype(np.int64)
    rows = np.frombuffer(got.get("bit_rows", b""), np.uint64)
    deps = {}
    for dst, src, m in zip((keys >> 32).tolist(), (keys & 0xFFFFFFFF).tolist(), rows.tolist()):
        deps.setdefault(dst, []).append((src, m))
    return sites, deps


def through(rows, bits):
    """The source bits 8x8 bit ``rows`` take ``bits`` of their destination from."""
    out = 0
    for i in range(8):
        if bits >> i & 1:
            out |= rows >> (8 * i) & 0xFF
    return out


def bit_masks(got, cells):
    """``{loc: mask}`` of the ``cells`` of a bit-tracking ``Learner`` result ``got`` whose
    mask is not every bit: the bits some address or control site depends on, with every bit
    of a location an end-of-call value's such bits depend on, to a fixed point."""
    need, deps = bit_facts(got)
    todo = list(need)
    while todo:
        dst = todo.pop()
        for src, m in deps.get(dst, ()):
            bits = through(m, need[dst])
            if bits & ~need.get(src, 0):
                need[src] = need.get(src, 0) | bits
                todo.append(src)
    return {c: need.get(c, 0) for c in cells if need.get(c, 0) != 0xFF}


def _by_loc(raw):
    """``{loc: set(src)}`` of uint64 ``loc << 32 | src`` bytes."""
    d = np.frombuffer(raw, np.uint64)
    out = {}
    for loc, src in zip((d >> 32).tolist(), (d & 0xFFFFFFFF).tolist()):
        out.setdefault(loc, set()).add(src)
    return out


def _sites(got):
    """``{(pc, kind): frozenset}`` of a ``Learner`` result's sites."""
    s = np.frombuffer(got["sites"], np.uint64)
    sites = {}
    for key, loc in zip((s >> SITE_BITS).tolist(), (s & ((1 << SITE_BITS) - 1)).tolist()):
        sites.setdefault((key >> 2, _KINDS[key & 3]), set()).add(loc)
    return {k: frozenset(v) for k, v in sites.items()}


def _components(got, calls, exclude):
    """:class:`Components` of a ``Learner`` result over ``calls`` calls, ``exclude`` never
    persistent."""
    locs = np.frombuffer(got["persistent"], np.uint32)
    persistent = tuple(locs[~excluded(locs, spans(exclude))].tolist())
    deps = {k: v - {k} for k, v in _by_loc(got["deps"]).items() if v - {k}}
    cls, g = closures(deps, persistent)
    comps = Components(
        persistent=persistent,
        deps={k: frozenset(v) for k, v in deps.items()},
        closures=cls,
        feed=frozenset(),
        feeding=(),
        edges=frozenset(edge_pairs(got["edges"])),
        sites=_sites(got),
        calls=calls,
        masks=bit_masks(got, persistent),
    )
    tainted = _tainted(comps)
    return replace(comps, feed=g.ancestors(tainted), feeding=_feeding(cls, tainted))
