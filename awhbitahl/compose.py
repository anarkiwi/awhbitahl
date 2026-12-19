"""Calls cut into segments, grouped into units by the state they read of each other, and the
orbit of every unit composed from its upstream units' (``docs/segmentation.md``).

Units, state cells and masks settle together, each round from the facts the round before
certified: every situation run is tainted bit by bit, to a fixed point.
"""

import collections
import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from cloudchaymber.flow.graph import control_dependence
from tqdm import tqdm

from awhbitahl import components as C
from awhbitahl import cost
from awhbitahl import segments as S
from awhbitahl.native import BASE, REG

__all__ = [
    "Composition",
    "Refused",
    "check",
    "closed",
    "compose",
    "cut_of",
    "situation_entry",
    "needs",
    "noted",
    "regs16",
    "situations",
]

#: The calls looked at to find where calls are cut, and the most of them left whole.
LOOK = 64
#: The most calls a unit is followed for.
CHAIN = 1 << 26
#: The calls whose masks, learned whole, start the rounds.
LEARN = 4096
#: The most rounds of growing masks, units and writable memory.
ROUNDS = 256
#: The most calls the check runs whole, and the calls among them it compares unit cells at.
PREFIX = 1 << 20
SAMPLES = 64
#: The most calls the sandwich of a closed composition plays before it refuses as inexact.
SANDWICH = 1 << 26

Refused = S.Refused


def _units_composed(core, *args, **kw):
    """``core.compose_units(*args, **kw)``, counted (:func:`~awhbitahl.cost.composed`)."""
    got = core.compose_units(*args, **kw)
    units = got.get("units", ())
    cost.composed(sum(u[8] for u in units), sum(u[2] for u in units))
    return got


@dataclass
class Composition:  # pylint: disable=too-many-instance-attributes
    """A composed orbit and what its runs touched.

    Per unit, ``cells`` it owns (each under its mask) and ``orbits`` ``(mu, lam)`` from call
    ``lead``, ``(0, 0)`` for a unit closed over its links' values; ``preperiod`` and
    ``period`` of all of them together from call 0, ``period`` 0 where a unit is closed;
    ``stats`` counts of situations (in all and per unit), closed units' steps, nodes per unit
    and rounds; per segment, ``stack`` ``(address, value)`` of the stack bytes its runs read
    before writing; ``folds`` per unit the upstream units folded into its state; ``native``
    the native composition that gave it, with every situation run and the cells at
    ``native["probes"]``, which :func:`check` and :func:`noted` read in place of composing again.
    """

    lead: int
    cuts: tuple
    starts: tuple
    regs: tuple
    groups: tuple
    cells: tuple
    masks: dict
    links: tuple
    writable: tuple
    orbits: tuple
    preperiod: int
    period: int
    accesses: np.ndarray = field(repr=False)
    edges: np.ndarray = field(repr=False)
    cycles: tuple = ()
    stats: dict = field(default_factory=dict)
    units: tuple = field(default=(), repr=False)
    volatile: tuple = ()
    whole: tuple = ()
    stack: tuple = ()
    folds: tuple = ()
    native: dict = field(default=None, repr=False, compare=False)


def _spans(addrs):
    """``(lo, hi)`` runs of the ints ``addrs``."""
    out = []
    for a in sorted(set(addrs)):
        if out and out[-1][1] == a:
            out[-1][1] = a + 1
        else:
            out.append([a, a + 1])
    return [tuple(s) for s in out]


def regs16(m):
    """The registers of MPU ``m`` by ``PcodeVM`` index."""
    p = m.p
    flags = [p & 1, p >> 1 & 1, p >> 2 & 1, p >> 3 & 1, p >> 4 & 1, p >> 6 & 1, p >> 7 & 1]
    return [m.a, m.x, m.y, m.sp, 0, 0, 0, 0, *flags, 0]


def cut_of(state, pc, *, acc=0, max_cycles=C.MAX_CYCLES):
    """``(cut, lead, trace)``: of :func:`~awhbitahl.segments.candidates` the PC calls of
    ``pc`` from ``state`` reach first, the calls left whole before the rest cut alike, and the
    :class:`~awhbitahl.segments.Trace` of :data:`LEARN` calls cut there; None where none cuts."""
    kw = {"acc": acc, "max_cycles": max_cycles}
    whole = S.cut(state, pc, 2 * LOOK, (), lead=LOOK, jobs=1, **kw)
    pcs = set(S.candidates(whole, state))
    if not pcs:
        return None
    probe = C.machine(state)
    for _ in range(LOOK):
        probe.run_to_rts(pc, acc, max_cycles)
    trace = probe.run_to_rts_traced(pc, acc, max_cycles)
    first = next((p for p in np.asarray(trace.pc).tolist() if p in pcs), None)
    if first is None:
        return None
    lead = 0
    while lead < LOOK:
        got = S.cut(state, pc, lead + LOOK, (first,), lead=lead, jobs=1, **kw)
        if got.odd is None:
            got = S.cut(state, pc, lead + LEARN, (first,), lead=lead, **kw)
            return (first, lead, got) if got.odd is None else None
        lead = max(lead + 1, got.odd[0])
    return None


def _regs(trace, entry):
    """Per segment of ``trace``, the 16 registers its runs start with: ``entry`` for the
    first, else what every run read before writing found (0: none read); None where runs
    found one otherwise."""
    out = [tuple(entry)]
    for seg in range(1, len(trace.starts)):
        regs = [0] * 16
        rows = trace.feed[(trace.feed[:, 0] == seg) & (trace.feed[:, 1] >= REG)]
        for loc, v in rows[:, 1:].tolist():
            if loc != BASE:
                if v < 0:
                    return None
                regs[loc - REG] = v
        out.append(tuple(regs))
    return out


def _stack(trace):
    """Per segment of ``trace``, ``(address, value)`` of the stack bytes it starts with that
    its runs or a later segment's read before the call writes them, each the one value every
    run found; None where runs found one otherwise. The first segment pushes its own."""
    n = len(trace.starts)

    def of(rows, seg):
        rows = rows[(rows[:, 0] == seg) & (rows[:, 1] >= 0x100) & (rows[:, 1] < 0x200)]
        return rows[:, 1].tolist(), rows[:, -1].tolist()

    out, later = [()] * n, {}
    for seg in range(n - 1, 0, -1):
        held = {}
        for loc, v in zip(*of(trace.feed, seg)):
            if v < 0 or held.setdefault(loc, v) != v:
                return None
        wrote = set(of(trace.stores, seg)[0])
        held.update((a, v) for a, v in later.items() if a not in wrote and a not in held)
        out[seg], later = tuple(sorted(held.items())), held
    return out


def needs(per_segment, sinks=None):
    """``(masks, entry)`` of per-segment learner results (a list of results per segment, in
    call order): ``{cell: bits}`` of the memory some control transfer, address or ``sinks``
    cell of a later call depends on, and per segment ``{loc: bits}`` its runs' such entry
    bits, to a fixed point; a segment's end values need what any later one or call needs."""
    facts = []
    for results in per_segment:
        sites, deps = collections.Counter(), collections.defaultdict(list)
        for r in results:
            si, de = C.bit_facts(r)
            for loc, b in si.items():
                sites[loc] |= b
            for dst, d in de.items():
                deps[dst].extend(d)
        facts.append((sites, deps))
    n = len(facts)
    entry = [collections.Counter() for _ in range(n)]
    masks = collections.Counter(sinks or {})
    grew = True
    while grew:
        grew = False
        for s in reversed(range(n)):
            later = collections.Counter(masks)
            for t in range(s + 1, n):
                for loc, b in entry[t].items():
                    later[loc] |= b
            sites, deps = facts[s]
            got = collections.Counter(sites)
            for dst, need in later.items():
                for src, rows in deps.get(dst, ()):
                    got[src] |= C.through(rows, need)
            for loc, b in got.items():
                if b & ~entry[s][loc]:
                    entry[s][loc] |= b
                    grew = True
                if loc < REG and b & ~masks[loc]:
                    masks[loc] |= b
                    grew = True
    return _nonzero(masks), [_nonzero(e) for e in entry]


def _nonzero(bits):
    """``bits`` (``{loc: bits}``) without its empty entries."""
    return {loc: b for loc, b in bits.items() if b}


def _layout(groups, masks, entry, feed, wrote):  # pylint: disable=too-many-locals,too-many-branches
    """``(groups, units)``: ``groups`` merged where units read each other's state or store a
    state cell in turns, upstream first; per unit ``(cells, links, exports)``. A cell's owner
    stores it last in the call, earlier storers export it; a read no ``entry`` bit needs is no link.
    """
    while True:
        unit_of = {s: u for u, g in enumerate(groups) for s in g}
        writers = collections.defaultdict(set)
        for s, stored in enumerate(wrote):
            for c in stored:
                if masks.get(c):
                    writers[c].add(s)
        g = nx.DiGraph()
        g.add_nodes_from(range(len(groups)))

        def tie(a, b):
            g.add_edges_from(((a, b), (b, a)))

        owner, over_of, cells = {}, {}, [[] for _ in groups]
        for c, segs in sorted(writers.items()):
            last = unit_of[max(segs)]
            by = collections.defaultdict(list)
            for s in segs:
                by[unit_of[s]].append(s)
            others = sorted((w for w in by if w != last), key=lambda w, by=by: max(by[w]))
            for w in others:
                (tie if max(by[w]) > min(groups[last]) else g.add_edge)(w, last)
            owner[c], over_of[c] = last, [(w, max(by[w])) for w in others]
            cells[last].append(c)
        exports = [[] for _ in groups]
        for c in sorted(over_of):
            for w, _ in over_of[c]:
                exports[w].append(c)
        index = {(w, c): k for w, cs in enumerate(exports) for k, c in enumerate(cs)}
        col = {c: i for cs in cells for i, c in enumerate(cs)}
        links = [[] for _ in groups]
        for c, over in sorted(over_of.items()):
            if over:
                o = owner[c]
                links[o].append(
                    (
                        min(groups[o]),
                        c,
                        masks[c],
                        None,
                        col[c],
                        False,
                        [(w, index[w, c]) for w, _ in over],
                    )
                )
        for s, fed in enumerate(feed):
            u = unit_of[s]
            for c in fed:
                o = owner.get(c)
                if o is None or o == u or not entry[s].get(c):
                    continue
                if u in {w for w, _ in over_of[c]}:
                    tie(u, o)
                    continue
                before = {t < s for t in writers[c] if unit_of[t] == o}
                if len(before) > 1:
                    tie(u, o)
                    continue
                over = (
                    []
                    if True in before
                    else [(w, index[w, c]) for w, last in over_of[c] if last < s]
                )
                g.add_edges_from((w, u) for w, _ in [(o, 0), *over])
                links[u].append((s, c, entry[s][c] & masks[c], o, col[c], True in before, over))
        dag = nx.condensation(g)
        order = nx.lexicographical_topological_sort(dag, key=lambda n: min(dag.nodes[n]["members"]))
        merged = [
            tuple(sorted(s for u in dag.nodes[n]["members"] for s in groups[u])) for n in order
        ]
        if merged == list(groups):
            units = [
                (sorted(cs), ls, [(c, masks[c]) for c in ex])
                for cs, ls, ex in zip(cells, links, exports)
            ]
            return tuple(groups), units
        groups = merged


def _settled(per_segment, writable):
    """:func:`needs` of ``per_segment`` (per segment, a learner result or a list of them),
    the masks of the ``writable`` memory alone."""
    lists = [r if isinstance(r, list) else [r] for r in per_segment]
    masks, entry = needs(lists)
    return {c: b for c, b in masks.items() if c in writable}, entry


def _grown(per_segment, feed, writable, whole):
    """``(masks, need)`` of :func:`_settled`, each writable byte of ``whole`` needed whole
    where a segment reads it (``feed`` per segment)."""
    masks, need = _settled(per_segment, writable)
    whole = set(whole) & set(writable)
    for c in whole:
        masks[c] = 0xFF
    for s, fed in enumerate(feed):
        for c in whole.intersection(fed):
            need[s][c] = 0xFF
    return masks, need


def tables():
    """The opcode tables the runs note their fetches and slots by (as the native
    ``compose_units`` takes them)."""
    # pylint: disable-next=import-outside-toplevel,cyclic-import
    from awhbitahl import facts as F

    return (*F.FETCH_TABLES, *F.SLOT_TABLES)


def _core():
    # pylint: disable-next=import-outside-toplevel,no-name-in-module
    from awhbitahl import _native

    return _native


def _lead(state, pc, acc, max_cycles, lead):
    """``(machine, accesses, edges)``: ``state``'s machine after ``lead`` whole calls of
    ``pc``, and the uint64 access and edge keys of those calls."""
    m = C.machine(state)
    acc_keys, edge_keys = [np.zeros(0, np.uint64)], [np.zeros(0, np.uint64)]
    for _ in range(lead):
        tr, log = m.run_to_rts_accesses(pc, acc, max_cycles)
        acc_keys.append(np.asarray(log, np.uint64))
        p = np.asarray(tr.pc, np.uint64)
        edge_keys.append(p[:-1] << 16 | p[1:])
    return m, np.concatenate(acc_keys), np.concatenate(edge_keys)


@dataclass
class _Run:  # pylint: disable=too-many-instance-attributes
    """What every round of a composition runs on: the memory and registers after the lead,
    the entry and its run limits, the cut, the segments and the writable memory."""

    ram: bytes
    entry: tuple
    pc: int
    acc: int
    max_cycles: int
    cut: int
    segs: list
    writable: set
    volatile: list

    def args(self, units):
        """The arguments of the native ``compose_units`` and ``learn_units`` for ``units``."""
        return (
            self.ram,
            self.entry,
            self.pc,
            self.acc,
            self.max_cycles,
            [self.cut],
            self.segs,
            units,
            _spans(self.writable),
            self.volatile,
        )


def _span(comp):
    """The calls after the lead that :func:`check` samples: the first :data:`PREFIX` calls of
    ``comp``'s orbit (all of them where a unit is closed)."""
    calls = comp.preperiod + comp.period if comp.period else PREFIX
    return max(1, min(PREFIX, calls) - comp.lead)


def _spread(span):
    """:data:`SAMPLES` calls spread over ``span`` calls."""
    return sorted({int(t) for t in np.linspace(0, span - 1, SAMPLES)})


def _probes(comp):
    """:data:`SAMPLES` calls after the lead, spread over :func:`_span`."""
    return _spread(_span(comp))


def _sampled(comp):
    """``(probes, probed)`` of ``comp``'s own composition (``native``): its probes within
    :func:`_span`, and per unit its cells at them (for a closed unit, its nodes)."""
    got, span = comp.native, _span(comp)
    keep = [k for k, t in enumerate(got["probes"]) if t < span]
    probed = []
    for cs, shut, row in zip(comp.cells, closed(comp), got["probed"]):
        n = len(cs)
        probed.append(row if shut else b"".join(row[k * n : (k + 1) * n] for k in keep))
    return [got["probes"][k] for k in keep], probed


def closed(comp):
    """Per unit of ``comp``, whether it is closed over its links' values (its orbit
    ``(0, 0)``) rather than followed."""
    return [lam == 0 for _, lam in comp.orbits]


def _probed_alike(state, comp, how, probes, probed):
    """Whether the cells of ``comp``'s units, under their masks, of the calls ``how``
    ``(pc, acc, max_cycles, ran)`` run whole from ``state`` (read from the census of ``ran``, a
    :class:`~.components.Calls`, where given) are as ``probed``: a followed unit's at each call
    of ``probes``, a closed unit's at every call after the lead up to the last of them among
    the nodes it reaches."""
    cells = [c for cs in comp.cells for c in cs]
    if not cells:
        return True
    pc, acc, max_cycles, ran = how
    if ran is not None:
        n = comp.lead + probes[-1] + 1
        rows = ran.run(n).rows(n, cells)
    else:
        rows = C.trajectory(
            state, pc, cells, comp.lead + probes[-1], acc=acc, max_cycles=max_cycles
        )
    rows = rows & np.array([comp.masks[c] for c in cells], np.uint8)
    at, col = [comp.lead + t for t in probes], 0
    for cs, shut, got in zip(comp.cells, closed(comp), probed):
        mine, col = rows[:, col : col + len(cs)], col + len(cs)
        if not cs:
            continue
        if shut:
            nodes = {got[k : k + len(cs)] for k in range(0, len(got), len(cs))}
            seen = np.unique(mine[comp.lead : at[-1] + 1], axis=0)
            if any(row.tobytes() not in nodes for row in seen):
                return False
        elif not np.array_equal(np.frombuffer(got, np.uint8).reshape(len(probes), -1), mine[at]):
            return False
    return True


def _units(groups, layout, masks):
    """The native unit specs of ``groups`` laid out as ``layout`` under ``masks``."""
    return [
        (list(g), [(c, masks[c]) for c in cs], ls, ex) for g, (cs, ls, ex) in zip(groups, layout)
    ]


def _learned(core, run, units, got):
    """Per segment, the learner results of the situations of composition ``got``."""
    e = np.frombuffer(got["edges"], np.uint64)
    edges = list(zip((e >> 16).tolist(), (e & 0xFFFF).tolist()))
    cd = control_dependence(edges + [(x, -1) for x in got["exits"]])
    control = {p: sorted(b) for p, b in cd.items()}
    learned = core.learn_units(*run.args(units), got["situations"], control)
    if isinstance(learned, dict):
        raise Refused(learned["failed"], learned["detail"])
    return learned


def _seed(core, run, state, fixed=False):
    """Per segment, the learner results of :data:`LEARN` calls of ``run`` cut whole, the
    memory they write added to ``run``'s writable memory (refused instead where ``fixed``)."""
    probe = C.machine(state)
    try:
        cd, written = C.control(probe, run.pc, LEARN, acc=run.acc, max_cycles=run.max_cycles)
    except RuntimeError as e:
        raise Refused("calls", str(e)) from e
    vol = {a for lo, hi in run.volatile for a in range(lo, hi)}
    more = set(written) - vol - set(range(0x100, 0x200)) - run.writable
    if fixed and more:
        raise Refused("store", "the calls store $%04X, outside the writable memory" % min(more))
    run.writable |= more
    plain = [([s], [], [], []) for s in range(len(run.segs))]
    real = core.learn_units(*run.args(plain), None, cd, LEARN)
    if isinstance(real, dict):
        raise Refused(real["failed"], real["detail"])
    return real


def _segs(starts, regs, stack):
    """The native segment specs of segments from ``starts`` with ``regs`` and ``stack``."""
    n = len(starts)
    return [
        (starts[s], s == 0, starts[s + 1] if s + 1 < n else None, list(regs[s]), list(stack[s]))
        for s in range(n)
    ]


def _setup(state, pc, acc, max_cycles, volatile):
    """``(run, lead, accesses, edges, trace, machine)`` of a composition of the calls of
    ``pc`` from ``state``: the rounds' :class:`_Run`, the lead and its accesses and edges."""
    found = cut_of(state, pc, acc=acc, max_cycles=max_cycles)
    if found is None:
        raise Refused("segments", "no PC cuts every call alike")
    cut, lead, trace = found
    m, lead_acc, lead_edges = _lead(state, pc, acc, max_cycles, lead)
    regs, stack = _regs(trace, regs16(m)), _stack(trace)
    if regs is None:
        raise Refused("registers", "a segment starts with registers that differ between runs")
    if stack is None:
        raise Refused("stack", "a segment starts with stack bytes that differ between runs")
    segs = _segs(trace.starts, regs, stack)
    volatile_at = {a for r in volatile for a in r}
    writable = {
        int(a)
        for a in trace.stores[:, 1].tolist()
        if a < 0x10000 and not 0x100 <= a < 0x200 and a not in volatile_at
    }
    held = (m.a, m.x, m.y, m.sp, m.p)
    vol = [(r.start, r.stop) for r in volatile]
    run = _Run(bytes(m.memory), held, pc, acc, max_cycles, cut, segs, writable, vol)
    return run, lead, lead_acc, lead_edges, trace, m


# pylint: disable-next=too-many-locals,too-many-arguments
# pylint: disable-next=too-many-arguments
def compose(
    state, pc, *, acc=0, max_cycles=C.MAX_CYCLES, volatile=(), probes=(), whole=(), folds=None
):
    """The :class:`Composition` of the calls of ``pc`` from ``state`` (an MPU), the bytes of
    ``whole`` state wherever read, with each unit's cells at each call of ``probes`` (from the
    first cut call) in ``stats["probed"]``; :class:`Refused` where a run or it is refused.
    ``folds`` (a :attr:`Composition.folds`) is tried first in a round of as many units, in
    place of racing the choices of what to fold."""
    clock = collections.Counter()
    t0 = time.perf_counter()
    run, lead, lead_acc, lead_edges, trace, m = _setup(state, pc, acc, max_cycles, volatile)
    keep = not probes
    probes = probes or _spread(max(1, PREFIX - lead))
    n = len(run.segs)
    feed = [
        sorted({int(c) for s, c in trace.feed[:, :2].tolist() if s == k and c < REG})
        for k in range(n)
    ]
    wrote = [
        sorted({int(c) for s, c in trace.stores[:, :2].tolist() if s == k and c < REG})
        for k in range(n)
    ]
    core = _core()
    groups = tuple((s,) for s in range(n))
    clock["cut"] += time.perf_counter() - t0
    t0 = time.perf_counter()
    real = _seed(core, run, m)
    clock["learn calls"] += time.perf_counter() - t0
    masks, need = _grown(real, feed, run.writable, whole)
    progress = tqdm(range(1, ROUNDS + 1), desc="compose", unit="round", leave=False)
    chose = (None, None)
    for rounds in progress:
        groups, layout = _layout(groups, masks, need, feed, wrote)
        units = _units(groups, layout, masks)
        progress.set_postfix(units=len(groups), cells=sum(len(u[1]) for u in units))
        t0 = time.perf_counter()
        given = chose[1] if _nested(chose[0]) == _nested(units) else None
        got = None
        if given is None and folds is not None and len(folds) == len(units):
            hint = [list(f) for f in folds]
            got = _units_composed(
                core, *run.args(units), CHAIN, list(probes), tables(), every=keep, folds=hint
            )
            got = None if "failed" in got else got
        if got is None:
            got = _units_composed(
                core, *run.args(units), CHAIN, list(probes), tables(), every=keep, folds=given
            )
        clock["compose"] += time.perf_counter() - t0
        if "failed" in got:
            if got["failed"] == "store":
                run.writable.add(got["at"])
                continue
            raise Refused(got["failed"], got["detail"])
        progress.set_postfix(units=len(groups), situations=len(got["situations"]))
        chose = (units, [list(u[4]) for u in got["units"]])
        t0 = time.perf_counter()
        learned = _learned(core, run, units, got)
        clock["learn situations"] += time.perf_counter() - t0
        both = [[r, l] for r, l in zip(real, learned)]
        grown, grown_need = _grown(both, got["feed"], run.writable, whole)
        same = (grown, grown_need) == (masks, need) and _layout(
            groups, masks, need, got["feed"], got["wrote"]
        ) == (groups, layout)
        feed, wrote, masks, need = got["feed"], got["wrote"], grown, grown_need
        if same:
            break
    else:
        raise Refused("rounds", "the units and their masks do not settle")
    stats = {
        "rounds": rounds,
        "situations": sum(u[2] for u in got["units"]),
        "steps": sum(u[3] for u in got["units"]),
        "folded": [u[4] for u in got["units"]],
        "closed": [u[5] for u in got["units"]],
        "nodes": [u[6] for u in got["units"]],
        "moduli": [list(u[7]) for u in got["units"]],
        "spent": [u[8] for u in got["units"]],
        "runs": [u[2] for u in got["units"]],
        "seconds": {k: round(v, 3) for k, v in clock.items()},
    }
    if not keep:
        stats["probed"] = got["probed"]
    laid = (groups, layout, units, masks)
    comp = _composition(run, lead, (lead_acc, lead_edges), laid, got, stats)
    comp.whole = tuple(sorted(whole))
    comp.folds = tuple(tuple(u[4]) for u in got["units"])
    if keep:
        comp.native = {**got, "probes": probes}
    return comp


def _composition(run, lead, led, laid, got, stats):  # pylint: disable=too-many-arguments
    """The :class:`Composition` of ``run``'s composition ``got`` after ``lead`` calls (``led``
    their access and edge keys), ``laid`` its ``(groups, layout, units, masks)``."""
    groups, layout, units, masks = laid
    return Composition(
        lead,
        (run.cut,),
        tuple(s[0] for s in run.segs),
        tuple(tuple(s[3]) for s in run.segs),
        groups,
        tuple(tuple(cs) for cs, _, _ in layout),
        masks,
        tuple(tuple(ls) for _, ls, _ in layout),
        tuple(_spans(run.writable)),
        tuple((u[0], u[1]) for u in got["units"]),
        lead + got["mu"],
        got["lam"],
        np.unique(np.concatenate([np.frombuffer(got["accesses"], np.uint64), led[0]])),
        np.unique(np.concatenate([np.frombuffer(got["edges"], np.uint64), led[1]])),
        tuple(got["cycles"]),
        stats,
        tuple(units),
        tuple(run.volatile),
        stack=tuple(tuple(tuple(b) for b in s[4]) for s in run.segs),
    )


def _nested(value):
    """``value`` with every list in it, at any depth, made a tuple."""
    if isinstance(value, (list, tuple)):
        return tuple(_nested(v) for v in value)
    return value


def _rerun(state, comp, pc, acc, max_cycles):
    """``(run, accesses, edges, machine)``: the :class:`_Run` ``comp`` names for the calls of
    ``pc`` from ``state``, and its lead's access and edge keys."""
    m, lead_acc, lead_edges = _lead(state, pc, acc, max_cycles, comp.lead)
    stack = comp.stack or [()] * len(comp.starts)
    segs = _segs(comp.starts, comp.regs, stack)
    writable = {a for lo, hi in comp.writable for a in range(lo, hi)}
    held = (m.a, m.x, m.y, m.sp, m.p)
    run = _Run(bytes(m.memory), held, pc, acc, max_cycles, comp.cuts[0], segs, writable, [])
    run.volatile = [tuple(v) for v in comp.volatile]
    return run, lead_acc, lead_edges, m


def check(state, comp, pc, *, acc=0, max_cycles=C.MAX_CYCLES, notes=None, calls=None):
    """``(failed, detail)`` where ``comp`` (a :class:`Composition`) is not what the calls of
    ``pc`` from ``state`` do, None where every run it names is as it claims, runs alike with
    the writable memory outside its state changed, its units' cells at sampled calls are those
    of the calls run whole, and its masks and units are the fixed point its own runs' taint
    gives; ``notes``, a dict where given, takes what its runs show (:func:`noted`); ``calls``
    a :class:`~.components.Calls` of the calls whose census records the units' cells, read in
    place of running them again."""
    run, lead_acc, lead_edges, m = _rerun(state, comp, pc, acc, max_cycles)
    core, units = _core(), [tuple(u) for u in comp.units]
    if comp.native is not None:
        got = comp.native
        probes, probed = _sampled(comp)
    else:
        probes = _probes(comp)
        got = _units_composed(
            core, *run.args(units), CHAIN, probes, tables(), every=True, folds=_folds(comp)
        )
        probed = got.get("probed")
    if "failed" in got:
        return got["failed"], got["detail"]
    if notes is not None:
        notes.update(got["noted"])
    wrong = core.verify_transitions(*run.args(units), got["every"])
    if wrong is not None:
        return wrong["failed"], wrong["detail"]
    if not _probed_alike(state, comp, (pc, acc, max_cycles, calls), probes, probed):
        return "probes", "the units' cells run whole differ from the composed nodes"
    orbits = tuple((u[0], u[1]) for u in got["units"])
    if (orbits, comp.lead + got["mu"], got["lam"]) != (comp.orbits, comp.preperiod, comp.period):
        return "orbit", "the units' orbits are %r from call %d" % (orbits, comp.lead)
    accesses = np.unique(np.concatenate([np.frombuffer(got["accesses"], np.uint64), lead_acc]))
    edges = np.unique(np.concatenate([np.frombuffer(got["edges"], np.uint64), lead_edges]))
    if not (np.array_equal(accesses, comp.accesses) and np.array_equal(edges, comp.edges)):
        return "accesses", "the runs make other accesses or take other edges"
    try:
        real = _seed(core, run, m, fixed=True)
        learned = _learned(core, run, units, got)
    except Refused as e:
        return e.failed, e.detail
    both = [[r, l] for r, l in zip(real, learned)]
    masks, need = _grown(both, got["feed"], run.writable, comp.whole)
    if masks != dict(comp.masks):
        return "masks", "the runs need other bits of the state"
    groups, layout = _layout(comp.groups, masks, need, got["feed"], got["wrote"])
    if _nested(_units(groups, layout, masks)) != _nested(comp.units):
        return "units", "the runs read the units' state otherwise"
    return None


def noted(state, comp, pc, *, acc=0, max_cycles=C.MAX_CYCLES):
    """What the runs of ``comp`` (a :class:`Composition` of the calls of ``pc`` from
    ``state``) show beside its accesses (the native ``compose_units``' ``noted``)."""
    if comp.native is not None:
        return comp.native["noted"]
    run, _, _, _ = _rerun(state, comp, pc, acc, max_cycles)
    units = [tuple(u) for u in comp.units]
    got = _units_composed(_core(), *run.args(units), CHAIN, [], tables(), folds=_folds(comp))
    if "failed" in got:
        raise Refused(got["failed"], got["detail"])
    return got["noted"]


def _folds(comp):
    """``comp``'s upstream units folded into each unit's state, None where it records none."""
    return [list(f) for f in comp.folds] if comp.folds else None


def situations(state, comp, pc, *, acc=0, max_cycles=C.MAX_CYCLES):
    """``(ram, regs, situations)`` of ``comp`` (a :class:`Composition` of the calls of ``pc``
    from ``state``): the memory and ``(a, x, y, sp, p)`` after its lead, and its first
    situation run of each class as ``(unit, node, links)``."""
    run, _, _, _ = _rerun(state, comp, pc, acc, max_cycles)
    units = [tuple(u) for u in comp.units]
    got = _units_composed(_core(), *run.args(units), CHAIN, [], folds=_folds(comp))
    if "failed" in got:
        raise Refused(got["failed"], got["detail"])
    return run.ram, run.entry, [(u, bytes(n), bytes(ls)) for u, n, ls in got["situations"]]


def situation_entry(ram, unit, node, links):
    """The memory ``ram`` with the cells of ``unit`` (a native unit spec of a
    :class:`Composition`) holding ``node`` and its link cells ``links``, each under its mask:
    the entry of a whole call that meets the situation."""
    mem = bytearray(ram)
    _, cells, ls, _ = unit
    held = [(c, m, v) for (c, m), v in zip(cells, node)]
    held += [(link[1], link[2], v) for link, v in zip(ls, links)]
    for c, m, v in held:
        if c < 0x10000:
            mem[c] = mem[c] & ~m & 0xFF | v & m
    return bytes(mem)
