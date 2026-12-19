"""Run facts from one observed run, a model of what it showed, and the one proof the model
chooses (docs/planned.md)."""

import math
import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from cloudchaymber import masks as M
from cloudchaymber.flow.graph import control_dependence
from tqdm import tqdm

from awhbitahl import components as C
from awhbitahl import compose as K
from awhbitahl import facts as F
from awhbitahl import runfacts as R
from awhbitahl._native import Observation  # pylint: disable=no-name-in-module
from awhbitahl.native import REG, periods_of

__all__ = ["Model", "Unit", "Unproven", "Watched", "certify", "model", "observe", "prove", "table"]

#: The calls run whole before the cut is chosen.
LOOK = 64
#: The calls the observation runs before its first model.
FIRST = 1 << 12
#: How many times longer the observation is run where its model chooses no proof, up to
#: :data:`SECOND` calls; twice as long from there.
GROW = 8
#: The calls the observation is run :data:`GROW` times longer up to.
SECOND = 1 << 18
#: The most situations one unit's closure runs before it is refused.
SITUATIONS = 1 << 24
#: The most calls an observation runs.
LIMIT = F.LIMIT
#: The witness phases the reach of a closed unit is computed over at most.
WITNESSES = 1 << 16
_SP = REG + 3

Unproven = R.Unproven


@dataclass
class Unit:  # pylint: disable=too-many-instance-attributes
    """Segments followed together.

    Attributes:
        segs: their places in the call.
        state: ``{address: mask}`` of the memory they read before writing and write.
        links: ``(segment, location, mask)`` they read before writing that others write.
        above: the units it reads, directly or through others.
        orbit: ``(mu, lam)`` from the window's first call where its state and that of the
            units above repeat together within the observed calls, else None.
        core: the state no link reaches, by the taint of its segments' runs.
        lam: the core's period, None where the observed calls show none.
        periods: per link, the period of its values at its segment's starts, None where
            its source shows none.
        kind: ``"run"`` (proven periodic by the calls observed), ``"close"`` (closed over
            its links by congruence of phases) or ``"open"`` (neither yet).
    """

    segs: tuple
    state: dict
    links: tuple
    above: frozenset = frozenset()
    orbit: tuple | None = None
    core: tuple = ()
    lam: int | None = None
    periods: tuple = ()
    kind: str = "open"

    @property
    def rest(self):
        """The state outside the core, ascending."""
        return tuple(sorted(set(self.state) - set(self.core)))


@dataclass
class Model:  # pylint: disable=too-many-instance-attributes
    """What one observation shows, and the proof it chooses.

    Attributes:
        calls: the calls observed.
        cut: the PC the calls are cut at, None for whole calls.
        start: the first call of the window the segments' columns are read over.
        masks: ``{location: bits}`` some address or control transfer depends on.
        need: per segment, ``{location: bits}`` of its starts that its runs need.
        feed: the memory read before written, written and needed.
        repeat: ``(mu, lam, by)`` of the whole state's first repeat within the calls, ``by``
            ``"determinism"`` (every byte) or ``"taint"`` (the needed bits), else None.
        units: the :class:`Unit` of each group of segments, those read first.
        why: what kept the segments from a model, where they have none.
        kind, strategy: the kind of routine and the proof chosen (:func:`decide`).
        cost: ``{"calls", "situations"}`` the proof is predicted to take.
        last: ``{"edge", "access", "written"}``: the call that showed the last new one.
    """

    calls: int
    cut: int | None
    start: int = 0
    masks: dict = field(default_factory=dict, repr=False)
    need: tuple = field(default=(), repr=False)
    feed: tuple = ()
    repeat: tuple | None = None
    units: tuple = ()
    why: str = ""
    kind: str = "undecided"
    strategy: str = "observe further"
    cost: dict = field(default_factory=dict)
    last: dict = field(default_factory=dict)
    inv: tuple = field(default=(), repr=False)
    columns: tuple = field(default=(), repr=False)
    deps: tuple = field(default=(), repr=False)


class _Bar(tqdm):
    """A progress bar with no monitor thread."""

    monitor_interval = 0


class Watched:
    """One run of the calls of ``pc`` from ``state``, run on as more is asked of it."""

    def __init__(self, state, pc, volatile=()):
        self.state, self.pc = bytes(state)[:0x10000], pc
        self.volatile = tuple(volatile)
        m = C.machine(self.state)
        regs = (m.a, m.x, m.y, m.sp, m.p)
        self.obs = Observation(self.state, regs, pc, 0, F.MAX_CYCLES, list(K.tables()), LOOK)
        self.seconds = 0.0

    @property
    def calls(self):
        """The calls run."""
        return self.obs.calls

    def run(self, calls):
        """Run on to ``calls`` calls; :class:`Unproven` where one does not return."""
        more = calls - self.obs.calls
        t = time.perf_counter()
        with _Bar(total=more, desc="observe", unit="call", disable=more <= SECOND) as bar:
            while self.obs.calls < calls:
                n = min(C.CHUNK * 8, calls - self.obs.calls)
                try:
                    self.obs.run(n)
                except RuntimeError as e:
                    raise Unproven(f"entry ${self.pc:04X}: {e}") from e
                bar.update(n)
        self.seconds += time.perf_counter() - t
        return self

    def excluded(self, loc):
        """Whether ``loc`` is taken to carry no state: the stack page and the volatile."""
        return loc < REG and (0x100 <= loc < 0x200 or any(a <= loc < b for a, b in self.volatile))


def observe(state, pc, volatile=(), calls=FIRST):
    """A :class:`Watched` of ``calls`` calls of ``pc`` from ``state``."""
    return Watched(state, pc, volatile).run(calls)


def _columns(got, calls, image=None, written=None):
    """``{location: (first call, uint8 values)}`` of native columns ``got`` over ``calls``
    calls: a memory byte tracked from before its first write holds ``image``'s until then."""
    out = {}
    for loc, start, raw in zip(*got):
        col = np.frombuffer(raw, np.uint8)
        start = calls - len(col)
        if image is not None and loc < REG and start <= written.get(loc, calls) + 1:
            col = np.concatenate([np.full(start, image[loc], np.uint8), col])
            start = 0
        out[loc] = (start, col)
    return out


def _rows(cols, cells, start, masks):
    """uint8 ``[calls, len(cells)]`` of columns ``cols`` from call ``start``, masked."""
    if not cells:
        return np.zeros((0, 0), np.uint8)
    rows = np.stack([cols[c][1][start - cols[c][0] :] for c in cells], axis=1)
    return np.ascontiguousarray(rows & np.array([masks.get(c, 0xFF) for c in cells], np.uint8))


def _repeat(rows):
    """``(mu, lam)`` of the first row of ``rows`` equal to an earlier one, None where none
    is or the rows from ``mu`` on do not all repeat ``lam`` later."""
    if rows.shape[1] == 0:
        return (0, 1)
    first = periods_of(rows, [list(range(rows.shape[1]))])[0][0]
    if first is None:
        return None
    mu, lam = first
    return (mu, lam) if np.array_equal(rows[mu:-lam], rows[mu + lam :]) else None


def _learned(seen):
    """Per segment, the taint of one run of each class the observation saw."""
    firsts = seen.obs.firsts()
    e = np.frombuffer(firsts["edges"][0], np.uint64)
    edges = list(zip((e >> 16).tolist(), (e & 0xFFFF).tolist()))
    cd = control_dependence(edges + [(x, -1) for x in firsts["exits"]])
    return seen.obs.learn({p: sorted(b) for p, b in cd.items()}, seen.obs.cut is not None)


def _last(firsts):
    """The call that showed the last new edge, access and written location."""
    names = {"edge": "edges", "access": "accesses", "written": "written"}
    at = {k: np.frombuffer(firsts[v][1], np.uint32) for k, v in names.items()}
    return {k: int(v[-1]) if len(v) else 0 for k, v in at.items()}


def _whole(seen, cols, cells, masks):
    """``(mu, lam, by)`` of the first repeat of the whole state at the calls' entries: every
    byte of every location tracked, else the bits ``masks`` of ``cells``."""
    every = [c for c in cols if not seen.excluded(c) and c != _SP]
    start = max((cols[c][0] for c in every), default=0)
    got = _repeat(_rows(cols, every, start, {})) if start < seen.calls else None
    if got is not None:
        return (start + got[0], got[1], "determinism")
    cells = [c for c in cells if c in cols]
    start = max((cols[c][0] for c in cells), default=0)
    got = _repeat(_rows(cols, cells, start, masks)) if start < seen.calls else None
    return None if got is None else (start + got[0], got[1], "taint")


def model(seen):
    """The :class:`Model` of what ``seen`` (a :class:`Watched`) has shown so far."""
    obs, calls = seen.obs, seen.calls
    firsts, learned = obs.firsts(), _learned(seen)
    w = firsts["written"]
    written = dict(zip(np.frombuffer(w[0], np.uint32).tolist(), np.frombuffer(w[1], np.uint32).tolist()))
    image = np.frombuffer(seen.state, np.uint8)
    cols = _columns(obs.at_call(), calls, image, written)
    out = Model(calls, obs.cut, last=_last(firsts))
    if obs.cut is None:
        comps = C._components(learned[0], calls, R._exclude(seen.volatile))  # pylint: disable=protected-access
        out.masks = {c: comps.masks.get(c, 0xFF) for c in comps.feed}
        out.feed = tuple(sorted(comps.feed))
        out.need = (dict(out.masks),)
    else:
        needs, entry = K.needs([[r] for r in learned])
        out.masks = {c: b for c, b in needs.items() if c in written and not seen.excluded(c)}
        out.feed, out.need = tuple(sorted(out.masks)), tuple(entry)
    regs = {c: b for c, b in out.need[0].items() if c >= REG and c != _SP}
    out.repeat = _whole(seen, cols, [*out.feed, *regs], {**regs, **out.masks})
    if obs.cut is not None:
        _units(seen, out, cols, learned, written)
    return decide(out)


def _window(seen, segs):
    """The first call from which every call is cut as the last and every segment's columns
    are recorded, None where the last call's cut is its own."""
    shapes = np.frombuffer(seen.obs.shapes()[1], np.uint16)
    odd = np.flatnonzero(shapes != shapes[-1])
    start = int(odd[-1]) + 1 if len(odd) else 0
    start = max([start, *(max(s["at_start"][1], default=0) for s in segs)])
    return start if start < seen.calls else None


def _units(seen, out, cols, learned, written):  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    """Fill ``out`` with the units of the cut calls of ``seen`` and what each one's columns
    show; ``out.why`` says what keeps them from a model where something does."""
    segs = seen.obs.segments()
    start = _window(seen, segs)
    if start is None or seen.calls - start < 2:
        out.why = "the calls are not yet cut alike"
        return
    n, k = seen.calls - start, len(segs)
    out.start = start
    at = [{c: v[-n:] for c, (_, v) in _columns(s["at_start"], seen.calls).items()} for s in segs]
    if any(len(v) != n for a in at for v in a.values()) or len(out.need) != k:
        out.why = "a segment does not run in every call"
        return
    inv = [{c: int(v[0]) for c, v in a.items() if (v == v[0]).all()} for a in at]
    keys = [
        {c: out.need[s].get(c, 0) for c in at[s] if c not in inv[s] and out.need[s].get(c, 0)}
        for s in range(k)
    ]
    out.inv, out.columns = tuple(inv), tuple(at)
    if any(c >= REG for ks in keys for c in ks):
        out.why = "a segment starts with a register that differs between calls"
        return
    wrote = [set(s["wrote"]) for s in segs]
    g = nx.DiGraph()
    g.add_nodes_from(range(k))
    for s in range(k):
        for c in keys[s]:
            for j in range(k):
                if j != s and c in wrote[j]:
                    g.add_edge(j, s)
                    if c in wrote[s]:
                        g.add_edge(s, j)
    deps = [C._by_loc(r["deps"]) for r in learned]  # pylint: disable=protected-access
    out.deps = tuple(deps)
    while True:
        units, tie = _laid(seen, out, (g, keys, wrote, cols, at, deps, start))
        if tie is None:
            break
        g.add_edges_from([tie, tie[::-1]])
    out.units = tuple(units)


def _laid(seen, out, given):  # pylint: disable=too-many-locals
    """``(units, tie)``: the units of segment graph ``g`` with what their columns show, or
    the two segments a link ties into one unit: its source's values show no period."""
    g, keys, wrote, cols, at, deps, start = given
    dag = nx.condensation(g)
    order = list(nx.lexicographical_topological_sort(dag, key=lambda u: min(dag.nodes[u]["members"])))
    units, unit_of = [], {}
    for u in order:
        mine = tuple(sorted(dag.nodes[u]["members"]))
        own = set().union(*(wrote[s] for s in mine))
        state = {c: out.masks.get(c, 0) | keys[s][c] for s in mine for c in keys[s] if c in own}
        links = tuple((s, c, keys[s][c]) for s in mine for c in sorted(keys[s]) if c not in own)
        above = frozenset(unit_of[s] for a in nx.ancestors(dag, u) for s in dag.nodes[a]["members"])
        unit = Unit(mine, state, links, above)
        for s in mine:
            unit_of[s] = len(units)
        cells = sorted(set(state).union(*(units[a].state for a in above)))
        if all(units[a].kind == "run" for a in above):
            unit.orbit = _repeat(_rows(cols, cells, start, out.masks))
        if unit.orbit is not None:
            unit.kind = "run"
            units.append(unit)
            continue
        each = {c: _period(_rows(cols, [c], start, out.masks)[:, 0]) for c in state}
        unit.core = tuple(sorted(c for c, p in each.items() if p is not None))
        unit.lam = math.lcm(*(each[c] for c in unit.core))
        if 2 * unit.lam > seen.calls - start:
            unit.lam = None
        periods = []
        for s, c, mask in links:
            src = sorted({unit_of[j] for j in range(len(wrote)) if c in wrote[j] and j in unit_of})
            known = [_known(units[w], c) for w in src]
            if any(p is None for p in known):
                bad = next(w for w, p in zip(src, known) if p is None)
                if units[bad].kind == "close":
                    return None, (units[bad].segs[0], mine[0])
                periods.append(None)
                continue
            periods.append(_divisor(at[s][c] & mask, math.lcm(*known)))
        unit.periods = tuple(periods)
        if unit.lam is not None and all(p is not None for p in periods):
            unit.kind = "close"
        units.append(unit)
    return units, None


def _known(unit, cell):
    """The period ``unit`` gives its cell ``cell`` at every later call: its orbit's where the
    calls observed prove it, its core's where the cell is of the core, else None."""
    if unit.kind == "run":
        return unit.orbit[1]
    if unit.kind == "close" and cell in unit.core:
        return unit.lam
    return None


def _period(col, width=64):
    """The least period the second half of ``col`` repeats with, seen twice over at least,
    None where it shows none: sought among the places its last ``width`` values recur."""
    col = np.ascontiguousarray(col[len(col) // 2 :])
    n = len(col)
    if n < 2 * width:
        return None
    if (col == col[0]).all():
        return 1
    wide = np.lib.stride_tricks.sliding_window_view(col, width)
    same = np.flatnonzero((wide == wide[-1]).all(axis=1))
    steps = same[-1] - same[-2::-1]
    steps = steps[2 * steps <= n]
    probe = n - 1 - np.arange(0, n // 2, max(1, n // 64))
    steps = steps[(col[probe[None, :] - steps[:, None]] == col[probe]).all(axis=1)]
    for p in steps.tolist():
        if np.array_equal(col[:-p], col[p:]):
            return p
    return None


def _divisor(col, period):
    """The least divisor of ``period`` the last values of ``col`` repeat with, None where
    they do not repeat with ``period`` over a period and the values before."""
    if 2 * period > len(col):
        return None
    tail = col[-2 * period :]
    for p in range(1, period + 1):
        if period % p == 0 and np.array_equal(tail[:-p], tail[p:]):
            return p
    return None


def _fan(unit, out, k):
    """The most values link ``k`` of ``unit`` holds over the calls of one phase class."""
    s, c, mask = unit.links[k]
    lam = unit.periods[k]
    g = math.gcd(unit.lam, lam)
    col = (out.columns[s][c] & mask)[-lam:]
    return max(len(np.unique(col[r::g])) for r in range(g))


def _least(unit, out):
    """The fewest situations closing ``unit`` runs: each phase of its core with each value
    a link holds there."""
    return unit.lam * (1 + sum(_fan(unit, out, k) - 1 for k in range(len(unit.links))))


def decide(out):
    """``out`` with its kind, the proof chosen and its predicted cost: the decision table of
    docs/planned.md, a function of the model alone."""
    if out.repeat is not None:
        mu, lam, by = out.repeat
        out.kind = "whole state repeats"
        out.strategy = f"follow to the repeat, by {by}"
        out.cost = {"calls": mu + lam, "situations": 0}
    elif out.units and all(u.kind == "run" for u in out.units):
        out.kind = "units apart, each repeating"
        out.strategy = "every unit by the calls observed"
        out.cost = {"calls": out.calls, "situations": 0}
    elif out.units and all(u.kind in ("run", "close") for u in out.units):
        closed = [u for u in out.units if u.kind == "close"]
        cost = sum(_least(u, out) for u in closed)
        whole = math.lcm(
            *(u.orbit[1] for u in out.units if u.kind == "run"),
            *(u.lam for u in closed),
            *(p for u in closed for p in u.periods),
        )
        if whole - out.calls < cost // len(out.need):
            out.why = f"a whole repeat may show by call {whole}, sooner than closing"
            return out
        out.kind = "units linked"
        out.strategy = f"close {len(closed)} of {len(out.units)} units by congruence"
        out.cost = {"calls": out.calls, "situations": cost, "whole": whole}
    return out


def table(out):
    """Lines saying what ``out`` holds: its kind, its units and the proof chosen."""
    cut = "none" if out.cut is None else f"${out.cut:04X}"
    lines = [
        f"calls {out.calls}  cut {cut}  feed {len(out.feed)}  last new edge/access/written "
        f"{out.last.get('edge')}/{out.last.get('access')}/{out.last.get('written')}",
        f"kind: {out.kind}; strategy: {out.strategy}; predicted {out.cost}"
        + (f"; whole state {out.repeat}" if out.repeat else "")
        + (f"; {out.why}" if out.why else ""),
    ]
    for k, u in enumerate(out.units):
        cells = " ".join(f"${c:04X}" for c in sorted(u.state))
        links = " ".join(f"${c:04X}@{s}/{p}" for (s, c, _), p in zip(u.links, u.periods or [None] * len(u.links)))
        how = f"orbit {u.orbit}" if u.kind == "run" else f"core {len(u.core)} lam {u.lam} rest {len(u.rest)}"
        lines.append(f"  unit {k} segs {list(u.segs)} {u.kind}: {how}; cells [{cells}]; links [{links}]")
    return lines


def _plan(seen, out, unit):  # pylint: disable=too-many-locals
    """The native plan of ``unit`` of model ``out``: its segments held to what the calls
    showed, its core's rows from the next call on and its links' values."""
    segs = seen.obs.segments()
    k = len(segs)
    cols = _columns(seen.obs.at_call(), seen.calls)
    post = [[] for _ in range(k)]
    for b in range(k):
        for c, v in out.inv[b].items():
            for back in range(1, k + 1):
                j = (b - back) % k
                if c == _SP and back > b:
                    break
                if c in segs[j]["wrote"]:
                    post[j].append((c, v))
                if c in segs[j]["must"]:
                    break
    plans = []
    for s in unit.segs:
        end = segs[s]["ends"]
        if len(segs[s]["starts"]) != 1 or len(end) != 1:
            raise Unproven(f"segment {s} starts or ends at more than one place")
        keyed = set(unit.state) | {c for j, c, _ in unit.links if j == s}
        pre = sorted((c, v) for c, v in out.inv[s].items() if c not in keyed)
        reads = sorted(c for c in out.columns[s] if c not in out.inv[s] and c not in keyed)
        plans.append(
            (s, segs[s]["starts"][0], None if end[0] < 0 else end[0], pre, sorted(set(post[s])),
             segs[s]["must"], reads, segs[s]["wrote"])
        )
    core = [(c, unit.state[c]) for c in unit.core]
    rows = np.stack([cols[c][1][-unit.lam :] for c in unit.core], axis=1) if core else np.zeros((0, 0), np.uint8)
    links = [
        (unit.segs.index(s), c, mask, out.columns[s][c][-p:].tobytes())
        for (s, c, mask), p in zip(unit.links, unit.periods)
    ]
    w = seen.obs.firsts()["written"][0]
    variable = np.frombuffer(w, np.uint32).tolist()
    limit = SITUATIONS
    rest = [(c, unit.state[c]) for c in unit.rest]
    return (plans, core, unit.lam, rows.tobytes(), rest, links, variable, limit, WITNESSES)


def prove(seen, out):
    """Close each unit of ``out`` to close, once: per unit its counts, with ``refined`` the
    cells a refused core lost. :class:`Unproven` where a run meets what the model lacks."""
    got = []
    for k, unit in enumerate(out.units):
        if unit.kind != "close":
            got.append(None)
            continue
        refined = []
        while True:
            c = seen.obs.close(*_plan(seen, out, unit))
            if "failed" not in c:
                break
            if c["failed"] != "core" or c["at"] not in unit.core:
                raise Unproven(f"entry ${seen.pc:04X}: unit {k}: {c['failed']}: {c['detail']}")
            refined.append(c["at"])
            unit.core = tuple(x for x in unit.core if x != c["at"])
        got.append({**c, "refined": refined})
    return got


def _exact(out, closed, added):
    """A record's ``exact`` for model ``out``: the argument that makes the facts exact, or
    the bound they are with the elements only the closure claims (``added``)."""
    base = {"claim": "exact", "checked": {"prefix_calls": out.calls}}
    none = dict.fromkeys(("accesses", "edges", "cells", "fetches"), 0)
    if out.kind == "whole state repeats":
        return {**base, "by": out.repeat[2], "only_claimed": none}
    if out.kind == "units apart, each repeating":
        return {**base, "by": "taint", "only_claimed": none}
    shut = [c for c in closed if c is not None]
    if not any(added.values()):
        return {**base, "by": "sandwich", "only_claimed": none}
    lone = {
        "classes": sum(c["only_classes"] for c in shut),
        "fetches": sum(len(c["only_fetched"]) for c in shut),
        "unfollowed": sum(not c["witnesses"] or not c["start_reached"] for c in shut),
    }
    if not any(lone.values()):
        return {**base, "by": "congruence", "only_claimed": none}
    return {**base, "claim": "bound", "by": "closure", "only_claimed": {**added, **lone}}


def _noted(seen):
    """The observation's noted facts, with the keys of its accesses and edges."""
    firsts, noted = seen.obs.firsts(), seen.obs.noted()
    noted["accesses"] = np.frombuffer(firsts["accesses"][0], np.uint64).astype(np.int64)
    noted["edges"] = np.frombuffer(firsts["edges"][0], np.uint64).astype(np.int64)
    return noted


def _sizes(noted):
    """The count of each kind of element ``noted`` holds."""
    stored = np.frombuffer(noted["stored"][1], np.uint8)
    return {
        "accesses": len(noted["accesses"]),
        "edges": len(noted["edges"]),
        "slots": len(noted["slots"]) // 8,
        "pairs": len(noted["pairs"]) // 8,
        "cells": int(np.unpackbits(stored).sum()),
        "fetches": int(np.unpackbits(np.frombuffer(noted["fetched"][1], np.uint8)).sum()),
        "early": len(noted["early"]),
    }


def _unstored(closed):
    """``{address: values}`` only situations no call reaches store, of units whose calls
    were followed through their closure."""
    shut = [c for c in closed if c is not None]
    if any(not c["witnesses"] or not c["start_reached"] for c in shut):
        return {}
    real = {tuple(x) for c in shut for x in c["real_stored"]}
    out = {}
    for a, v in {tuple(x) for c in shut for x in c["only_stored"]} - real:
        out.setdefault(a, set()).add(v)
    return out


def _valued(seen, out, noted, early, lone):
    """``(accesses, edges, Valued)`` of the facts ``noted`` holds, as
    :func:`~awhbitahl.runfacts.composed_valued` builds them from a composition's runs;
    ``early`` the bytes loaded before stored, ``lone`` the values no call stores."""
    state, pc = seen.state, seen.pc
    keys = noted["accesses"]
    acc = {}
    for q, store, a in zip((keys >> 17).tolist(), (keys >> 16 & 1).tolist(), (keys & 0xFFFF).tolist()):
        acc.setdefault((q, bool(store)), set()).add(a)
    acc = {k: frozenset(v) for k, v in acc.items()}
    vol = M.mask(seen.volatile)
    for (q, store), at in acc.items():
        if not store and vol[list(at)].any():
            raise Unproven(f"entry ${pc:04X} loads a volatile address at ${q:04X}")
    e = noted["edges"]
    edges = set(zip((e >> 16).tolist(), (e & 0xFFFF).tolist()))
    mine = F.Facts(acc, frozenset({pc} | {q for x in edges for q in x}))
    data, cand, stores, code = R._masks(state, mine, seen.volatile)  # pylint: disable=protected-access
    slots = np.frombuffer(noted["slots"], np.uint64).astype(np.int64)
    twos = np.frombuffer(noted["pairs"], np.uint64).astype(np.int64)
    bad = set(noted["open"]) | {int(q) for q in np.unique(slots >> 36) if stores[q]}
    at = F._decoded([slots], bad, F._address)  # pylint: disable=protected-access
    pairs = F._decoded([twos], bad, F._pair)  # pylint: disable=protected-access
    shut = F.differ(at, acc, bad) | bad
    at = {q: v for q, v in at.items() if q[0] not in shut}
    pairs = {q: v for q, v in pairs.items() if q[0] not in shut}
    image, feed = np.frombuffer(state, np.uint8), set(out.feed)
    seen_at, kind = R._seen(noted)  # pylint: disable=protected-access
    cells = np.flatnonzero(code & stores).tolist()
    left = {a for a in cells if a not in feed and kind.get(a, 0) != 1}
    if out.repeat is not None and out.repeat[2] == "determinism":
        left = set()
    wide = tuple(sorted(out.masks.items()))
    fetched = {a: sorted({int(image[a])} | seen_at.get(a, set())) for a in cells}
    fetched = {a: tuple(v) for a, v in F.widened(fetched, wide).items() if a not in left}
    held = dict(zip(noted["stored"][0], R._bits(noted["stored"][1], len(noted["stored"][0]))))  # pylint: disable=protected-access
    values = {
        a: tuple(sorted({int(image[a])} | held.get(a, set()) - lone.get(a, set())))
        for a in np.flatnonzero(data).tolist()
        if a in feed or a not in held
    }
    values = F.widened(values, wide)
    spots = np.flatnonzero(cand).tolist()
    dead, live = [a for a in spots if a not in early], [a for a in spots if a in early]
    open_ = set(np.flatnonzero(data).tolist()) - set(values)
    return acc, edges, R.Valued((at, pairs, shut), (values, open_), (fetched, left), dead, live)


def _one(state, pc, volatile, limit):
    """``(model, seen, closed, noted, early, seconds)`` of one start state: observed until
    its model chooses a proof, and proven by it."""
    seen = Watched(state, pc, volatile)
    calls, spent = FIRST, {}
    while True:
        seen.run(calls)
        t = time.perf_counter()
        out = model(seen)
        spent["model"] = spent.get("model", 0) + time.perf_counter() - t
        if out.kind != "undecided":
            break
        if calls >= limit:
            raise Unproven(f"entry ${pc:04X}: no proof chosen within {limit} calls: {out.why}")
        calls = min((GROW if calls < SECOND else 2) * calls, limit)
    spent["observe"] = seen.seconds
    before = _noted(seen)
    early = set(before["loaded"])
    t = time.perf_counter()
    closed = prove(seen, out) if out.kind == "units linked" else []
    spent["close"] = time.perf_counter() - t
    noted = _noted(seen) if closed else before
    early |= set(noted["early"]) - set(before["early"])
    a, b = _sizes(before), _sizes(noted)
    added = {k: b[k] - a[k] for k in a}
    return out, seen, closed, noted, early, spent, added


def certify(states, pc, volatile, limit=LIMIT):
    """The :class:`~awhbitahl.facts.Facts` of entry ``pc`` called with ``A = 0`` from each of
    ``states``, as :func:`~awhbitahl.runfacts.certify` gives them: each state observed once
    and proven by the one proof its model chooses."""
    # pylint: disable=too-many-locals,protected-access
    states = [bytes(s) for s in states]
    edges, certs, own, got = set(), {}, {}, {}
    for state in _Bar(sorted(set(states)), desc="certify", unit="state", disable=len(states) < 2):
        t = time.perf_counter()
        out, seen, closed, noted, early, spent, added = _one(state, pc, volatile, limit)
        t1 = time.perf_counter()
        mine, mine_edges, got[state] = _valued(seen, out, noted, early, _unstored(closed))
        spent["facts"] = time.perf_counter() - t1
        edges.update(mine_edges)
        shut = [c for c in closed if c is not None]
        record = {
            "entry": pc,
            "calls": out.cost["calls"],
            "feed": len(out.feed),
            "ok": True,
            "form": "planned",
            "kind": out.kind,
            "strategy": out.strategy,
            "units": [[list(u.segs), u.kind, u.orbit or u.lam] for u in out.units],
            "closed": [{k: len(v) if isinstance(v, list) else v for k, v in c.items()} for c in shut],
            **got[state].record(),
            "assumed": [],
            "cost": {
                "calls": seen.calls,
                "situations": sum(c["situations"] for c in shut),
                "predicted": out.cost,
                "repeated": {"calls": 0, "situations": 0},
                "refined": sum(len(c["refined"]) for c in shut),
                "seconds": {k: round(v, 3) for k, v in spent.items()},
                "total": round(time.perf_counter() - t, 3),
            },
            "exact": _exact(out, closed, added),
        }
        certs[state] = record
        own[state] = (mine, mine_edges)
    executed = {pc} | {a for a, _ in edges} | {b for _, b in edges}
    each = [got[s] for s in states]
    cells, fetches = (R._joined_values(each, states, k) for k in ("cells", "fetches"))
    for s in set(states):
        v, joined = got[s], {"cells": cells, "fetches": fetches}
        given = {k: R._given(getattr(v, k), s, j) for k, j in joined.items()}
        certs[s] = {**certs[s], "own": R._own(own[s][1], v, given)}
        own[s] = own[s][0]
    per = tuple(own[s] for s in states)
    acc = {}
    for mine in per:
        acc = F.merge(acc, mine)
    shut = set().union(*(v.open for v in each))
    at = tuple(R._kept(v.slots, shut) for v in each)
    pairs = tuple(R._kept(v.pairs, shut) for v in each)
    joined = [{}, {}]
    for a, b in zip(at, pairs):
        joined = [F.merge(joined[0], a), F.merge(joined[1], b)]
    return F.Facts(
        accesses=acc,
        executed=frozenset(executed),
        edges=frozenset(edges),
        proven={pc: "certificate"},
        certificates=tuple(certs[s] for s in states),
        states=per,
        assumed=R.ASSUMED,
        slots=joined[0],
        bases=joined[1],
        state_slots=at,
        state_bases=pairs,
        cells=cells,
        scratch=R._scratch(each, per),
        fetches=fetches,
    )
