"""Run facts from one observed run, a model of what it showed, and the one proof the model
chooses (docs/planned.md)."""

import dataclasses
import functools
import math
import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from cloudchaymber.flow.graph import control_dependence

from awhbitahl import components as C
from awhbitahl import compose as K
from awhbitahl import facts as F
from awhbitahl import runfacts as R
from awhbitahl.layout import byte_sets, edges_of
from awhbitahl.native import REG, least_period, repeat_of
from awhbitahl.observe import FIRST, Watched, _Bar, _frame, _noted, observe

__all__ = ["Model", "Unit", "Unproven", "Watched", "certify", "model", "observe", "prove", "table"]

#: How many times the taint of each class of run is learned.
ROUNDS = 1
#: The most situations one unit's closure runs before it is refused.
SITUATIONS = 1 << 24
#: The most calls an observation runs.
LIMIT = F.LIMIT
#: The witness phases the reach of a closed unit is computed over at most.
WITNESSES = 1 << 16
_SP = REG + 3
#: The period of a link whose values are held in no order.
FREE = "free"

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
    loose: dict = field(default_factory=dict, repr=False)
    moving: int = 0
    final: bool = False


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


def _column(cols, cell, start, masks):
    """The column of ``cell`` in ``cols`` from call ``start``, masked."""
    first, col = cols[cell]
    return col[start - first :] & masks.get(cell, 0xFF)


def _repeat_of(cols, cells, start, masks):
    """``(mu, lam)`` of the first row of ``cells``' columns in ``cols`` from call ``start``,
    masked, equal to an earlier one, where every later row repeats ``lam`` on; else None."""
    return repeat_of(
        [np.ascontiguousarray(cols[c][1][start - cols[c][0] :]) for c in cells],
        [masks.get(c, 0xFF) for c in cells],
    )


def _learned(seen):
    """Per segment, the taint of one run of each class the observation saw."""
    firsts = seen.obs.firsts()
    e = np.frombuffer(firsts["edges"][0], np.uint64)
    edges = edges_of(e)
    cd = control_dependence(edges + [(x, -1) for x in firsts["exits"]])
    hold = seen.obs.cut is not None
    return seen.obs.learn({p: sorted(b) for p, b in cd.items()}, hold, ROUNDS)


def _last(firsts):
    """The call that showed the last new edge, access and written location."""
    names = {"edge": "edges", "access": "accesses", "written": "written"}
    at = {k: np.frombuffer(firsts[v][1], np.uint32) for k, v in names.items()}
    return {k: int(v[-1]) if len(v) else 0 for k, v in at.items()}


def _same(seen, cols, hint):
    """``(mu, lam, "determinism")`` where every location tracked holds at the entry of call
    ``hint[1]`` what it held at call ``hint[0]``'s, as their states' hashes say; else None."""
    if hint is None:
        return None
    m, t = hint
    for c, (start, col) in cols.items():
        if seen.excluded(c) or c == _SP:
            continue
        if start > m or col[m - start] != col[t - start]:
            return None
    return (m, t - m, "determinism")


def _whole(seen, cols, cells, masks):
    """``(mu, lam, by)`` of the first repeat of the whole state at the calls' entries: every
    byte of every location tracked where the states' hashes met, else the bits ``masks`` of
    ``cells``."""
    got = _same(seen, cols, seen.obs.repeat)
    if got is not None:
        return got
    cells = [c for c in cells if c in cols]
    start = max((cols[c][0] for c in cells), default=0)
    got = _repeat_of(cols, cells, start, masks) if start < seen.calls else None
    return None if got is None else (start + got[0], got[1], "taint")


def model(seen, last=False):
    """The :class:`Model` of what ``seen`` (a :class:`Watched`) has shown so far; ``last``
    where it is not to be run further."""
    obs, calls = seen.obs, seen.calls
    firsts, learned = obs.firsts(), _learned(seen)
    w = firsts["written"]
    written = dict(
        zip(np.frombuffer(w[0], np.uint32).tolist(), np.frombuffer(w[1], np.uint32).tolist())
    )
    image = np.frombuffer(seen.state, np.uint8)
    cols = _columns(obs.at_call(), calls, image, written)
    out = Model(calls, obs.cut, last=_last(firsts), final=last)
    if obs.cut is None:
        comps = C._components(
            learned[0], calls, R._exclude(seen.volatile)
        )  # pylint: disable=protected-access
        out.masks = {c: comps.masks.get(c, 0xFF) for c in comps.feed}
        out.feed = tuple(sorted(comps.feed))
        out.need = (dict(out.masks),)
    else:
        needs, entry = K.needs([[r] for r in learned], _opcodes(seen))
        out.masks = {c: b for c, b in needs.items() if c in written and not seen.excluded(c)}
        out.feed, out.need = tuple(sorted(out.masks)), tuple(entry)
    regs = {c: b for c, b in out.need[0].items() if c >= REG and c != _SP}
    out.repeat = _whole(seen, cols, [*out.feed, *regs], {**regs, **out.masks})
    if out.repeat is not None and out.repeat[2] == "determinism":
        return decide(out)
    if obs.cut is not None:
        _units(seen, out, cols)
    if out.repeat is None or out.repeat[2] != "determinism":
        noted = _noted(seen)
        out.moving = len(_moving(out, noted, _frame(seen, noted)[3]))
    return decide(out)


def _window(seen, segs):
    """The first call from which every call is cut as the last and every segment's columns
    are recorded, None where the last call's cut is its own."""
    shapes = np.frombuffer(seen.obs.shapes()[1], np.uint16)
    odd = np.flatnonzero(shapes != shapes[-1])
    start = int(odd[-1]) + 1 if len(odd) else 0
    start = max([start, *(max(s["at_start"][1], default=0) for s in segs)])
    return start if start < seen.calls else None


def _units(
    seen, out, cols
):  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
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
    dag = nx.condensation(g)
    order = nx.lexicographical_topological_sort(dag, key=lambda u: min(dag.nodes[u]["members"]))
    given = (keys, wrote, cols, at, start)
    units, unit_of = [], {}
    for u in order:
        mine = tuple(sorted(dag.nodes[u]["members"]))
        above = frozenset(unit_of[s] for a in nx.ancestors(dag, u) for s in dag.nodes[a]["members"])
        whole = _unit(seen, out, given, units, unit_of, mine, above)
        parts = [whole] if whole.kind == "run" or len(mine) == 1 else []
        for s in mine if not parts else ():
            parts.append(_unit(seen, out, given, units, unit_of, (s,), above))
        for part in parts:
            for s in part.segs:
                unit_of[s] = len(units)
            units.append(part)
    out.units = tuple(units)
    loose = {c for u in units for (_, c, _), p in zip(u.links, u.periods) if p == FREE}
    out.loose = {
        c: sorted({int(v) for a in at if c in a for v in np.unique(a[c])}) for c in sorted(loose)
    }


def _unit(
    seen, out, given, units, unit_of, mine, above
):  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    """The :class:`Unit` of segments ``mine`` below the units ``above``, with what its
    columns show: its state the cells only it writes, every other cell it reads a link, free
    where a writer's values show no period."""
    keys, wrote, cols, at, start = given
    others = set().union(*(w for j, w in enumerate(wrote) if j not in mine))
    state = {c: out.masks.get(c, 0) | keys[s][c] for s in mine for c in keys[s] if c not in others}
    links = tuple((s, c, keys[s][c]) for s in mine for c in sorted(keys[s]) if c in others)
    unit = Unit(mine, state, links, above)
    cells = sorted(set(state).union(*(units[a].state for a in above)))
    shut = all(units[a].kind == "run" for a in above)
    shut = shut and all(unit_of.get(j) in above for _, c, _ in links for j in _writers(wrote, c))
    if shut:
        unit.orbit = _repeat_of(cols, cells, start, out.masks)
    if unit.orbit is not None:
        unit.kind = "run"
        return unit
    each = {c: _period(_column(cols, c, start, out.masks)) for c in state}
    unit.core = tuple(sorted(c for c, p in each.items() if p is not None))
    unit.lam = math.lcm(*(each[c] for c in unit.core))
    if 2 * unit.lam > seen.calls - start:
        unit.lam = None
    periods = []
    for s, c, mask in links:
        known = [_known(units[unit_of[j]], c) if j in unit_of else None for j in _writers(wrote, c)]
        period = None if None in known else _divisor(at[s][c] & mask, math.lcm(*known))
        periods.append(FREE if period is None else period)
    unit.periods = tuple(periods)
    if unit.lam is not None:
        unit.kind = "close"
    return unit


def _writers(wrote, cell):
    """The segments that write ``cell``."""
    return [j for j, w in enumerate(wrote) if cell in w]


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
    None where it shows none or holds fewer than ``2 * width`` values."""
    col = np.ascontiguousarray(col[len(col) // 2 :])
    return None if len(col) < 2 * width else least_period(col)


def _divisor(col, period):
    """The least divisor of ``period`` the last values of ``col`` repeat with over two
    periods; ``period`` itself where fewer are held, None where not one is."""
    if period > len(col):
        return None
    if 2 * period > len(col):
        return period
    tail = col[-2 * period :]
    for p in range(1, period + 1):
        if period % p == 0 and np.array_equal(tail[:-p], tail[p:]):
            return p
    return None


def _fan(unit, out, k):
    """The most values link ``k`` of ``unit`` holds over the calls of one phase class."""
    s, c, mask = unit.links[k]
    lam = unit.periods[k]
    if lam == FREE:
        return len({v & mask for v in out.loose[c]})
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
    kind, whole = "undecided", None
    if out.repeat is not None:
        mu, lam, by = out.repeat
        kind = "whole state repeats" if by == "determinism" else "needed state repeats"
        strategy = f"follow to the repeat, by {by}"
        cost = {"calls": mu + lam, "situations": 0}
        if by == "determinism":
            out.kind, out.strategy, out.cost = kind, strategy, cost
            return out
    elif out.units and all(u.kind == "run" for u in out.units):
        kind, strategy = "units apart, each repeating", "every unit by the calls observed"
        cost = {"calls": out.calls, "situations": 0}
    elif out.units and all(u.kind in ("run", "close") for u in out.units):
        closed = [u for u in out.units if u.kind == "close"]
        runs = sum(_least(u, out) for u in closed)
        whole = math.lcm(
            *(u.orbit[1] for u in out.units if u.kind == "run"),
            *(u.lam for u in closed),
            *(p for u in closed for p in u.periods if p != FREE),
        )
        if whole - out.calls < runs // len(out.need):
            out.why = f"a whole repeat may show by call {whole}, sooner than closing"
            return out
        kind = "units linked"
        strategy = f"close {len(closed)} of {len(out.units)} units by congruence"
        cost = {"calls": out.calls, "situations": runs, "whole": whole}
    if kind == "undecided":
        return out
    if out.moving and not out.final and (whole is None or whole <= LIMIT):
        out.why = f"{out.moving} code bytes fetched as data: only every byte repeating bounds them"
        return out
    out.kind, out.strategy, out.cost = kind, strategy, cost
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
        links = " ".join(
            f"${c:04X}@{s}/{p}" for (s, c, _), p in zip(u.links, u.periods or [None] * len(u.links))
        )
        how = (
            f"orbit {u.orbit}"
            if u.kind == "run"
            else f"core {len(u.core)} lam {u.lam} rest {len(u.rest)}"
        )
        lines.append(
            f"  unit {k} segs {list(u.segs)} {u.kind}: {how}; cells [{cells}]; links [{links}]"
        )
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
        loose = [(c, _loose_mask(out, c), v) for c, v in out.loose.items() if c in segs[s]["wrote"]]
        end = None if end[0] < 0 else end[0]
        held = (pre, sorted(set(post[s])), loose)
        plans.append(
            (s, segs[s]["starts"][0], end, *held, segs[s]["must"], reads, segs[s]["wrote"])
        )
    core = [(c, unit.state[c]) for c in unit.core]
    rows = (
        np.stack([cols[c][1][-unit.lam :] for c in unit.core], axis=1)
        if core
        else np.zeros((0, 0), np.uint8)
    )
    links = [
        (
            unit.segs.index(s),
            c,
            mask,
            bytes(out.loose[c]) if p == FREE else out.columns[s][c][-p:].tobytes(),
            p == FREE,
        )
        for (s, c, mask), p in zip(unit.links, unit.periods)
    ]
    w = seen.obs.firsts()["written"][0]
    variable = np.frombuffer(w, np.uint32).tolist()
    limit = SITUATIONS
    rest = [(c, unit.state[c]) for c in unit.rest]
    return (plans, core, unit.lam, rows.tobytes(), rest, links, variable, limit, WITNESSES)


def _loose_mask(out, cell):
    """The bits of free link ``cell`` some unit reading it needs."""
    return functools.reduce(
        lambda a, b: a | b, (m for u in out.units for _, c, m in u.links if c == cell), 0
    )


def prove(seen, out):
    """Close each unit of ``out`` to close, once: per unit its counts, with ``refined`` the
    refinements it was closed again by and ``superseded`` the situations those discarded. A
    free link a run leaves another value at is closed over every value of its needed bits.
    :class:`Unproven` where a run meets what the model lacks."""
    got, over = [None] * len(out.units), {}
    todo = [k for k, u in enumerate(out.units) if u.kind == "close"]
    while todo:
        for k in todo:
            again = got[k]
            over[k] = _over(out, k)
            got[k] = _closed(seen, out, k)
            if again is not None:
                got[k]["refined"] = again["refined"] + ["link values"] + got[k]["refined"]
                got[k]["superseded"] += again["superseded"] + again["situations"]
            for c in {c for c, _ in got[k]["strays"]}:
                out.loose[c] = _every(out.loose[c], _loose_mask(out, c))
        todo = [k for k, c in enumerate(got) if c is not None and over[k] != _over(out, k)]
    return got


def _every(values, mask):
    """``values`` with a value of each pattern of the bits ``mask`` none of them holds."""
    held = {v & mask for v in values}
    return sorted({*values, *(v for v in range(256) if v & ~mask == 0 and v not in held)})


def _over(out, k):
    """The values unit ``k`` of ``out`` is closed over at each free link it reads."""
    return tuple(tuple(out.loose[c]) for _, c, _ in out.units[k].links if c in out.loose)


def _closed(seen, out, k):
    """The counts of unit ``k`` of ``out`` closed, a cell its core is refused for moved to
    the rest of its state, each such ``"core"`` in ``refined``."""
    unit, refined, before = out.units[k], [], seen.obs.situations
    while True:
        c = seen.obs.close(*_plan(seen, out, unit))
        if "failed" not in c:
            done = seen.obs.situations - before - c["situations"]
            return {**c, "refined": refined, "superseded": done}
        if c["failed"] != "core" or c["at"] not in unit.core:
            raise Unproven(f"entry ${seen.pc:04X}: unit {k}: {c['failed']}: {c['detail']}")
        refined.append("core")
        unit.core = tuple(x for x in unit.core if x != c["at"])


def _walked(c):
    """Whether the calls were followed through closure ``c``: walked from the state they
    reached, it closed once."""
    return bool(c["witnesses"] and c["start_reached"] and not c["refined"])


def _followed(closed):
    """Whether the calls were followed through every closure, its facts those of the calls
    and the situations they reach alone."""
    return all(_walked(c) and c["pruned"] for c in closed)


def _exact(seen, out, closed, limit, base):
    """A record's ``exact`` for model ``out``: the check that makes the facts exact. Where
    the calls cannot be followed through a closure they are run on until they have made
    everything its situations hold; a bound, with what no call made, where they do not."""
    if out.kind in REPEATS:
        return F.exactness(out.repeat[2], out.calls)
    if out.kind == "units apart, each repeating":
        return F.exactness("taint", out.calls)
    if _followed(closed):
        laps = [c["laps"] for c in closed]
        return F.exactness("congruence", out.calls, closure_laps=laps)
    held = _claimed(seen, out, None)
    while _claimed(seen, out, base) != held and seen.calls < limit:
        seen.run(min(2 * seen.calls, limit))
        now = _claimed(seen, out, None)
        if now != held:
            lack = [
                f"${a:04X}"
                for was, new in zip(held[:2], now[:2])
                for a in new
                if new[a] != was.get(a)
            ]
            raise Unproven(
                f"entry ${seen.pc:04X}: by call {seen.calls} a call makes what its closed units "
                f"lack: {held[2]} placed accesses and edges now {now[2]}, values of {lack[:8]}"
            )
    real = _claimed(seen, out, base)
    if real != held:
        only = [
            f"${a:04X}" for was, new in zip(real[:2], held[:2]) for a in new if new[a] != was.get(a)
        ]
        raise Unproven(
            f"entry ${seen.pc:04X}: by call {seen.calls} the calls still lack what its closed "
            f"units hold: {held[2]} placed accesses and edges against {real[2]}, values of "
            f"{only[:8]}"
        )
    return F.exactness("sandwich", seen.calls)


def _claimed(seen, out, base):
    """``(cells, fetches, sizes)`` the facts hold of every run made, or with ``base`` of the
    calls alone: the values of each cell and fetch, and how many accesses, edges, slots and
    pairs; ``base`` those the calls had made before a unit was closed, which stand for the
    calls' where some class of run is still a situation's alone."""
    noted = _noted(seen)
    sizes = tuple(_sizes(noted)[k] for k in ("accesses", "edges", "slots", "pairs"))
    if base is not None:
        stored, fetched = seen.obs.real()
        noted["stored"] = (noted["stored"][0], stored)
        noted["fetched"] = (noted["fetched"][0], fetched)
        sizes = base if seen.obs.claimed()[2] else sizes
    got = _valued(seen, out, noted, set(), {})[2]
    return got.cells, got.fetches, sizes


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


def _opcodes(seen):
    """``{addr: 0xFF}`` of the stored code bytes fetched as an opcode: each decides which
    instruction runs, so it is needed in every bit."""
    noted = _noted(seen)
    _, kind = R._seen(noted)  # pylint: disable=protected-access
    masks = _frame(seen, noted)[3]
    cells = np.flatnonzero(masks[3] & masks[2]).tolist()
    return {a: 0xFF for a in cells if kind.get(a, 0) & 4}


def _moving(out, noted, masks):
    """The stored code bytes no proof by needed bits bounds: those outside the feed that
    are not fetched only as an address."""
    _, kind = R._seen(noted)  # pylint: disable=protected-access
    feed = set(out.feed)
    cells = np.flatnonzero(masks[3] & masks[2]).tolist()
    return {a for a in cells if a not in feed and kind.get(a, 0) != 1}


def _unstored(closed):
    """``{address: values}`` only situations no call reaches store, of units whose calls
    were followed through their closure."""
    shut = closed
    if not _followed(closed):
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
    acc, edges, _, masks = _frame(seen, noted)
    state = seen.state
    data, cand, stores, code = masks
    slots = np.frombuffer(noted["slots"], np.uint64).astype(np.int64)
    twos = np.frombuffer(noted["pairs"], np.uint64).astype(np.int64)
    bad = set(noted["open"]) | {int(q) for q in np.unique(slots >> 36) if stores[q]}
    at = F._decoded([slots], bad, F._address)  # pylint: disable=protected-access
    pairs = F._decoded([twos], bad, F._pair)  # pylint: disable=protected-access
    shut = F.differ(at, acc, bad) | bad
    at = {q: v for q, v in at.items() if q[0] not in shut}
    pairs = {q: v for q, v in pairs.items() if q[0] not in shut}
    image, feed = np.frombuffer(state, np.uint8), set(out.feed)
    seen_at, _ = R._seen(noted)  # pylint: disable=protected-access
    cells = np.flatnonzero(code & stores).tolist()
    every = out.repeat is not None and out.repeat[2] == "determinism"
    part = set() if every else {a for a, m in out.masks.items() if m != 0xFF}
    left = set() if every else _moving(out, noted, masks) | (part & set(cells))
    fetched = {a: tuple(sorted({int(image[a])} | seen_at.get(a, set()))) for a in cells}
    fetched = {a: v for a, v in fetched.items() if a not in left}
    held = dict(zip(noted["stored"][0], byte_sets(noted["stored"][1])))
    values = {
        a: tuple(sorted({int(image[a])} | held.get(a, set()) - lone.get(a, set())))
        for a in np.flatnonzero(data).tolist()
        if (every or a in feed or a not in held) and a not in part
    }
    spots = np.flatnonzero(cand).tolist()
    dead, live = [a for a in spots if a not in early], [a for a in spots if a in early]
    open_ = set(np.flatnonzero(data).tolist()) - set(values)
    got = (values, open_), (fetched, left)
    valued = R.Valued((at, pairs, shut), *got, dead, live, every=not every)
    shut = valued.cells_open | valued.fetches_open
    why = {
        "unneeded bits": part & shut,
        "no bit needed": {a for a in open_ if a not in feed} - part - set(left),
        "fetched as data": set(left) - part,
        "every value": valued.cells_open - open_ - part,
    }
    valued.why = {k: sorted(v) for k, v in why.items() if v}
    return acc, edges, valued


def _one(state, pc, volatile, limit):
    """``(model, seen, closed, noted, early, exact, seconds)`` of one start state: observed
    until its model chooses a proof, and proven by it."""
    seen = Watched(state, pc, volatile)
    calls, spent = min(FIRST, limit), {}
    while True:
        seen.run(calls, hint=True)
        t = time.perf_counter()
        out = model(seen, calls >= limit)
        spent["model"] = spent.get("model", 0) + time.perf_counter() - t
        if out.kind != "undecided":
            break
        if seen.calls < calls:
            seen.hints += 1
            seen.obs.hint_from(2 * seen.calls)
            continue
        if calls >= limit:
            why = out.why or "no repeat among them"
            raise Unproven(f"entry ${pc:04X}: no proof chosen within {limit} calls: {why}")
        calls = min(2 * calls, limit)
    before = _noted(seen)
    early = set(before["loaded"])
    t = time.perf_counter()
    closed = prove(seen, out) if out.kind == "units linked" else []
    closed = [c for c in closed if c is not None]
    spent["close"] = time.perf_counter() - t
    noted = _noted(seen) if closed else before
    early |= set(noted["early"]) - set(before["early"])
    t = time.perf_counter()
    base = tuple(_sizes(before)[k] for k in ("accesses", "edges", "slots", "pairs"))
    exact = _exact(seen, out, closed, limit, base)
    spent["exact"] = time.perf_counter() - t
    if closed:
        noted = _noted(seen)
        early |= set(noted["loaded"])
    spent["observe"] = seen.seconds
    return out, seen, closed, noted, early, exact, spent


#: The kinds of a state whose calls repeat: every tracked byte, or the bits the calls need.
REPEATS = ("whole state repeats", "needed state repeats")

#: The forms of certificate a record names, by the kind of its model.
FORMS = {
    "whole state repeats": "certificate",
    "needed state repeats": "certificate",
    "units apart, each repeating": "segmented",
    "units linked": "composed",
}
#: Per start state certified last, the seconds each stage took.
TIMINGS = []


def _record(pc, out, seen, closed, exact):
    """The record of one start state: the keys :func:`~awhbitahl.runfacts.certify` gives,
    with ``kind`` and ``model`` what the model decided, and ``cost`` in counts."""
    situations = sum(c["situations"] for c in closed)
    refined = {}
    for c in closed:
        for name in c["refined"]:
            refined[name] = refined.get(name, 0) + 1
    return {
        "entry": pc,
        "calls": out.cost["calls"],
        "feed": len(out.feed),
        "ok": True,
        "form": FORMS[out.kind],
        "kind": out.kind,
        "closed": bool(closed),
        "scope": {"calls": None},
        "model": {
            "strategy": out.strategy,
            "cut": out.cut,
            "units": [[list(u.segs), u.kind, u.orbit or u.lam] for u in out.units],
            "closures": [
                {k: len(v) if isinstance(v, list) else v for k, v in c.items()} for c in closed
            ],
            "predicted": out.cost,
        },
        "assumed": [],
        "cost": {
            "calls": seen.calls,
            "situations": situations,
            "classes": len(seen.obs.classes()),
            "passes": [{"by": "observation", "calls": seen.calls}],
            "discarded": {"situations": seen.obs.situations - situations},
            "hints": {"rejected": seen.hints},
            "refined": refined,
        },
        "exact": exact,
    }


def _part(state, pc, volatile, limit):
    out, seen, closed, noted, early, exact, spent = _one(state, pc, volatile, limit)
    t = time.perf_counter()
    acc, edges, got = _valued(seen, out, noted, early, _unstored(closed))
    spent["facts"] = time.perf_counter() - t
    part = F.Facts(
        accesses=acc,
        executed=frozenset({pc} | {q for e in edges for q in e}),
        edges=frozenset(edges),
        proven={pc: "certificate"},
        certificates=({**_record(pc, out, seen, closed, exact), **got.record(), "open": got.why},),
        states=(acc,),
        assumed=R.ASSUMED,
        slots=got.slots,
        bases=got.pairs,
        state_slots=(got.slots,),
        state_bases=(got.pairs,),
        cells=got.cells,
        scratch=got.dead,
        fetches=got.fetches,
    )
    return part, got, {k: round(v, 3) for k, v in spent.items()}


def certify(states, pc, volatile, limit=LIMIT, *, workers=1):
    """The :class:`~awhbitahl.facts.Facts` of every call of entry ``pc`` with ``A = 0`` from
    each of ``states``: each state certified by the proof its model
    chooses; :class:`Unproven` where no proof makes them exact."""
    states = [bytes(s) for s in states]
    parts, held = {}, {}
    TIMINGS.clear()
    keys = sorted(set(states))
    task = functools.partial(_part, pc=pc, volatile=tuple(volatile), limit=limit)
    results = R._mapped(task, keys, workers)
    for state, (part, got, spent) in _Bar(
        zip(keys, results), total=len(keys), desc="certify", unit="state", disable=len(keys) < 2
    ):
        TIMINGS.append(spent)
        held[state] = got
        parts[state] = part
    return _join(states, pc, parts, held)


def _join(states, pc, parts, held):
    facts = F.joined([parts[s] for s in states], states)
    joined = {"cells": facts.cells, "fetches": facts.fetches}
    certs = []
    for s in states:
        given = {k: R._given(getattr(held[s], k), s, j) for k, j in joined.items()}
        own = R._own(parts[s].edges, held[s], given)
        certs.append({**parts[s].certificates[0], "own": own})
    return dataclasses.replace(
        facts, certificates=tuple(certs), proven={pc: "certificate"}, assumed=R.ASSUMED
    )
