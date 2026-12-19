"""Run facts of an entry called again and again, proven from each start state by a certificate
and its verification (docs/facts.md)."""

import dataclasses

import numpy as np
from cloudchaymber import masks
from jennings.memory import NativeMemory
from tqdm import tqdm

from awhbitahl import certificate as V
from awhbitahl import components as C
from awhbitahl import compose as K
from awhbitahl import cost
from awhbitahl import facts as F
from awhbitahl import observe
from awhbitahl.facts import LIMIT, MAX_CYCLES, TAINT, Facts
from awhbitahl.native import Stored
from awhbitahl.native import Valued as NativeValued
from awhbitahl.native import mpu_of

__all__ = [
    "ASSUMED",
    "Unproven",
    "certify",
    "certify_call",
    "composed",
]

#: What a certified fact rests on, beside the check itself.
ASSUMED = (
    "the native 6502 core is the machine and its flow tables name every input of each output",
    "an entry but init has no input: it loads no volatile address, and no excluded location "
    "carries state",
    "the host calls each entry but init with A = 0 only",
    "each start state is the one init leaves on the machine for its A",
)


#: A run fact asked for that no check proves: one class under both modules' names.
Unproven = F.Unproven


def _exclude(volatile):
    """The ranges a certificate takes to carry no state: the stack page and ``volatile``."""
    return (C.STACK, *(range(lo, min(hi, 0x10000)) for lo, hi in volatile))


def certify(states, pc, volatile, limit=LIMIT, *, calls=None):
    """The :class:`~awhbitahl.facts.Facts` of entry ``pc`` called with ``A = 0`` from each of
    ``states`` (images of the whole address space): of every call (docs/planned.md), or with
    ``calls``, one count or one per state (None: every call), of that many (:func:`played`)."""
    if calls is not None:
        return played(states, pc, volatile, calls, limit)
    # pylint: disable-next=import-outside-toplevel,cyclic-import
    from awhbitahl import planned

    return planned.certify(states, pc, volatile, limit)


def routed(states, pc, volatile, limit=LIMIT):
    """The facts of every call as the routes before :mod:`~awhbitahl.planned` certified them,
    each state verified with the values its certified calls give (:func:`valued`)."""
    vol, states = masks.mask(volatile), [bytes(s) for s in states]
    edges, certs, own, got = set(), {}, {}, {}
    for state in tqdm(sorted(set(states)), desc="certify", unit="state"):
        with cost.recording() as spent:
            cert, verdict, ran = _certified(state, pc, volatile, limit)
        mine = {}
        for (q, kind), at in cert.accesses.items():
            store = kind == C.STORE
            if not store and vol[list(at)].any():
                raise Unproven(f"entry ${pc:04X} loads a volatile address at ${q:04X}")
            mine[(q, store)] = mine.get((q, store), frozenset()) | frozenset(at)
        edges.update(cert.edges)
        with cost.recording(spent), cost.stage("values"):
            got[state] = valued(
                state,
                pc,
                cert,
                mine,
                volatile,
                limit,
                verdict.sandwich,
                verdict.noted or None,
                ran,
            )
        record = {"entry": pc, "calls": cert.calls, "feed": len(cert.feed), "ok": verdict.ok}
        record.update(_form(cert))
        record.update(got[state].record(), assumed=list(verdict.assumed))
        record["cost"] = spent.record()
        record["exact"] = _exact(cert, verdict, got[state])
        certs[state] = record
        own[state] = (mine, cert.edges)
    parts = []
    for s in states:
        v, (mine, edges) = got[s], own[s]
        parts.append(
            Facts(
                accesses=mine,
                executed=frozenset({pc} | {q for e in edges for q in e}),
                edges=frozenset(edges),
                proven={pc: "certificate"},
                certificates=(certs[s],),
                states=(mine,),
                assumed=ASSUMED,
                slots=v.slots,
                bases=v.pairs,
                state_slots=(v.slots,),
                state_bases=(v.pairs,),
                cells=v.cells,
                scratch=v.dead,
                fetches=v.fetches,
            )
        )
    facts = F.joined(parts, states)
    for s in set(states):
        v, joined = got[s], {"cells": facts.cells, "fetches": facts.fetches}
        given = {k: _given(getattr(v, k), s, j) for k, j in joined.items()}
        certs[s] = {**certs[s], "own": _own(own[s][1], v, given)}
    return dataclasses.replace(
        facts,
        certificates=tuple(certs[s] for s in states),
        proven={pc: "certificate"},
        assumed=ASSUMED,
    )


def composed(state, pc, volatile, folds=None):
    """The :class:`~awhbitahl.certificate.Composed` of entry ``pc`` from ``state`` as
    :func:`certify` takes the composed route, ``volatile`` as it takes them, the ``folds``
    of its record tried first."""
    return V.by_composition(
        state, pc, max_cycles=MAX_CYCLES, exclude=_exclude(volatile), folds=folds
    )


def _form(cert):
    """What a certificate record says of the form that certified it: ``form``, and for a
    composed one ``situations``, per unit ``(situations, nodes)``, ``closed``, whether
    some unit is closed over its links' values (synth then takes its situations from the
    units, ``docs/synth.md``), and ``folds``, per unit the units folded into its state."""
    form = type(cert).__name__.lower()
    if isinstance(cert, V.Composed):
        folds = [list(f) for f in cert.folds]
        got = {"situations": list(cert.situations), "closed": cert.closed, "folds": folds}
        return {"form": form, **got}
    return {"form": form}


def played(states, pc, volatile, calls, limit=LIMIT):
    """The :class:`~awhbitahl.facts.Facts` of ``calls`` calls of ``pc`` from each of
    ``states``, one count or one per state, what those calls do (docs/facts.md#length-mode);
    a state whose count is None certified for every call, and all of them joined."""
    states = [bytes(s) for s in states]
    counts = [calls] * len(states) if isinstance(calls, int) else list(calls)
    if len(counts) != len(states):
        raise ValueError(f"{len(counts)} call counts for {len(states)} states")
    got = {}
    keys = sorted(set(zip(states, counts)), key=lambda k: (k[0], -1 if k[1] is None else k[1]))
    for state, n in tqdm(keys, desc="play", unit="state"):
        if n is None:
            part = certify([state], pc, volatile, limit)
            got[(state, n)] = (part, part.certificates[0]["own"]["live"])
        else:
            got[(state, n)] = observe.played(state, pc, volatile, n)
    keys = list(zip(states, counts))
    facts = F.joined([got[k][0] for k in keys], states)
    joined = {"cells": facts.cells, "fetches": facts.fetches}
    certs = []
    for key in keys:
        part, live = got[key]
        given = {k: _given(getattr(part, k), key[0], j) for k, j in joined.items()}
        own = {
            "edges": sorted([int(a), int(b)] for a, b in part.edges),
            **{k: {int(a): sorted(map(int, v)) for a, v in g.items()} for k, g in given.items()},
            "dead": sorted(map(int, part.scratch)),
            "live": sorted(map(int, live)),
        }
        rec = part.certificates[0]
        certs.append({**rec, "own": {**rec.get("own", {}), **own}})
    return dataclasses.replace(
        facts,
        certificates=tuple(certs),
        proven={pc: "certificate"},
        assumed=ASSUMED,
    )


def _certified(state, pc, volatile, limit):
    """``(certificate, verdict, calls)`` of entry ``pc`` from ``state``, an image of
    the whole address space, verified; :class:`Unproven` where it has none or its verdict is
    not clean. ``calls`` is a composed one's :class:`~.components.Calls`, its census run from
    the start once for its verdict and its values (:func:`_played_once`), else None."""
    try:
        with cost.stage("certify"):
            cert = V.certify(state, pc, limit, max_cycles=MAX_CYCLES, exclude=_exclude(volatile))
    except RuntimeError as e:
        raise Unproven(f"entry ${pc:04X} is not certified: {e}") from e
    if isinstance(cert, V.Open):
        raise Unproven(f"entry ${pc:04X} has no cover point within {limit} calls: {cert}")
    ran = _played_once(state, cert)
    with cost.stage("verify"):
        verdict = V.verify(state, cert, taint=TAINT, calls=ran)
    if not verdict.ok:
        raise Unproven(f"entry ${pc:04X}: {verdict.failed}: {verdict.detail}")
    if verdict.assumed:
        raise Unproven(f"entry ${pc:04X} leans on excluded locations {verdict.assumed}")
    return cert, verdict, ran


def _played_once(state, cert):
    """One :class:`~.components.Calls` of a composed ``cert``'s calls from ``state`` with a
    census of its feed, run as far as its verdict and its values read it; None for another
    certificate."""
    if not isinstance(cert, V.Composed) or (cert.acc, cert.max_cycles) != (0, MAX_CYCLES):
        return None
    return C.Calls(state, cert.pc, sorted(cert.feed), max_cycles=MAX_CYCLES)


def _exact(cert, verdict, values):
    """A record's ``exact`` (:func:`~awhbitahl.facts.exact_of`): of a closed composition,
    with ``values_calls``, the calls its sandwich's value half played."""
    got = F.exact_of(cert, verdict.sandwich)
    if got["by"] == "sandwich":
        got["checked"]["values_calls"] = int(values.sandwich[1])
    return got


def _given(bound, state, joined):
    """``{addr: values}`` a start state gives the joined ``{addr: values}``: those it
    binds (``bound``), and of a byte it does not, the value it holds there."""
    return {a: tuple(bound.get(a, (state[a],))) for a in joined}


def _own(edges, values, given):
    """What a state's record keeps of the facts the join over the states takes from it: its
    ``edges`` ``[[pc, next], ...]``; ``cells`` and ``fetches`` ``{addr: [values]}`` it gives
    the joined ones (:func:`_given`), and those it leaves open; ``dead`` and ``live``
    (:class:`Valued`); each ascending."""
    return {
        "edges": sorted([int(a), int(b)] for a, b in edges),
        **{k: {int(a): sorted(map(int, v)) for a, v in got.items()} for k, got in given.items()},
        "cells_open": sorted(map(int, values.cells_open)),
        "fetches_open": sorted(map(int, values.fetches_open)),
        "dead": sorted(map(int, values.dead)),
        "live": sorted(map(int, values.live)),
    }


def _scratch(each, per):
    """The bytes each state's calls (:class:`Valued`, accesses ``per``) store before loading
    them or never access."""
    touched = [frozenset().union(*mine.values()) for mine in per]
    dead = frozenset().union(*(v.dead for v in each))
    return frozenset(
        a for a in dead if all(a in v.dead or a not in t for v, t in zip(each, touched))
    )


def _kept(placed, shut):
    """``placed`` (``{(pc, store, i): set}``) without the instructions ``shut``."""
    return {k: v for k, v in placed.items() if k[0] not in shut}


def _joined_values(each, states, name):
    """``{addr: values}`` of the :class:`Valued` field ``name`` joined over the start states:
    the bytes bound in every state that has them, each with its values in all of them and, in
    a state that never stores it, the value the state holds there."""
    bound, left = {}, set()
    for v in each:
        bound.update((a, set()) for a in getattr(v, name))
        left |= getattr(v, f"{name}_open")
    out = {}
    for a in sorted(set(bound) - left):
        values = set()
        for v, state in zip(each, states):
            values.update(getattr(v, name).get(a, (state[a],)))
        out[a] = tuple(sorted(values))
    return out


class Valued:
    """What the certified calls of one state give beside their accesses and edges
    (:func:`valued`).

    Attributes:
        slots, pairs: ``{(pc, store, i): frozenset}`` of addresses and of ``(base, index)``,
            as a lifter's run facts hold them (``slots``, ``bases``).
        open: the instructions whose accesses no fixed count places.
        cells, fetches: ``{addr: tuple of values}`` of the bound data cells and code cells.
        cells_open, fetches_open: the cells of each kind the calls do not bound, a data cell
            that may hold every value among them.
        dead, live: the bytes no call loads before storing it, and those some call does.
        sandwich: of a closed composition, ``(accesses, values)``: the calls played whose
            accesses and edges, and whose value facts, are its closure's
            (``docs/segmentation.md``, *The sandwich*); 0 otherwise.
    """

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(self, placed, cells, fetches, dead, live, sandwich=0, every=True):
        self.slots, self.pairs, self.open = placed
        every = {a for a, v in cells[0].items() if len(v) == 0x100} if every else set()
        self.cells = {a: v for a, v in cells[0].items() if a not in every}
        self.cells_open = set(cells[1]) | every
        self.fetches, self.fetches_open = fetches
        self.dead, self.live = frozenset(dead), frozenset(live)
        self.sandwich = sandwich

    def record(self):
        """The JSON-ready counts of a certificate's record."""
        return {
            "slots": len(self.slots),
            "slots_open": [f"{q:04x}" for q in sorted(self.open)],
            "cells": len(self.cells),
            "cells_open": len(self.cells_open),
            "fetches": len(self.fetches),
            "fetches_open": [f"{a:04x}" for a in sorted(self.fetches_open)],
            "scratch": len(self.dead - self.live),
            **({"claim": "sandwich", "sandwich": list(self.sandwich)} if self.sandwich else {}),
        }


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def valued(state, pc, cert, acc, volatile, limit=LIMIT, sandwich=0, noted=None, calls=None):
    """The :class:`Valued` of certificate ``cert`` of entry ``pc`` from ``state``, an
    image of the whole address space,
    ``acc`` its accesses ``{(pc, store): addresses}``: its calls replayed once each
    (jennings' :mod:`~awhbitahl.facts` stages, each class's first call where a value
    is not asked for), the slots and pairs where they join to the certified accesses, the
    values each code cell held when fetched where the certificate bounds them, the values each
    data cell of the feed held, and the bytes dead at entry; ``sandwich`` the calls whose
    accesses and edges a closed composition's verdict found its closure's, ``noted`` what its
    runs showed the verdict (:func:`~awhbitahl.compose.noted`), None to compose again;
    ``calls`` as :func:`composed_valued` takes it."""
    mine = F.Facts(acc, frozenset({pc} | {q for e in cert.edges for q in e}))
    if isinstance(cert, V.Composed):
        return composed_valued(state, pc, cert, mine, volatile, sandwich, noted, calls)
    ran = C.Calls(state, pc, max_cycles=MAX_CYCLES)
    run = {"limit": limit, "max_cycles": MAX_CYCLES}
    passes = F.Passes(state, pc, cert, mine, **run, calls=ran)
    cells = stored(state, pc, cert, mine, volatile, passes)
    at, pairs, _, shut = F.slot_values(state, pc, cert, mine, **run, calls=ran, passes=passes)
    fetched, _, left = F.cell_values(state, pc, cert, mine, **run, passes=passes)
    dead, live = F.scratch(
        state, pc, cert, mine, _spans(volatile), max_cycles=MAX_CYCLES, calls=ran
    )
    fetched = {a: tuple(v) for a, v in fetched.items() if a not in left}
    return Valued(
        (at, pairs, set(shut)),
        cells,
        (fetched, set(left)),
        dead,
        live,
    )


def _bits(raw, n):
    """``n`` rows of the values set in 32-byte bitsets ``raw``."""
    bits = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little").reshape(n, 256)
    return [set(np.flatnonzero(b).tolist()) for b in bits]


def _noted_calls(state, pc, n, stores, asked, ran=None):
    """``(slots, pairs, open, fetched, stored, early)`` of the first ``n`` whole calls
    (``stores`` the bool bytes stored), ``asked`` the bool code and data bytes whose values
    are asked for; ``fetched`` ``{addr: (values, kind)}`` as the composed runs note them, and
    ``early`` the bytes some call loads before storing them; ``ran`` a
    :class:`~.components.Calls` of them whose census gives their classes, None for one of its
    own (:func:`_full`)."""
    return _full(state, pc, n, stores, asked, ran)[1]


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def _full(state, pc, n, stores, asked, ran=None):
    """``(machine, noted)``: :func:`_noted_calls`' ``noted`` of the first ``n`` calls, played
    on ``machine`` of their own, left after them."""
    flat = bytes(state)[:0x10000]
    m = C.machine(flat)
    if not n:
        return m, ({}, {}, set(), {}, {}, set())
    ran = C.Calls(state, pc, max_cycles=MAX_CYCLES) if ran is None else ran
    run = {"max_cycles": MAX_CYCLES}
    got = NativeValued(
        np.asarray(asked[0], np.uint8).tobytes(), flat, *F.FETCH_TABLES, flat, *F.SLOT_TABLES, True
    )
    got.store(np.asarray(asked[1], np.uint8).tobytes(), flat)
    F._replayed(  # pylint: disable=protected-access
        lambda k: m.value_calls(got, pc, 0, MAX_CYCLES, k), n, "values"
    )
    slots, pairs, shut = F.slots(state, pc, n, stores, **run, ran=ran, pairs=got)
    cells, bits, seen, other = got.cells()
    cells = np.frombuffer(cells, np.uint16).tolist()
    kinds = [int(f) | int(o) << 1 for f, o in zip(seen, other)]
    fetched = {a: (v, k) for a, v, k in zip(cells, _bits(bits, len(cells)), kinds) if k}
    held = F._stored_of(got.stored())  # pylint: disable=protected-access
    early = set(F.loaded_first(state, pc, n, **run, calls=ran))
    return m, (slots, pairs, set(shut), fetched, {a: set(v) for a, v in held.items()}, early)


def _seen(noted):
    """``({addr: values}, {addr: kind})`` of the fetches a native ``noted`` holds."""
    addrs, raw = noted["fetched"]
    return dict(zip(addrs, _bits(raw, len(addrs)))), dict(zip(addrs, noted["kind"]))


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _fetched(state, pc, cert, noted, lead, cells):
    """``(values, open)`` of the code bytes ``cells`` as composed certificate ``cert``'s runs
    (``noted``) and lead calls (``lead``, as :func:`_lead_noted` has them) fetch them; a byte
    a run fetches other than as an operand and some run stores is composed again held whole."""
    image, feed = np.frombuffer(bytes(state)[:0x10000], np.uint8), set(cert.feed)
    seen, kind = _seen(noted)
    written = set(noted["stored"][0])
    moving = {a for a in cells if a not in feed and kind.get(a, 0) & 2 and a in written}
    exact, shut = {}, set(moving)
    if moving:
        vol = tuple(range(lo, hi) for lo, hi in cert.volatile)
        run = {"acc": cert.acc, "max_cycles": cert.max_cycles}
        try:
            comp = K.compose(state, pc, volatile=vol, whole=moving, **run)
            exact = _seen(K.noted(state, comp, pc, **run))[0]
            held = {c for cs in comp.cells for c in cs}
            shut = set()
        except K.Refused:
            held = set()
        exact = {a: v for a, v in exact.items() if a in held & moving}
    values = {}
    for a in map(int, cells):
        got = exact.get(a, seen.get(a, set())) | lead.get(a, (set(), 0))[0]
        values[a] = sorted({int(image[a])} | got)
    return values, shut


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def _masks(state, mine, volatile):
    """``(data, cand, stores, code)`` bool masks of composed accesses and instructions
    ``mine``: the data bytes whose values are asked for, those loaded and stored, those stored
    and those of code (:func:`~awhbitahl.facts.footprint`)."""
    loaded, stores, code = F.footprint(mine, state)
    data, cand = stores & (~code | loaded), loaded & stores
    for lo, hi in F.exclude(_spans(volatile)):
        data[lo:hi] = cand[lo:hi] = False
    return data, cand, stores, code


def composed_valued(state, pc, cert, mine, volatile, sandwich=0, noted=None, calls=None):
    """The :class:`Valued` of composed certificate ``cert`` (accesses and instructions
    ``mine``): what its runs and lead calls show, a unit's cell's values widened past its mask,
    a byte no run stores bound, and a byte dead where no run loads it before storing it. Of a
    closed one, sandwiched (:func:`_sandwiched`) from the ``sandwich`` calls its verdict
    played, ``calls`` a :class:`~.components.Calls` of them whose census it reads, None for one
    of its own;
    ``noted`` what its runs show, None to compose again for it."""
    data, cand, stores, code = _masks(state, mine, volatile)
    if noted is None:
        run = {"acc": cert.acc, "max_cycles": cert.max_cycles}
        noted = K.noted(state, cert.composition(), pc, **run)
    asked = (stores, (code & stores, data))
    lead = _noted_calls(state, pc, cert.lead, *asked)
    keys = np.frombuffer(noted["slots"], np.uint64).astype(np.int64)
    twos = np.frombuffer(noted["pairs"], np.uint64).astype(np.int64)
    bad = set(noted["open"]) | lead[2]
    bad |= {int(q) for q in np.unique(keys >> 36) if stores[q]}
    at = F.merge(F._decoded([keys], bad, F._address), lead[0])  # pylint: disable=protected-access
    pairs = F.merge(F._decoded([twos], bad, F._pair), lead[1])  # pylint: disable=protected-access
    fetched, open_ = _fetched(state, pc, cert, noted, lead[3], np.flatnonzero(code & stores))
    addrs, raw = noted["stored"]
    held = dict(zip(addrs, _bits(raw, len(addrs))))
    still = set(np.flatnonzero(data).tolist()) - set(held)
    for a, v in lead[4].items():
        held[a] = held.get(a, set()) | v
    ctx = (state, cert, mine, data, cand, still, open_)
    got = _finish(ctx, (at, pairs, bad), fetched, held, set(noted["early"]) | lead[5])
    if cert.closed:
        got.sandwich = (sandwich, _sandwiched(ctx, got, (asked, bad), sandwich or K.PREFIX, calls))
    return got


def _finish(ctx, placed, fetched, held, early):
    """The :class:`Valued` of a composed certificate (``ctx`` its state, certificate,
    accesses, data and scratch candidate bytes, the data bytes no run stores and the code
    bytes left open) from ``placed`` ``(slots, pairs, bad)``, the values ``fetched`` of its
    stored code bytes and ``held`` of its data bytes, and the bytes loaded ``early``."""
    state, cert, mine, data, cand, still, open_ = ctx
    at, pairs, bad = placed
    left = F.differ(at, mine.accesses, bad)
    shut = left | bad
    at = {q: v for q, v in at.items() if q[0] not in shut}
    pairs = {q: v for q, v in pairs.items() if q[0] not in shut}
    image, feed = np.frombuffer(bytes(state)[:0x10000], np.uint8), set(cert.feed)
    values = {
        a: tuple(sorted({int(image[a])} | held.get(a, set())))
        for a in np.flatnonzero(data).tolist()
        if a in feed or a in still
    }
    values = F.widened(values, cert.masks)
    fetched = {a: tuple(v) for a, v in F.widened(fetched, cert.masks).items() if a not in open_}
    dead = [a for a in np.flatnonzero(cand).tolist() if a not in early]
    live = [a for a in np.flatnonzero(cand).tolist() if a in early]
    data_open = set(np.flatnonzero(data).tolist()) - feed - still
    return Valued((at, pairs, shut), (values, data_open), (fetched, open_), dead, live)


#: The fields of a :class:`Valued` the sandwich compares.
SANDWICHED = (
    "slots",
    "pairs",
    "open",
    "cells",
    "cells_open",
    "fetches",
    "fetches_open",
    "dead",
    "live",
)


def _played(n):
    """Whether :func:`~awhbitahl.certificate.verify` played ``n`` calls without the whole
    state repeating: it plays :data:`~awhbitahl.compose.PREFIX` calls doubled."""
    k, r = divmod(n, K.PREFIX)
    return r == 0 and k & (k - 1) == 0


#: The fields of a :class:`Valued` only the values its data bytes hold give.
HELD = ("cells", "cells_open")
#: The calls the sandwich's value half plays first.
FIRST = 1 << 12


def _sandwiched(ctx, upper, ask, prefix, ran=None):
    """The calls played whose :class:`Valued` is ``upper``, a closed composition's, the
    sandwich: what the closure's runs show is an upper bound on its calls' facts, what its
    first ``n`` calls played show a lower bound, and the two equal make it exact at any
    ``n``. ``n`` starts at :data:`FIRST` and doubles until they agree; raises
    :class:`Unproven` where :data:`~awhbitahl.compose.SANDWICH` calls do not, or all the calls
    before the whole state repeats (``prefix``, the verdict's, tells where), naming the fields
    that differ. ``ran`` is a :class:`~.components.Calls` of them whose census gives their
    classes.

    Each field of the lower bound only grows with ``n`` and stays within the upper, so one
    that agrees at ``n`` agrees at every later ``n``: once only the fields of :data:`HELD`
    differ, the calls after are played storing the data bytes' values alone, on the same
    machine."""
    state, cert = ctx[0], ctx[1]
    asked, bad = ask
    image = np.frombuffer(bytes(state)[:0x10000], np.uint8)
    code = np.flatnonzero(asked[1][0]).tolist()
    whole = K.SANDWICH if _played(prefix) else prefix

    def lower(got):
        fetched = {a: sorted({int(image[a])} | set(got[3].get(a, (set(), 0))[0])) for a in code}
        return _finish(ctx, (got[0], got[1], bad | got[2]), fetched, got[4], got[5])

    def refused(n, differ):
        how = f"entry ${cert.pc:04X}: its closure's {', '.join(differ)} are not those"
        return Unproven(f"{how} of {n} calls played")

    n = min(FIRST, whole)
    while True:
        m, got = _full(state, cert.pc, n, *asked, ran)
        differ = [k for k in SANDWICHED if getattr(upper, k) != getattr(lower(got), k)]
        if not differ:
            return n
        if set(differ) <= set(HELD):
            break
        if n >= whole:
            raise refused(n, differ)
        n = min(2 * n, whole)
    held = dict(got[4])
    values = Stored(np.asarray(asked[1][1], np.uint8).tobytes(), bytes(state)[:0x10000])
    while n < whole:
        more = min(2 * n, whole) - n
        F._replayed(  # pylint: disable=protected-access
            lambda k: m.stored_calls(values, cert.pc, 0, MAX_CYCLES, k), more, "stored"
        )
        n += more
        for a, v in F._stored_of(values.values()).items():  # pylint: disable=protected-access
            held[a] = held.get(a, set()) | set(v)
        low = lower((*got[:4], held, got[5]))
        differ = [k for k in HELD if getattr(upper, k) != getattr(low, k)]
        if not differ:
            return n
    raise refused(n, differ)


def _spans(volatile):
    """``volatile`` as ``(lo, hi)`` pairs."""
    return tuple((lo, hi) for lo, hi in volatile)


def stored(state, pc, cert, facts, volatile, passes):
    """``(cells, open)``: jennings' ``data_values`` of the bytes ``facts`` stores outside the
    stack page, ``volatile`` and the code run: each of the certificate's feed with every value
    it holds over its calls, in the first of ``passes`` (jennings' ``Passes``), and the
    others."""
    cells, left = F.data_values(
        state, pc, cert, facts, volatile, max_cycles=MAX_CYCLES, passes=passes
    )
    return cells, set(left)


def _called(state, regs, pc):
    """``(machine, pcs, log)`` of one call of entry ``pc`` with ``A = 0`` from ``state`` (an
    image of the whole address space) and ``regs`` ``(x, y, p)``."""
    m = mpu_of(NativeMemory(bytes(state)[:0x10000]))
    m.mpu.x, m.mpu.y, m.mpu.p = regs
    trace, log = m.run_to_rts_accesses(pc, 0, MAX_CYCLES)
    return m, np.asarray(trace.pc, np.int64), np.asarray(log, np.int64)


def certify_call(state, pc, volatile, regs=(0, 0, 0)):
    """The :class:`~awhbitahl.facts.Facts` of one call of entry ``pc`` with ``A = 0`` from ``state``
    and ``regs`` ``(x, y, p)``, its certificate the call run again and seen alike, event for
    event; :class:`Unproven` where it does not return, loads a volatile address or differs."""
    flat = bytes(state)[:0x10000]
    m, pcs, log = _called(flat, regs, pc)
    if m.pc != 2:
        raise Unproven(f"entry ${pc:04X} does not return within {MAX_CYCLES} cycles")
    _, again, twice = _called(flat, regs, pc)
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
    mine = F.Facts(acc, frozenset(pcs.tolist()))
    _, wrote, code = F.footprint(mine, flat)
    keep = ~vol
    keep[C.STACK.start : C.STACK.stop] = False
    fetched, cells, pairs = _passed(flat, regs, pc, code & wrote, wrote & ~code & keep)
    k, more = _slots(flat, regs, pc)
    bad = {int(q) for q in np.unique(k >> 36) if code[q] and wrote[q]}
    slots = F._decoded([k], bad, F._address)  # pylint: disable=protected-access
    bases = F._decoded([pairs, more], bad, F._pair)  # pylint: disable=protected-access
    first = {}
    for w, a in zip(store.tolist(), ea.tolist()):
        first.setdefault(a, w)
    loaded = {a for a, w in zip(ea.tolist(), store.tolist()) if not w}
    scratch = frozenset(a for a, w in first.items() if w and a in loaded and keep[a])
    record = {
        "how": "call",
        "state": V.state_digest(flat),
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
        assumed=ASSUMED,
        slots=slots,
        bases=bases,
        state_slots=(slots,),
        state_bases=(bases,),
        cells=cells,
        scratch=scratch,
        fetches=fetched,
    )


def _passed(flat, regs, pc, code, data):
    """``(fetches, cells, pairs)`` of the call: each byte of bool ``code`` it fetches with the
    values it held then and in ``flat``, each byte of bool ``data`` with its start value and
    every value the call stores, and the call's pair keys."""
    got = NativeValued(
        np.asarray(code, np.uint8).tobytes(), flat, *F.FETCH_TABLES, flat, *F.SLOT_TABLES, True
    )
    got.store(np.asarray(data, np.uint8).tobytes(), flat)
    m = mpu_of(NativeMemory(flat))
    m.mpu.x, m.mpu.y, m.mpu.p = regs
    m.value_calls(got, pc, 0, MAX_CYCLES, 1)
    addrs, raw, seen, _ = got.cells()
    addrs = np.frombuffer(addrs, np.uint16).tolist()
    fetched = {
        a: tuple(sorted(v | {flat[a]})) for a, v, s in zip(addrs, _bits(raw, len(addrs)), seen) if s
    }
    cells = {
        a: tuple(v) for a, v in F._stored_of(got.stored()).items()
    }  # pylint: disable=protected-access
    return fetched, cells, np.frombuffer(got.pairs()[0], np.uint64).astype(np.int64)


def _slots(flat, regs, pc):
    """``(slots, pairs)``: the keys of the call's data accesses and pairs, as
    :func:`awhbitahl.facts.slots` has them."""
    m = mpu_of(NativeMemory(flat))
    m.mpu.x, m.mpu.y, m.mpu.p = regs
    _, keys, pairs, _ = m.slot_calls(pc, 0, MAX_CYCLES, 1, flat, *F.SLOT_TABLES)
    return tuple(np.frombuffer(b, np.uint64).astype(np.int64) for b in (keys, pairs))
