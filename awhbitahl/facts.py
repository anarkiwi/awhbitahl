# pylint: disable=too-many-lines
"""Run facts of a repeatedly called entry from each start state: the :class:`Facts` type, its
join, union and diff, exactness records, and the tables the native runs note fetches and
slots by (docs/facts.md).
"""

import dataclasses
from dataclasses import dataclass, field
from functools import reduce

import numpy as np
from cloudchaymber.flow.graph import LEN, instruction_bytes
from cloudchaymber.isa import OPCODES, length

from awhbitahl import components as C
from awhbitahl.layout import INDEXES, N_ACC, bitsets, flat

#: The calls a certificate or closure may cover at most.
LIMIT = 2_000_000
#: The cycles one call may take.
MAX_CYCLES = 10_000_000
#: What a certified fact rests on, beside the check itself.
ASSUMED = (
    "the native 6502 core is the machine and its flow tables name every input of each output",
    "every load of an input range is an input whose value steers only hardware writes",
    "no excluded location (the stack page, the volatile ranges) carries state",
    "the host calls the entry with A = 0 only",
)


@dataclass(frozen=True)
class Facts:
    """The certified facts of an entry's calls from its start states, as a lifter takes them
    (fields in docs/facts.md). :func:`certify` and :func:`awhbitahl.runfacts.certify` give
    them; :func:`union` joins two; a value field is None where the proof does not give it.

    ``accesses`` ``{(pc, store): frozenset}``; ``proven`` ``{pc: how}``; ``certificates``
    each state's JSON-ready record; ``states`` each state's own ``accesses``; ``slots`` and
    ``bases`` ``{(pc, store, i): frozenset}``; ``cells`` and ``fetches`` ``{addr: values}``;
    ``entry`` the entry registers and ``driver`` the host's accesses between calls;
    ``heights`` ``{pc: frozenset}`` SP at an instruction less SP at its call's entry.
    """

    accesses: dict = field(default_factory=dict)
    executed: frozenset = frozenset()
    edges: frozenset = frozenset()
    proven: dict = field(default_factory=dict)
    certificates: tuple = ()
    states: tuple = ()
    assumed: tuple = ()
    slots: dict = None
    bases: dict = None
    state_slots: tuple = None
    state_bases: tuple = None
    cells: dict = None
    scratch: frozenset = None
    fetches: dict = None
    entry: dict = None
    driver: frozenset = None
    banks: dict = None
    bank_accesses: dict = None
    bank_fetches: dict = None
    outputs: frozenset = frozenset()
    bank_values: dict = None
    bank_bases: dict = None
    bank_jumps: dict = None
    heights: dict = None

    def __or__(self, other):
        return union(self, other)

    def addresses(self, pcs):
        """The addresses the data accesses (loads and stores) of instructions ``pcs`` take."""
        out = set()
        for pc in pcs:
            out |= self.accesses.get((pc, False), frozenset())
            out |= self.accesses.get((pc, True), frozenset())
        return out

    def touches(self, a):
        """Whether a data access of the calls takes address ``a``."""
        return any(a in at for at in self.accesses.values())

    def reads(self, a, fetched=False):
        """Whether the calls may read byte ``a``: a data access takes it or, where
        ``fetched``, an executed instruction may hold it."""
        held = fetched and any((a - k) & 0xFFFF in self.executed for k in range(3))
        return held or self.touches(a)

    def ran(self, pc):
        """Whether instruction ``pc`` runs."""
        return pc in self.executed

    def summary(self):
        """JSON-ready counts and the proof's records."""
        return {
            "entries": {f"{pc:04x}": how for pc, how in sorted(self.proven.items())},
            "executed": len(self.executed),
            "sites": len(self.accesses),
            "certificates": list(self.certificates),
            "assumed": list(self.assumed),
        }


class Unproven(RuntimeError):
    """A run fact asked for that no check proves."""


def merge(a, b):
    """The sets ``a`` and ``b`` (``{key: frozenset}``) together, key by key."""
    out = dict(a)
    for k, at in b.items():
        out[k] = out.get(k, frozenset()) | at
    return out


def per_state(a, b):
    """Per-state sets ``a`` and ``b`` (tuples of ``{key: frozenset}``) together: each
    state's merged where both give the same number of states, else the side that gives any."""
    if a and b and len(a) == len(b):
        return tuple(merge(x, y) for x, y in zip(a, b))
    return a or b


def value_sets(a, b, name):
    """The value sets ``name`` (``cells`` or ``fetches``) of facts ``a`` and ``b`` together:
    a byte one side bounds where the other bounds it too (the values of both) or never reads
    it (no data access takes it; for ``fetches``, no executed instruction may hold it)."""
    return _values((a, b), None, name)


def _unbound(part, image, name):
    """bool [65536]: the bytes facts ``part`` of a run from ``image`` may change that its
    value set ``name`` would bound: for ``cells`` those it stores, a byte only run aside, for
    ``fetches`` those of its instructions it stores."""
    loaded, stored, code = footprint(Facts(part.accesses, part.executed), image)
    return stored & (code if name == "fetches" else ~code | loaded)


def _values(parts, images, name):
    """The value sets ``name`` of ``parts`` together, None where one has none: each byte some
    part bounds, with the values of every part that bounds it. A part that does not drops
    the byte where it may change it; else, with ``images``, it adds the value its own holds
    there, and without them drops the byte where it reads it."""
    if name == "fetches" and parts and all(p.bank_fetches is not None for p in parts):
        out = {}
        for part in parts:
            for (addr, _), values in part.bank_fetches.items():
                out.setdefault(addr, set()).update(values)
        return {a: tuple(sorted(v)) for a, v in out.items()}
    if any(getattr(p, name) is None for p in parts):
        return None
    left = [_unbound(p, m, name) for p, m in zip(parts, images or ())]
    out = {}
    for at in sorted(set().union(*(getattr(p, name) for p in parts))):
        values = set()
        for i, part in enumerate(parts):
            got = getattr(part, name).get(at)
            if got is not None:
                values.update(got)
            elif images is None and part.reads(at, name == "fetches"):
                break
            elif images is not None and left[i][at]:
                break
            elif images is not None:
                values.add(images[i][at])
        else:
            out[at] = tuple(sorted(values))
    return out


def kept_scratch(facts, other):
    """The scratch bytes of ``facts`` that stay scratch beside facts ``other``: those
    ``other`` holds scratch too or never loads."""
    if facts.scratch is None or other.scratch is None:
        return None
    loaded = {a for (_, store), at in other.accesses.items() if not store for a in at}
    return frozenset(x for x in facts.scratch if x in other.scratch or x not in loaded)


def _entries(a, b):
    """Entry register sets ``a`` and ``b`` together, register by register."""
    return {r: tuple(sorted(set(a.get(r, ())) | set(b.get(r, ())))) for r in a.keys() | b.keys()}


#: What makes a record's claim hold (docs/facts.md#exactness).
EXACT_BY = (
    "determinism",
    "prefix replay",
    "verified transitions",
    "sandwich",
    "taint",
    "congruence",
)


def exactness(by, prefix_calls, **checked):
    """A record's ``exact``: its claim, ``exact``, the check ``by`` (:data:`EXACT_BY`) that
    makes it hold, the calls ``prefix_calls`` that check played from the start state and what
    else it ``checked``, and ``only_claimed``, the elements the claim holds that the calls
    played do not make: none, as every check refuses a claim that holds more."""
    if by not in EXACT_BY:
        raise ValueError(f"no check {by!r}")
    return {
        "claim": "exact",
        "by": by,
        "checked": {"prefix_calls": int(prefix_calls), **checked},
        "only_claimed": dict.fromkeys(("accesses", "edges", "cells", "fetches"), 0),
    }


#: The kinds of element a :class:`Facts` holds (docs/factsources.md).
MAPPED = ("bank_pc", "bank_access", "bank_fetch", "bank_value", "bank_base", "bank_jump")
KINDS = ("executed", "edge", "access", "slot", "base", "cell", "fetch", "scratch") + MAPPED


def _keyed(placed, wide):
    """Element keys ``(pc, store, i, *item)`` of ``{(pc, store, i): frozenset}``."""
    return {(*k, *(x if wide else (x,))) for k, got in (placed or {}).items() for x in got}


def elements(facts):
    """``{kind: set of element keys}`` of :class:`~awhbitahl.facts.Facts` ``facts``."""
    return {
        "executed": {(pc,) for pc in facts.executed},
        "edge": set(facts.edges),
        "access": {(pc, s, a) for (pc, s), at in facts.accesses.items() for a in at},
        "slot": _keyed(facts.slots, False),
        "base": _keyed(facts.bases, True),
        "cell": {(a, v) for a, vs in (facts.cells or {}).items() for v in vs},
        "fetch": {(a, v) for a, vs in (facts.fetches or {}).items() for v in vs},
        "scratch": {(a,) for a in facts.scratch or ()},
        "bank_pc": {(pc, b) for pc, banks in (facts.banks or {}).items() for b in banks},
        "bank_access": _keyed(facts.bank_accesses, False),
        "bank_fetch": _keyed(facts.bank_fetches, False),
        "bank_value": _keyed(facts.bank_values, False),
        "bank_base": _keyed(facts.bank_bases, True),
        "bank_jump": _keyed(facts.bank_jumps, False),
    }


def diff(a, b):
    """``{kind: {"added": [...], "removed": [...]}}``: the element keys (:func:`elements`)
    :class:`Facts` ``b`` holds and ``a`` does not, and those ``a`` holds and ``b`` does not,
    ascending, for each kind either holds one of."""
    x, y = elements(a), elements(b)
    out = {}
    for kind in KINDS:
        added, removed = sorted(y[kind] - x[kind]), sorted(x[kind] - y[kind])
        if added or removed:
            out[kind] = {"added": added, "removed": removed}
    return out


def _open(part):
    """The instructions of facts ``part`` with a data access and no slot: those its proof
    places no access of."""
    placed = {q for q, _, _ in part.slots}
    return {q for q, _ in part.accesses if q not in placed}


def _placed(placed, shut):
    """``placed`` (``{(pc, store, i): set}``) without the instructions ``shut``."""
    return {k: v for k, v in placed.items() if k[0] not in shut}


def joined(parts, images=None, apart=False):
    """:class:`Facts` ``parts`` together (docs/facts.md#one-facts-type): the song set of the
    runs from ``images``, one per part and held on its own, or without them of parts that may
    share a run. Per-state facts follow part by part, or with ``apart`` are joined state by
    state (:func:`per_state`); an instruction a part leaves open has no slot in any."""
    parts = tuple(parts)
    shut = set()
    if all(p.slots is not None for p in parts):
        shut.update(*map(_open, parts))
    got = {}
    for name in ("slots", "bases", "entry", "driver"):
        held = [getattr(p, name) for p in parts]
        got[name] = None if any(e is None for e in held) else held
    for name in ("states", "state_slots", "state_bases"):
        held = [getattr(p, name) for p in parts]
        if any(e is None for e in held):
            got[name] = None
        elif apart:
            got[name] = reduce(per_state, held, ())
        else:
            got[name] = tuple(s for e in held for s in e)
    for name in ("slots", "bases"):
        if got[name] is not None:
            got[name] = reduce(merge, (_placed(e, shut) for e in got[name]), {})
        if got[f"state_{name}"] is not None:
            got[f"state_{name}"] = tuple(_placed(s, shut) for s in got[f"state_{name}"])
    dead = None
    if all(p.scratch is not None for p in parts):
        touched = [frozenset().union(*p.accesses.values()) for p in parts]
        dead = frozenset(
            x
            for p in parts
            for x in p.scratch
            if all(x in q.scratch or x not in at for q, at in zip(parts, touched))
        )
    return Facts(
        reduce(merge, (p.accesses for p in parts), {}),
        frozenset().union(*(p.executed for p in parts)),
        frozenset().union(*(p.edges for p in parts)),
        {k: v for p in parts for k, v in p.proven.items()},
        tuple(c for p in parts for c in p.certificates),
        got["states"],
        tuple(dict.fromkeys(a for p in parts for a in p.assumed)),
        got["slots"],
        got["bases"],
        got["state_slots"],
        got["state_bases"],
        _values(parts, images, "cells"),
        dead,
        _values(parts, images, "fetches"),
        reduce(_entries, got["entry"]) if got["entry"] else None,
        reduce(frozenset.union, got["driver"]) if got["driver"] else None,
        outputs=frozenset().union(*(p.outputs for p in parts)),
        **{
            name: (
                reduce(merge, (getattr(p, name) for p in parts), {})
                if parts and all(getattr(p, name) is not None for p in parts)
                else None
            )
            for name in (
                "banks",
                "bank_accesses",
                "bank_fetches",
                "bank_values",
                "bank_bases",
                "bank_jumps",
                "heights",
            )
        },
    )


def union(a, b):
    """:class:`Facts` ``a`` and ``b`` together, as the facts of the song set they come from
    (docs/facts.md#one-facts-type): :func:`joined` of the two, their per-state facts joined
    state by state."""
    return joined((a, b), apart=True)


def exclude(volatile):
    """The ranges a certificate takes to carry no state: the stack page and `volatile`."""
    return ((C.STACK.start, C.STACK.stop), *volatile)


#: :func:`awhbitahl.layout.flat`, by the name its importers use.
_flat = flat


# pylint: disable-next=too-many-arguments
def certify(
    states, pc, volatile=(), values=False, *, limit=LIMIT, assumed=ASSUMED, calls=None, workers=1
):
    """The :class:`Facts` of entry `pc` from each of `states` (flat images, in order) as
    :func:`awhbitahl.runfacts.certify` gives them, of every call or of `calls`; of every call
    without `values`, no field of values. `workers` bounds concurrent state jobs (docs/facts.md)."""
    # pylint: disable-next=import-outside-toplevel,cyclic-import
    from awhbitahl import runfacts

    got = runfacts.certify(states, pc, volatile, limit, calls=calls, workers=workers)
    if calls is None and not values:
        got = dataclasses.replace(got, **{k: None for k in VALUE_FIELDS})
    return dataclasses.replace(got, assumed=tuple(assumed))


#: The fields of :class:`Facts` that hold values.
VALUE_FIELDS = (
    "slots",
    "bases",
    "state_slots",
    "state_bases",
    "cells",
    "scratch",
    "fetches",
)


def song_data(facts, image):
    """bool [65536]: the bytes the loads of `facts` read, minus those its stores may write,
    minus the bytes of its instructions (:func:`footprint`'s ``code``)."""
    loaded, stored, code = footprint(facts, image)
    return loaded & ~stored & ~code


def footprint(facts, image):
    """bool [65536] ``(loaded, stored, code)``: the bytes the loads and stores of `facts`
    take and those of its instructions, each executed instruction in every form its opcode
    takes: each opcode the ``fetches`` of `facts` hold at it, where it has them, and the one
    `image` holds."""
    loaded, stored, ran = (np.zeros(0x10000, bool) for _ in range(3))
    for (_, store), at in facts.accesses.items():
        (stored if store else loaded)[list(at)] = True
    ran[list(facts.executed)] = True
    code = instruction_bytes(np.frombuffer(flat(image), np.uint8), ran)
    fetched = getattr(facts, "fetches", None) or {}
    for pc in facts.executed & fetched.keys():
        for op in fetched[pc]:
            code[[(pc + i) & 0xFFFF for i in range(length(op))]] = True
    return loaded, stored, code


#: Opcodes whose operand bytes form an address or a control transfer.
ADDRESSING = np.array([OPCODES[op][1] not in ("imm", "impl", "acc") for op in range(256)])


#: Index masks by opcode: zero-page indexed modes wrap in the page.
WRAP = np.array([0xFF if OPCODES[op][1] in ("zpx", "zpy") else 0xFFFF for op in range(256)])
#: Opcodes of the ``(zp,X)`` mode: their pair is the pointer's address and the pointer.
POINTS_X = np.array([OPCODES[op][1] == "indx" for op in range(256)])


#: The per-opcode tables :meth:`~awhbitahl.native.MPU.slot_calls` places
#: accesses by.
SLOT_TABLES = (
    N_ACC.astype(np.uint8).tobytes(),
    INDEXES.astype(np.uint8).tobytes(),
    WRAP.tolist(),
    POINTS_X.astype(np.uint8).tobytes(),
)


def _address(k):
    """The address of a slot key."""
    return int(k & 0xFFFF)


def _pair(k):
    """``(base, index)`` of a pair key."""
    return int(k >> 16 & 0xFFFF), int(k & 0xFFFF)


def _decoded(keys, bad, value):
    """``{(pc, store, i): frozenset of value(key)}`` of encoded keys, `bad` instructions
    left out."""
    out = {}
    for k in np.unique(np.concatenate(keys)) if keys else ():
        q = (int(k >> 36), bool(k >> 35 & 1), int(k >> 32 & 7))
        if q[0] not in bad:
            out.setdefault(q, set()).add(value(k))
    return {q: frozenset(v) for q, v in sorted(out.items())}


def differ(got, known, bad):
    """The instructions but `bad` whose slots `got` do not join to their accesses `known`
    (``{(pc, store): addresses}``)."""
    seen = {}
    for (q, st, _), at in got.items():
        seen[(q, st)] = seen.get((q, st), frozenset()) | at
    return {q for (q, st), at in known.items() if q not in bad and seen.get((q, st)) != at}


#: The per-opcode tables :meth:`~awhbitahl.native.MPU.fetch_calls` reads
#: operand bytes by: instruction length and whether they form an address or transfer.
FETCH_TABLES = (LEN.astype(np.uint8).tobytes(), ADDRESSING.astype(np.uint8).tobytes())


def _stored_of(got):
    """``{addr: values}`` of the ``(cells, values)`` of a native ``Stored``."""
    cells, bits = got
    bits = bitsets(bits)
    return {
        a: tuple(np.flatnonzero(b).tolist())
        for a, b in zip(np.frombuffer(cells, np.uint16).tolist(), bits)
    }
