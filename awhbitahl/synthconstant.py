"""The calls of a side whose branch reads only what their own code sets from constants, found
from the code and the access log: no entry bit reaches the branch by data or address there, so
its taint is known empty without learning it (docs/synth.md, *Candidates*)."""

from typing import NamedTuple

import numpy as np
from cloudchaymber.flow import semantics as S
from cloudchaymber.isa import OPCODES, length

_DIRECT = ("abs", "zp")


class Constants(NamedTuple):
    """Per cell a side's branch depends on, the instructions storing it from constants or from
    itself (``stores``, ``{address: pcs}``), and the bytes that being fixed rests on
    (``reads``)."""

    stores: dict
    reads: np.ndarray


def preceding(edges, into=None):
    """``{pc: {pcs run just before it}}`` of ``edges``, added to ``into`` where given."""
    into = {} if into is None else into
    for p, q in edges:
        into.setdefault(q, set()).add(p)
    return into


class _Code:
    """Which values the code run (``into``, :func:`preceding`) from ``entry`` sets from
    constants alone, no byte it takes for one in the mask ``variable``."""

    def __init__(self, image, entry, into, variable):
        self.image, self.entry, self.into, self.variable = image, entry, into, variable
        self.reads, self.known = set(), {}

    def fixed(self, addrs):
        """Whether no byte of ``addrs`` varies, each noted in ``reads``."""
        self.reads.update(addrs)
        return not self.variable[list(addrs)].any()

    def whole(self, pc):
        """Whether the instruction at ``pc`` has only fixed bytes."""
        return self.fixed([(pc + i) & 0xFFFF for i in range(length(self.image[pc]))])

    def direct(self, pc):
        """The address the instruction at ``pc`` names, None where its mode is another."""
        op = self.image[pc]
        if OPCODES[op][1] not in _DIRECT:
            return None
        return sum(self.image[(pc + i) & 0xFFFF] << 8 * (i - 1) for i in range(1, length(op)))

    def given(self, pc, axes, loc=None):
        """Whether the inputs ``axes`` of an output of the instruction at ``pc`` are constants,
        or the byte at ``loc`` itself."""
        if axes is None:
            return False
        source = S.values(self.image[pc]).m
        own = source == "imm" or source == "load" and loc is not None and self.direct(pc) == loc
        return all(own if a == "M" else self.before(pc, a) for a in axes)

    def before(self, pc, reg):
        """Whether register or flag ``reg`` is a constant where ``pc`` runs: set from constants
        on the one way there."""
        key = (pc, reg)
        if key not in self.known:
            self.known[key], seen = False, set()
            while pc != self.entry and pc not in seen and len(self.into.get(pc, ())) == 1:
                seen.add(pc)
                (pc,) = self.into[pc]
                if not self.whole(pc):
                    break
                outs = S.values(self.image[pc]).outs
                if reg in outs:
                    self.known[key] = self.given(pc, outs[reg])
                    break
        return self.known[key]

    def stores(self, ran, loc):
        """The instructions of ``ran`` that store ``loc`` by name from constants or itself."""
        return frozenset(
            q
            for q in ran
            if self.direct(q) == loc
            and "S" in S.values(self.image[q]).outs
            and self.whole(q)
            and self.given(q, S.values(self.image[q]).outs["S"], loc)
        )


def constants(need, image, entry, into, variable):
    """The :class:`Constants` of a side's ``need``, None where its chain starts from anything
    but cells, names another varying byte, or some cell has no store from constants."""
    cells = {r.at for r in need.roots}
    if not cells or any(r.kind != "cell" for r in need.roots):
        return None
    code = _Code(image, entry, into, variable)
    named = {code.direct(q) for q in need.path} - cells - {None}
    if not (all(map(code.whole, need.path)) and code.fixed(named)):
        return None
    ran = set(into).union(*into.values())
    stores = {a: code.stores(ran, a) for a in cells}
    if not all(stores.values()):
        return None
    return Constants(stores, np.array(sorted(code.reads), np.int64))


def settled(src, found):
    """The mask of the classes of ``src`` whose call stores every cell of ``found`` before it
    reads it, and only by the stores ``found`` holds."""
    ends = np.asarray(src.ends)
    out = np.ones(ends.size, bool)
    for loc, pcs in found.stores.items():
        hits = np.flatnonzero(src.addr == loc)
        owner = np.searchsorted(ends, hits, side="right")
        store = np.asarray(src.store)[hits].astype(bool)
        mine, first = np.unique(owner, return_index=True)
        good = np.zeros(ends.size, bool)
        good[mine] = store[first]
        good[owner[store & ~np.isin(np.asarray(src.pcs)[hits], sorted(pcs))]] = False
        out &= good
    return out
