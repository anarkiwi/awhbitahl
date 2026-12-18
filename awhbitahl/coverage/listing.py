"""Static 6502 listing for coverage reporting: dejennings' recursive descent from entry points
and the code a run executed, each instruction on its own source line, with a ``.jcov``
sidecar."""

import dataclasses

import dejennings as dj
import numpy as np
from cloudchaymber import masks
from cloudchaymber.vsa.resolve import split_table

from awhbitahl.coverage._core import EXEC, READ, WRITE
from awhbitahl.coverage.plugin import save_sidecar

__all__ = ["Listing", "descended", "facts_oracle", "oracle"]

#: The ``$01`` value every entry is taken with: all RAM, as the coverage CPU sees memory.
ALL_RAM = 0x30
_JSR = 0x20


def oracle(cov):
    """The :class:`dejennings.Oracle` of a coverage map: its executed starts, dynamic edges,
    interrupt and edge targets as entries, and the bytes it read and wrote (per address, keyed
    on no pc)."""
    if cov is None:
        return dj.Oracle()
    flags = cov.flags
    return dj.Oracle(
        executed=frozenset(np.flatnonzero(flags & EXEC).tolist()),
        edges=frozenset(cov.edges),
        accesses={
            (-1, False): frozenset(np.flatnonzero(flags & READ).tolist()),
            (-1, True): frozenset(np.flatnonzero(flags & WRITE).tolist()),
        },
        entries=frozenset(t for _, t in cov.entries) | frozenset(t for _, t in cov.edges),
    )


def facts_oracle(facts):
    """The :class:`dejennings.Oracle` of observed :class:`awhbitahl.trace.Facts`: executed
    starts, edges, fetched opcodes per start, data addresses per ``(pc, store)`` and
    interrupt entries."""
    return dj.Oracle(
        executed=frozenset(facts.starts),
        edges=frozenset(map(tuple, facts.edges)),
        fetches={a: frozenset(v) for a, v in facts.fetches.items()},
        accesses={k: frozenset(v) for k, v in facts.accesses.items()},
        entries=frozenset(facts.entries),
    )


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def descended(mem, entries, cov=None, ranges=(), resolve=False, tables=(), names=None, inside=None):
    """The :class:`dejennings.Listing` :meth:`Listing.disassemble` renders: ``ranges`` the
    image's segments, ``tables`` words as entries and bytes as data extents, every entry taken
    with all RAM, and each executed start overlapping the primary decode a row of its own."""
    m = np.zeros(0x10000, np.uint8)
    src = np.asarray(mem, np.uint8)[:0x10000]
    m[: src.size] = src
    roots = {a & 0xFFFF: "entry" for a in entries}
    extents = []
    for t in tables:
        words, cells = split_table(m, *t)
        roots.update({w: "table" for w in words.tolist() if w not in roots})
        extents += [dj.Extent(lo, lo + n) for lo, n in masks.runs(masks.mask(at=cells))]
    image = m
    if ranges:
        image = dj.Image(mem=m)
        for lo, hi in ranges:
            image.segments.append((lo, hi + 1))
    span = [(0, 0x10000)] if inside is None else [(lo, hi + 1) for lo, hi in inside]
    facts = oracle(cov)
    ports = {a: ALL_RAM for a in roots}
    ports.update({a: ALL_RAM for a in facts.entries})
    lst = dj.descend(
        image,
        roots,
        oracle=facts,
        extents=extents,
        inside=span,
        resolve=resolve,
        ports=ports,
        names=names,
    )
    extra = [dj.Row(pc, lst.insns[pc].size, "insn") for pc in lst.overlaps if pc in facts.executed]
    if not extra:
        return lst
    return dataclasses.replace(lst, rows=tuple(sorted(lst.rows + tuple(extra), key=_order)))


def _order(row):
    return row.pc, row.kind != "insn"


def _transitions(lst, facts):
    """``[[address, flag, from, to]]`` per listed instruction: its listed successors but the
    sides dejennings proves unreachable, else an exit; and an entry arc for each entry,
    callee and start no listed instruction passes to."""
    line_of = {int(a): int(k) for k, a in lst.lines().tolist()}
    targets = {t for i in lst.insns.values() for _, t in i.succ}
    callees = {i.target for i in lst.insns.values() if i.op == _JSR}
    entry = set(lst.entries) | callees | facts.entries | (set(line_of) - targets)
    out = []
    for a, row in sorted(line_of.items()):
        succ = [
            (f, line_of[t])
            for f, t in lst.insns[a].succ
            if t in line_of and (a, t) not in lst.unreachable
        ]
        out += [(a, f, row, -row if to == row else to) for f, to in succ] or [(a, EXEC, row, -row)]
        if a in entry:
            out.append((a, EXEC, -row, row))
    return np.array(out, np.int64).reshape(-1, 4)


class Listing:
    """``source`` text with ``lines`` [[line, address]], static ``arcs`` [[from, to]] and
    ``transitions`` [[address, flag, from, to]] (see ``awhbitahl.coverage.plugin``)."""

    __slots__ = ("source", "lines", "arcs", "transitions", "resolved")

    def __init__(self, source, lines, arcs, transitions, resolved=()):
        self.source = source
        self.lines = np.asarray(lines, np.int64).reshape(-1, 2)
        self.arcs = np.asarray(arcs, np.int64).reshape(-1, 2)
        self.transitions = np.asarray(transitions, np.int64).reshape(-1, 4)
        self.resolved = np.asarray(sorted(resolved), np.int64).reshape(-1, 2)

    def line(self, address):
        """Source line of the instruction starting at ``address`` (``None`` if not code)."""
        hit = self.lines[self.lines[:, 1] == address, 0]
        return int(hit[0]) if hit.size else None

    @classmethod
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def disassemble(
        cls, mem, entries, cov=None, ranges=(), resolve=False, tables=(), names=None, inside=None
    ):
        """The listing :func:`descended` gives from ``entries`` and ``cov`` (arguments in
        docs/coverage.md#reporting); ``resolved`` holds ``[[transfer, target]]`` of the
        computed transfers resolved statically."""
        lst = descended(mem, entries, cov, ranges, resolve, tables, names, inside)
        trans = _transitions(lst, oracle(cov))
        static = {(t, g) for t, gs in lst.resolved.items() for g in gs} - set(lst.facts)
        arcs = np.unique(trans[:, 2:], axis=0)
        return cls(dj.text(lst), lst.lines(), arcs, trans, static)

    def write(self, path):
        """Write the listing to ``path`` and its sidecar to ``path + '.jcov'``."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.source)
        save_sidecar(path, lines=self.lines, arcs=self.arcs, transitions=self.transitions)
