"""Copy provenance of a free run (docs/trace.md, *Copies*): the C64 CPU's stores to RAM of a
byte loaded unchanged from memory, from vagrant-moses' copy recorder, kept as the distinct
``(dst, src, under_io)`` pairs and given as runs ``[dst, src, length, under_io]``."""

from __future__ import annotations

import numpy as np
from vagrant_moses import memmap as mm
from vagrant_moses.cartridge import mapping as cartridge_of
from vagrant_moses.machine import Copy

from awhbitahl._native import Copies  # pylint: disable=no-name-in-module

__all__ = ["LIMIT", "MEMORY", "Recorder", "aggregate", "pairs", "runs", "union"]

#: The copies vagrant-moses keeps between two takes.
LIMIT = 1 << 16
#: What a copy's load may reach: RAM, a ROM or a cartridge window, not an I/O chip or the port.
MEMORY = frozenset(("ram", "basic", "kernal", "chargen", "roml", "romh"))
_CART = ("roml", "romh")


def _keys(dst, src, under):
    """Each pair's key ``dst << 17 | src << 1 | under_io``."""
    dst, src, under = (np.asarray(v, np.int64) for v in (dst, src, under))
    return dst << 17 | src << 1 | (under != 0)


def runs(keys):
    """``[[dst, src, length, under_io], ...]``, sorted: the pair ``keys`` merged into runs
    whose ``dst`` and ``src`` step by one together, ``under_io`` the same throughout."""
    k = np.unique(np.asarray(keys, np.int64))
    if not k.size:
        return []
    dst, src, under = k >> 17, k >> 1 & 0xFFFF, k & 1
    order = np.lexsort((dst, under, src - dst))
    dst, src, under = dst[order], src[order], under[order]
    new = np.r_[True, (np.diff(dst) != 1) | (np.diff(src) != 1) | (np.diff(under) != 0)]
    first = np.flatnonzero(new)
    length = np.diff(np.r_[first, len(dst)])
    rows = zip(dst[first].tolist(), src[first].tolist(), length.tolist(), under[first].tolist())
    return sorted([d, s, n, bool(u)] for d, s, n, u in rows)


def pairs(copies):
    """The pair keys of the runs ``copies`` (:func:`runs`' inverse)."""
    rows = np.array([[int(v) for v in r] for r in copies], np.int64).reshape(-1, 4)
    length = rows[:, 2]
    step = np.arange(int(length.sum())) - np.repeat(np.cumsum(length) - length, length)
    at = np.repeat(np.arange(len(rows)), length)
    return _keys(rows[at, 0] + step, rows[at, 1] + step, rows[at, 3])


def union(a, b):
    """The runs of every pair in either of the runs ``a`` and ``b``."""
    return runs(np.concatenate([pairs(a), pairs(b)]))


def aggregate(sites):
    """Runs across all store sites."""
    return runs(pairs([row for rows in sites.values() for row in rows]))


class Recorder:
    """The copies the C64 CPU of the native machine ``m`` makes from now, at cycles ``live``
    (a mask of a cycle array) accepts, but those at ``loaders``, ``(pc, src)`` pairs, while the
    KERNAL is mapped. ``mapping`` gives the mapping of the instruction fetched at each of an
    array of cycles. :meth:`take` keeps the log so far, often enough that fewer than ``limit``
    copies wait."""

    def __init__(self, m, live=None, limit=LIMIT, *, loaders=(), mapping=None):
        m.copies_arm(limit)
        self.m, self.live, self.mapping = m, live, mapping
        self.fold = Copies(Copy._fields, sorted(MEMORY), _CART, sorted(loaders), mm.HIRAM)

    def take(self):
        """Keep the distinct pairs of the copies logged since the last take."""
        cycles = np.frombuffer(self.fold.read(self.m.copies(take=True)), "<i8")
        if not cycles.size:
            return
        mapping = np.zeros(cycles.size, np.int64) if self.mapping is None else self.mapping(cycles)
        if self.live is not None:
            mapping = np.where(self.live(cycles), mapping, -1)
        self.fold.keep(mapping)

    def close(self):
        """The :class:`~awhbitahl.trace.Facts` fields of the copies kept, the recorder then
        disarmed."""
        self.take()
        dropped = int(self.m.copies_dropped())
        self.m.copies_disarm()
        sites, loads = ([(k, np.frombuffer(v, "<i8")) for k, v in g] for g in self.fold.pairs())
        carts = {}
        for (pc, mapping), keys in loads:
            state = cartridge_of(mapping)
            if state is not None:
                carts.setdefault((pc, state.bank), []).append(keys)
        return {
            "copies": runs(np.concatenate([_keys([], [], []), *(keys for _, keys in sites)])),
            "copy_pcs": {site: runs(keys) for site, keys in sites},
            "cart_copies": {site: runs(np.concatenate(keys)) for site, keys in carts.items()},
            "copies_dropped": dropped,
        }
