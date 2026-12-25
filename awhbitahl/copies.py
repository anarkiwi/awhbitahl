"""Copy provenance of a free run (docs/trace.md, *Copies*): the C64 CPU's stores to RAM of a
byte loaded unchanged from memory, from vagrant-moses' copy recorder, kept as the distinct
``(dst, src, under_io)`` pairs and given as runs ``[dst, src, length, under_io]``."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from vagrant_moses import memmap as mm

__all__ = ["LIMIT", "MEMORY", "Recorder", "aggregate", "pairs", "runs", "union"]

#: The copies vagrant-moses keeps between two takes.
LIMIT = 1 << 16
#: What a copy's load may reach: RAM, a ROM or a cartridge window, not an I/O chip or the port.
MEMORY = frozenset(("ram", "basic", "kernal", "chargen", "roml", "romh"))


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
        self.m, self.live, self.loaders, self.mapping = m, live, loaders, mapping
        self.sites, self.carts = defaultdict(set), defaultdict(set)

    def take(self):
        """Keep the distinct pairs of the copies logged since the last take."""
        rows = [c for c in self.m.copies(take=True) if c.chip == "ram" and c.src_chip in MEMORY]
        if not rows:
            return
        cycles = np.fromiter((c.cycle for c in rows), np.int64)
        keep = np.ones(len(rows), bool) if self.live is None else self.live(cycles)
        banks = np.zeros(len(rows), np.int64) if self.mapping is None else self.mapping(cycles)
        for c, bank in zip((rows[i] for i in np.flatnonzero(keep)), banks[keep].tolist()):
            if bank & mm.HIRAM and (c.pc, c.src) in self.loaders:
                continue
            key = c.dst << 17 | c.src << 1 | int(c.under_io)
            self.sites[c.pc, bank].add(key)
            if c.src_bank is not None:
                self.carts[c.pc, c.src_bank].add(key)

    def close(self):
        """The :class:`~awhbitahl.trace.Facts` fields of the copies kept, the recorder then
        disarmed."""
        self.take()
        dropped = int(self.m.copies_dropped())
        self.m.copies_disarm()
        return {
            "copies": runs(list(set().union(*self.sites.values()))),
            "copy_pcs": {site: runs(list(keys)) for site, keys in self.sites.items()},
            "cart_copies": {site: runs(list(keys)) for site, keys in self.carts.items()},
            "copies_dropped": dropped,
        }
