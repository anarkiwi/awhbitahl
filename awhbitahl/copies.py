"""Copy provenance of a free run (docs/trace.md, *Copies*): the C64 CPU's stores to RAM of a
byte loaded unchanged from memory, from vagrant-moses' copy recorder, kept as the distinct
``(dst, src, under_io)`` pairs and given as runs ``[dst, src, length, under_io]``."""

from __future__ import annotations

import numpy as np

__all__ = ["LIMIT", "MEMORY", "Recorder", "pairs", "runs", "union"]

#: The copies vagrant-moses keeps between two takes.
LIMIT = 1 << 16
#: What a copy's load may reach: RAM or a ROM, not an I/O chip or the port.
MEMORY = frozenset(("ram", "basic", "kernal", "chargen"))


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


class Recorder:
    """The copies the C64 CPU of the native machine ``m`` makes from now, at cycles ``live``
    (a mask of a cycle array) accepts; :meth:`take` keeps the log so far, often enough that
    fewer than ``limit`` copies wait."""

    def __init__(self, m, live=None, limit=LIMIT, *, loaders=()):
        self.loaders, self.pending = loaders, []
        m.copies_arm(limit)
        self.m, self.live, self.keys = m, live, np.zeros(0, np.int64)

    def take(self):
        """Keep the distinct pairs of the copies logged since the last take."""
        rows = [
            (c.cycle, c.dst, c.src, c.under_io, (c.pc, c.src) in self.loaders)
            for c in self.m.copies(take=True)
            if c.chip == "ram" and c.src_chip in MEMORY
        ]
        cycle, dst, src, under, loader = np.array(rows, np.int64).reshape(-1, 5).T
        keep = np.ones(len(cycle), bool) if self.live is None else self.live(cycle)
        keys = _keys(dst, src, under)
        candidate = keep & (loader != 0)
        if candidate.any():
            self.pending.append((cycle[candidate], keys[candidate]))
        self.keys = np.union1d(self.keys, keys[keep & ~candidate])

    def close(self, in_rom=None):
        """``(runs, dropped)``: the runs of every pair kept and the copies the log dropped;
        ``in_rom(cycles)`` identifies mapped ROM stores at loader sites. The recorder is disarmed.
        """
        self.take()
        dropped = int(self.m.copies_dropped())
        self.m.copies_disarm()
        if self.pending:
            cycles, keys = map(np.concatenate, zip(*self.pending))
            self.keys = np.union1d(self.keys, keys if in_rom is None else keys[~in_rom(cycles)])
        return runs(self.keys), dropped
