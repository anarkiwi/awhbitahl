"""Copy provenance of a free run (docs/trace.md, *Copies*): the C64 CPU's stores to RAM of a
byte loaded unchanged from memory, from vagrant-moses' copy recorder, kept as the distinct
``(dst, src, under_io)`` pairs and given as runs ``[dst, src, length, under_io]``."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

__all__ = ["LIMIT", "MEMORY", "Recorder", "aggregate", "pairs", "runs", "union"]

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


def aggregate(sites):
    """Runs across all store sites."""
    return runs(pairs([row for rows in sites.values() for row in rows]))


class Recorder:
    """The copies the C64 CPU of the native machine ``m`` makes from now, at cycles ``live``
    (a mask of a cycle array) accepts; :meth:`take` keeps the log so far, often enough that
    fewer than ``limit`` copies wait."""

    def __init__(self, m, live=None, limit=LIMIT, *, loaders=(), ports=None):
        self.loaders, self.pending = loaders, []
        m.copies_arm(limit)
        self.m, self.live, self.ports = m, live, ports
        self.sites = defaultdict(set)

    def take(self):
        """Keep the distinct pairs of the copies logged since the last take."""
        rows = [c for c in self.m.copies(take=True) if c.chip == "ram" and c.src_chip in MEMORY]
        if not rows:
            return
        cycles = np.fromiter((c.cycle for c in rows), np.int64)
        keep = np.ones(len(rows), bool) if self.live is None else self.live(cycles)
        ports = np.zeros(len(rows), np.int64) if self.ports is None else self.ports(cycles)
        for i in np.flatnonzero(keep):
            c = rows[i]
            site = c.pc, c.dst_mapping or int(ports[i])
            key = c.dst << 17 | c.src << 1 | int(c.under_io)
            if (c.pc, c.src) in self.loaders:
                self.pending.append((c.cycle, site, key))
            else:
                self.sites[site].add(key)

    def by_site(self):
        """Copy runs by (store PC, mapping) after closing the recorder."""
        return {site: runs(list(keys)) for site, keys in self.sites.items()}

    def close(self, in_rom=None):
        """``(runs, dropped)``: the runs of every pair kept and the copies the log dropped;
        ``in_rom(cycles)`` identifies mapped ROM stores at loader sites. The recorder is disarmed.
        """
        self.take()
        dropped = int(self.m.copies_dropped())
        self.m.copies_disarm()
        if self.pending:
            cycles = np.fromiter((c for c, _, _ in self.pending), np.int64)
            keep = np.ones(len(cycles), bool) if in_rom is None else ~in_rom(cycles)
            for i in np.flatnonzero(keep):
                _, site, key = self.pending[i]
                self.sites[site].add(key)
        return runs(list(set().union(*self.sites.values()))), dropped
