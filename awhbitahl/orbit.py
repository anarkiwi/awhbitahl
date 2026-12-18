"""The orbit of an entry called with no input (the lifter brief's periodic-entry invariant): from a
state the host leaves, repeated calls are a deterministic map on memory, so the states up to
the first repeat (by digest) are every state the calls reach, and the addresses each
instruction's data accesses take over them are exact."""

import numpy as np
from cloudchaymber import masks
from cloudchaymber.isa import OPCODES
from jennings.memory import NativeMemory

from awhbitahl.native import Remap, mpu_of


def sources(site):
    """Per address, what a data access by overrun ``site``'s instruction there reads (as
    ``info["overruns"]`` gives it): -1 the address itself, -2 0."""
    out = np.full(0x10000, -1, np.int64)
    out[site["addr"][0] : site["addr"][1] + 1] = -2
    for lo, hi in site["ok"]:
        out[lo : hi + 1] = -1
    return out


def orbit(image, pc, volatile, limit, sites=(), max_cycles=10_000_000):
    """``(frames, {(pc, store): sorted addresses}, {pc: sorted successors})`` of calls of
    ``pc`` from ``image`` up to the first entry state seen before, under the overrun ``sites``
    (a load outside one's object reads what :func:`sources` gives, a store there writes
    nothing): the addresses each instruction's data accesses take and the instructions each
    one is followed by; None where :func:`walk` does not close."""
    how, *got = walk(image, pc, volatile, limit, sites, max_cycles)
    return tuple(got) if how == "closed" else None


def walk(image, pc, volatile, limit, sites=(), max_cycles=10_000_000):
    """``(how, frames, accesses, successors)`` of the calls of :func:`orbit` up to its first
    repeated state (``how`` ``"closed"``), ``limit`` calls (``"open"``) or the first call that
    reads a ``volatile`` address (``"volatile"``), jams (``"jam"``), leaves its frame other
    than by its own ``RTS`` (``"left"``) or does not return within ``max_cycles``
    (``"cycles"``), that call included: one native run
    (:meth:`~awhbitahl.native.MPU.orbit`)."""
    vol = masks.mask(volatile)
    return _walk(image, pc, vol, limit, _remap(sites, vol), max_cycles)


def _walk(image, pc, vol, limit, remap, max_cycles):
    """:func:`walk` under the volatile mask ``vol`` and ``remap``, its state all of memory
    outside ``vol``."""
    mpu = mpu_of(NativeMemory(bytes(image)))
    how, frames, got, edges = mpu.orbit(
        pc, 0, max_cycles, limit, _spans(~vol), _spans(vol), remap, None
    )
    got, edges = np.asarray(got, np.int64), np.asarray(edges, np.int64)
    out, succ = {}, {}
    for key, at in zip(*_groups(got >> 16)):
        out[(int(key) >> 1, bool(key & 1))] = (got[at] & 0xFFFF).tolist()
    for p, at in zip(*_groups(edges >> 16)):
        succ[int(p)] = (edges[at] & 0xFFFF).tolist()
    return how, frames, out, succ


def _spans(mask):
    """The runs of ``mask`` as ``range`` objects."""
    return [range(lo, lo + n) for lo, n in masks.runs(mask)]


def _groups(keys):
    """``(distinct keys, [slice of each])`` of sorted ``keys``."""
    start = np.flatnonzero(np.diff(keys, prepend=-1))
    ends = np.append(start[1:], len(keys))
    return keys[start], [slice(a, b) for a, b in zip(start, ends)]


def _remap(sites, vol):
    """The :class:`~awhbitahl.native.Remap` of the overrun ``sites``' rule (a volatile
    address read as it is, the pointer bytes of an indirect instruction too); None for none."""
    at = _tables(sites, vol)
    if not at:
        return None
    return Remap(at, [o for o, (_, mode) in OPCODES.items() if mode in ("indx", "indy")])


def _tables(sites, vol):
    """``{pc: int32 per address}`` of the overrun ``sites`` that redirect some access (as
    :func:`sources`, a ``vol`` address read as it is)."""
    at = {s["pc"]: sources(s) for s in sites}
    for t in at.values():
        t[vol] = -1
    return {p: t.astype(np.int32) for p, t in at.items() if (t != -1).any()}
