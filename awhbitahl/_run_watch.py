"""Phase-aware bus observations during free runs."""

from collections import defaultdict

import numpy as np
from cloudchaymber.opcodes import addresses
from vagrant_moses import memmap as mm
from vagrant_moses import smc

#: The trace's sentinel when there is no idle loop: an address the run is taken never to decode.
NOWHERE = 0xFFFF
_CHIPS = frozenset(smc.TARGETS) - {"ram"}


def phase_open(phased, t0, cycles):
    """Whether the trace's phase was open at each of ``cycles``, given the ``(cycle, open)``
    marks ``phased`` of a run from ``t0``."""
    marks = np.array([c for c, _ in phased] or [t0], np.int64)
    opened = np.array([o for _, o in phased] or [False], bool)
    at = np.searchsorted(marks, cycles, "right") - 1
    return (at >= 0) & opened[np.maximum(at, 0)]


class Watched:
    """Non-dummy I/O accesses and cartridge reads, observed on the CPU bus."""

    def __init__(self, m, phased=(), sentinel=NOWHERE):
        self.m, self.t0, self.hits = m, m.cycle, []
        self.ids = [m.watchpoint(mm.IO_BASE, mm.IO_LAST, "rw", dummy=False)]
        self.phased = phased
        self.reads = defaultdict(set)
        self.mappings = None
        self.sentinel = sentinel
        self.previous = None
        self.bank_edges = set()
        self.bank_fetches = defaultdict(set)
        self.bank_accesses = defaultdict(set)
        if m.cart_state() is not None:
            for lo, hi in ((0x8000, 0xBFFF), (0xE000, 0xFFFF)):
                self.ids.append(m.watchpoint(lo, hi, "r", dummy=False))
            self.mappings = defaultdict(set)
            self.table = np.frombuffer(smc.trace_table(), "<u2").tolist()
            m.set_decode_hook(self.decode)

    def decode(self, m):
        """Pair each instruction with the mapping before its first bus access."""
        if self.mappings is None or not self.phased or not self.phased[-1][1]:
            return
        cpu = m.mpu
        pc = cpu.pc
        if pc == self.sentinel:
            self.previous = None
            return
        state = m.cart_state()
        port = (m.port_data | ~m.port_dir) & 7
        mapping = (
            port
            | (not state["exrom"]) << 3
            | (not state["game"]) << 4
            | state["ram"] << 5
            | 64
            | state["bank"] << 7
        )
        self.mappings[pc].add(mapping)
        if self.previous is not None:
            previous, bank, cycle, phase = self.previous
            if phase == len(self.phased) and cycle != m.cycle:
                self.bank_edges.add((previous, bank, pc, mapping))
        self.previous = pc, mapping, m.cycle, len(self.phased)
        op = m[pc]
        self.bank_fetches[pc, mapping].add(op)
        flags = self.table[op]
        if flags & 0x30:
            for addr in addresses(m, pc, cpu.x, cpu.y, cpu.sp, cpu.a)["data"]:
                if flags & 0x10:
                    self.bank_accesses[pc, False, mapping].add(addr)
                if flags & 0x20:
                    self.bank_accesses[pc, True, mapping].add(addr)

    def take(self, stop):
        """Keep data reads from mapped cartridge windows and I/O accesses."""
        if stop is None or stop.reason != "watch" or stop.unit is not None:
            return
        if stop.chip in _CHIPS:
            self.hits.append((stop.pc, stop.addr, stop.write, stop.cycle, stop.value))
        elif stop.bank is not None and not stop.write and self.phased and self.phased[-1][1]:
            self.reads[stop.pc, stop.bank].add(stop.addr)

    def close(self):
        """Take the hits still waiting and clear the watchpoint."""
        for _ in range(self.m.pending_hits()):
            self.m.run(self.m.cycle + 1)
            self.m.stop = False
            self.take(self.m.last_stop)
        for watch in self.ids:
            self.m.clear_watchpoint(watch)
        if self.mappings is not None:
            self.m.set_decode_hook(None)

    def beams(self, host):
        """``{(pc, addr, kind): [[line, line cycle], ...]}``, ``kind`` ``"read"`` or ``"write"``,
        for the accesses made while the trace's phase was open (as the :class:`_Host` ran)."""
        pc, addr, write, cycle, _ = np.array(self.hits, np.int64).reshape(-1, 5).T
        live = phase_open(host.phased, self.t0, cycle)
        _, line, cyc = self.m.beam(cycle[live])
        out = defaultdict(set)
        rows = zip(pc[live], addr[live], write[live], np.asarray(line), np.asarray(cyc))
        for p, a, w, ln, cy in rows:
            out[(int(p), int(a), "write" if w else "read")].add((int(ln), int(cy)))
        return {k: sorted(map(list, v)) for k, v in sorted(out.items())}
