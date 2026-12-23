"""Phase-aware bus observations during free runs."""

from bisect import bisect_right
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
    if not cycles.size:
        return np.zeros(0, bool)
    first = max(0, bisect_right(phased, (int(np.min(cycles)), True)) - 1)
    window = phased[first:]
    marks = np.array([c for c, _ in window] or [t0], np.int64)
    opened = np.array([o for _, o in window] or [False], bool)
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
        self.changes = []
        self.vectors = []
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
        if not self.changes or self.changes[-1][1] != mapping:
            self.changes.append((m.cycle, mapping))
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
        if stop.addr in (mm.CPU_NMI_VECTOR + 1, mm.CPU_IRQ_VECTOR + 1) and self.previous:
            # Vector read hits arrive at the handler's decode, after any freezer remapping.
            self.vectors.append((stop.cycle, *self.previous[:2]))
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

    def handlers(self, cycles):
        """First decoded handler after each interrupt entry bus event."""
        table = np.array(self.vectors, np.int64).reshape(-1, 3)
        idx = np.searchsorted(table[:, 0], cycles)
        return np.vstack((table[:, 1:], [-1, -1]))[idx].T

    def beams(self, host):
        """``{(pc, addr, kind): [[line, line cycle], ...]}``, ``kind`` ``"read"`` or ``"write"``,
        for the accesses made while the trace's phase was open (as the :class:`_Host` ran)."""
        pc, addr, write, cycle, _ = np.array(self.hits, np.int64).reshape(-1, 5).T
        live = phase_open(host.phased, self.t0, cycle)
        _, line, cyc = self.m.beam(cycle[live])
        out, banked = defaultdict(set), defaultdict(set)
        banks = np.full(live.sum(), -1)
        if self.changes:
            at, mappings = np.asarray(self.changes).T
            idx = np.searchsorted(at, cycle[live], "right") - 1
            banks[idx >= 0] = mappings[idx[idx >= 0]]
        rows = zip(pc[live], addr[live], write[live], np.asarray(line), np.asarray(cyc), banks)
        for p, a, w, ln, cy, bank in rows:
            key = int(p), int(a), "write" if w else "read"
            point = int(ln), int(cy)
            out[key].add(point)
            if bank >= 0:
                banked[(*key, int(bank))].add(point)
        return beam_sets(out, banked)


def beam_sets(out, banked):
    """Sorted beam positions, both aggregated and grouped by mapping."""
    return tuple(
        {k: sorted(map(list, v)) for k, v in sorted(rows.items())} for rows in (out, banked)
    )


def listen(m, host, bus, history, accesses):
    """Record SID writes and stream optional instruction and bus batches until the next fork."""
    window = (mm.SID_BASE, mm.SID_LAST + 1)
    rec = smc.Recorder(m, bytes(m.ram), banked=True)
    tr = smc.Tracer(rec, smc.trace_table(), NOWHERE, window, facts=False)
    rec.begin()
    tr.phase(smc.Tracer.CALL, m.mpu.sp)
    if bus is None and history is None and accesses is None:
        return rec, tr

    host.step = mm.video(m.ntsc).cycles_per_frame
    watch = rec.bus_watch(0, 65535, host.step + 2)

    def drain():
        log, dropped = rec.writes(watch)
        if dropped:
            raise RuntimeError("incomplete stage bus trace")
        if bus is not None:
            bus(m, log)
        if history is not None or accesses is not None:
            rows = m.history_array(take=True)
            if history is not None:
                history(m, rows, log)
            if accesses is not None:
                transfers, lost = m.access_array()
                if lost:
                    raise RuntimeError("incomplete CPU access trace")
                accesses(m, rows, transfers, log)

    host.tick = drain
    return rec, tr
