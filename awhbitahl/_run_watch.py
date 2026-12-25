"""Phase-aware observations of a free run, folded in numpy from the machine's native
instruction and access rings."""

from bisect import bisect_right

import numpy as np
from vagrant_moses import memmap as mm
from vagrant_moses import smc
from vagrant_moses.machine import ACCESS_CHIPS

#: The trace's sentinel when there is no idle loop: an address the run is taken never to decode.
NOWHERE = 0xFFFF
_DEVICES = np.isin(ACCESS_CHIPS, sorted({*smc.TARGETS} - {"ram"}))
_CART = np.isin(ACCESS_CHIPS, ("roml", "romh"))
_SID = ACCESS_CHIPS.index("sid")
_TABLE = np.frombuffer(smc.trace_table(), "<u2")
_READS, _STORES = _TABLE & 0x10 != 0, _TABLE & 0x20 != 0
#: The pointer bytes each opcode reads before its data: two in the forms ``(zp,X)``, ``(zp),Y``.
_POINTER = 2 * np.isin(_TABLE & 0x0F, (7, 8))
#: Every entry's vector read has a multiple of this as its ``op``: 0 for ``BRK``, else 256.
_ENTRY = 256
#: The slots of a :class:`Rows` cache, as a power of two, and Knuth's multiplicative hash.
_SLOTS, _HASH = 16, np.uint64(0x9E3779B97F4A7C15)


def phases(phased, cycles):
    """``(index, open)`` of the trace's phase at each of ``cycles``, given the ``(cycle, open)``
    marks ``phased`` of a run, closed before the first."""
    if not cycles.size or not phased:
        return np.full(cycles.size, -1), np.zeros(cycles.size, bool)
    first = max(0, bisect_right(phased, (int(np.min(cycles)), True)) - 1)
    marks, opened = np.array(phased[first:], np.int64).T
    at = np.searchsorted(marks, cycles, "right") - 1
    return at + first, (at >= 0) & (opened[at] != 0)


class Rows:
    """The distinct rows of unsigned columns ``widths`` bits wide, at most 64 bits together.
    A direct-mapped cache of packed rows drops most repeats before they are sorted."""

    def __init__(self, *widths):
        self.widths, self.kept, self.new, self.waiting = widths, np.zeros(0, np.uint64), [], 0
        self.cache = np.zeros(1 << _SLOTS, np.uint64)
        self.cache[0] = 1  # Row 0 is slot 0's and row 1 is not: no slot holds a row not added.

    def add(self, *columns):
        """Keep the rows of ``columns``, one array per width."""
        key = np.zeros(len(columns[0]), np.uint64)
        for width, column in zip(self.widths, columns, strict=True):
            key = key << np.uint64(width) | np.asarray(column).astype(np.uint64)
        slot = key * _HASH >> np.uint64(64 - _SLOTS)
        key = key[self.cache[slot] != key]
        self.cache[key * _HASH >> np.uint64(64 - _SLOTS)] = key
        self.new.append(np.unique(key))
        self.waiting += self.new[-1].size
        if self.waiting > self.kept.size:
            self._merge()

    def _merge(self):
        self.kept = np.unique(np.concatenate([self.kept, *self.new]))
        self.new, self.waiting = [], 0

    def columns(self):
        """The rows, ascending, as one integer array per column."""
        self._merge()
        out, key = [], self.kept
        for width in reversed(self.widths):
            out.append((key & np.uint64((1 << width) - 1)).astype(np.int64))
            key = key >> np.uint64(width)
        return out[::-1]

    def without(self, k):
        """The distinct rows less column ``k``."""
        out = Rows(*self.widths[:k], *self.widths[k + 1 :])
        columns = self.columns()
        out.add(*columns[:k], *columns[k + 1 :])
        return out

    def grouped(self, decode=np.ndarray.tolist):
        """``[(key, values), ...]``, ascending: the last column, through ``decode``, listed by
        the tuple of the columns before it."""
        *keys, value = self.columns()
        if not value.size:
            return []
        new = np.flatnonzero(np.any([np.diff(k) != 0 for k in keys], axis=0)) + 1
        first = np.r_[0, new]
        names = zip(*(k[first].tolist() for k in keys))
        value, ends = decode(value), [*new.tolist(), value.size]
        return [(k, value[lo:hi]) for k, lo, hi in zip(names, first.tolist(), ends)]


class Watched:
    """What the instructions of the trace's open phases fetched and accessed under each
    mapping, their transfers, I/O beams, cartridge reads and interrupt entries, and the last
    value written to each SID register. :meth:`take` folds the rings of ``m``, to be called at
    most ``cycles`` cycles apart."""

    # pylint: disable=too-many-instance-attributes

    def __init__(self, m, phased, sentinel, cycles):
        if m.history_armed or m.access_armed:
            raise ValueError("observation needs a machine with its instruction rings unarmed")
        self.m, self.phased, self.sentinel, self.t0 = m, phased, sentinel, m.cycle
        self.per = mm.video(m.ntsc).cycles_per_line
        self.edges = Rows(16, 16, 16, 16)
        self.fetches = Rows(16, 16, 8)
        self.accesses = Rows(16, 1, 16, 16)
        self.cart_reads = Rows(16, 9, 16)
        self.io = Rows(16, 16, 1, 16, 15)
        self.sid = np.zeros(mm.SID_STRIDE, np.uint8)
        self.entered = []
        m.history_arm(cycles + 2)
        m.access_arm(cycles + 2)
        self.rows, self.held = m.history_array(), m.access_array()[0]

    def take(self, last=False):
        """Fold the instructions run since the last take, the latest one's accesses only when
        it is the ``last``."""
        rows = np.concatenate([self.rows[-1:], self.m.history_array(take=True)])
        bus, lost = self.m.access_array()
        if lost:
            raise RuntimeError("incomplete CPU access trace")
        self.rows, bus = rows, np.concatenate([self.held, bus])
        if not rows.size:
            self.held = bus
            return
        cycle, pc, mapping = rows["cycle"].astype(np.int64), rows["pc"], rows["mapping"]
        index, live = phases(self.phased, cycle)
        live &= pc != self.sentinel
        self.fetches.add(pc[live], mapping[live], rows["bytes"][live, 0])
        on = np.flatnonzero(live[:-1] & live[1:] & (index[:-1] == index[1:]))
        self.edges.add(pc[on], mapping[on], pc[on + 1], mapping[on + 1])
        done = np.full(bus.size, True) if last else bus["start"] < cycle[-1]
        self.held, bus = bus[~done], bus[done & ~bus["dummy"]]
        self._entered(bus, cycle, pc, mapping)
        at = np.searchsorted(cycle, bus["start"])
        ran = (bus["op"] < 256) & (at < cycle.size)
        ran[ran] = live[at[ran]] & (cycle[at[ran]] == bus["start"][ran])
        self._bus(bus[ran], mapping[at[ran]])
        sid = bus[(bus["chip"] == _SID) & bus["write"]]
        self.sid[(sid["addr"] - mm.SID_BASE) % mm.SID_STRIDE] = sid["value"]

    def _entered(self, bus, cycle, pc, mapping):
        """Keep the first instruction after each interrupt vector read."""
        vector = (bus["addr"] == mm.CPU_NMI_VECTOR) | (bus["addr"] == mm.CPU_IRQ_VECTOR)
        vector &= (bus["op"] % _ENTRY == 0) & ~bus["write"]
        at = np.searchsorted(cycle, bus["cycle"][vector])
        at = at[at < cycle.size]
        self.entered.append(np.stack([cycle[at], pc[at], mapping[at]], 1))

    def _bus(self, bus, bank):
        """Fold the accesses ``bus`` of instructions fetched under the mappings ``bank``."""
        pc, op, addr, write, chip = (bus[k] for k in ("pc", "op", "addr", "write", "chip"))
        data = write & _STORES[op]
        reads = np.flatnonzero(~write)
        start = bus["start"][reads]
        nth = np.arange(reads.size) - np.searchsorted(start, start)
        data[reads] = _READS[op[reads]] & (nth == _POINTER[op[reads]])
        self.accesses.add(pc[data], write[data], bank[data], addr[data])
        cart = _CART[chip] & ~write
        self.cart_reads.add(pc[cart], bus["mapping"][cart] >> 7, addr[cart])
        io = _DEVICES[chip] & (addr >= mm.IO_BASE) & (addr <= mm.IO_LAST)
        self.io.add(pc[io], addr[io], write[io], bank[io], self._beam(bus["cycle"][io]))

    def _beam(self, cycles):
        _, line, cyc = self.m.beam(cycles)
        return np.asarray(line, np.int64) * self.per + np.asarray(cyc)

    def _beams(self, rows):
        return rows.grouped(lambda v: np.stack(np.divmod(v, self.per), 1).tolist())

    def mapping(self, cycles):
        """The mapping each instruction of the last take fetched at one of ``cycles`` ran in."""
        return self.rows["mapping"][np.searchsorted(self.rows["cycle"], cycles)].astype(np.int64)

    def close(self):
        """Fold what is left and disarm the rings."""
        self.take(last=True)
        self.m.history_disarm()
        self.m.access_disarm()

    def entry_beams(self, handlers):
        """The beam position each of ``handlers`` was entered at, by handler and by handler and
        mapping, from the machine's entry events in the open phases."""
        events = [c for c, name in self.m.events if c >= self.t0 and name.endswith("_entry")]
        events = np.array(events, np.int64)
        cycle, pc, mapping = np.concatenate([np.zeros((0, 3), np.int64), *self.entered]).T
        at = np.searchsorted(cycle, events)
        keep = phases(self.phased, events)[1] & (at < cycle.size)
        keep[keep] = np.isin(pc[at[keep]], list(handlers))
        rows, at = Rows(16, 16, 15), at[keep]
        rows.add(pc[at], mapping[at], self._beam(events[keep]))
        return {pc: v for (pc,), v in self._beams(rows.without(1))}, dict(self._beams(rows))

    def facts(self, handlers):
        """The :class:`~awhbitahl.trace.Facts` fields observed, given the interrupt
        ``handlers`` entered."""
        kinds = "read", "write"
        entry, bank_entry = self.entry_beams(handlers)
        return {
            "bank_edges": list(zip(*(c.tolist() for c in self.edges.columns()))),
            "bank_fetches": dict(self.fetches.grouped()),
            "bank_accesses": {(p, bool(w), b): v for (p, w, b), v in self.accesses.grouped()},
            "cart_reads": dict(self.cart_reads.grouped()),
            "io_beams": {(p, a, kinds[w]): v for (p, a, w), v in self._beams(self.io.without(3))},
            "bank_io_beams": {(p, a, kinds[w], b): v for (p, a, w, b), v in self._beams(self.io)},
            "entry_beams": entry,
            "bank_entry_beams": bank_entry,
        }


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
