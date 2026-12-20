"""Observed facts of a program running free on vagrant-moses' C64 with ROMs and interrupts,
from one native trace pass (docs/trace.md, *Free-running*); run states at cut points, stages,
value search over states and the last writers of a range."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import NamedTuple, Optional

import numpy as np
from cloudchaymber.opcodes import addresses
from tqdm import tqdm
from vagrant_moses import kernal
from vagrant_moses import memmap as mm
from vagrant_moses import roms as vroms
from vagrant_moses import smc, vsf
from vagrant_moses.machine import Machine
from vagrant_moses.program import Program

from ._run_host import Host as _Host
from ._run_host import buttons as _buttons
from ._run_host import frame_cycles
from .copies import Recorder as _Copies
from .cuts import Cut, cut
from .peripherals import (
    RunState,
    drive_facts,
    last_writes,
    lift,
    prepare,
    snapshot,
    trace_drives,
    u8,
)
from .trace import Facts

__all__ = [
    "BOOT_CYCLES",
    "Call",
    "Cut",
    "RunState",
    "Stage",
    "WhoWrites",
    "boot",
    "cut",
    "frame_cycles",
    "mask",
    "observe",
    "play",
    "real_roms",
    "resume",
    "run",
    "snapshot",
    "stages",
    "states",
    "where",
    "who_writes",
]

#: The cycles a cold start may take to reach ``vagrant_moses.kernal.READY``.
BOOT_CYCLES = 5_000_000
#: The trace's sentinel when there is no idle loop: an address the run is taken never to decode.
NOWHERE = 0xFFFF
#: The I/O window the trace logs.
WINDOW = (mm.IO_BASE, mm.IO_LAST + 1)
#: The port and hardware vector bytes whose writes place an interrupt entry's handler.
_PLACES = ((0, 1), (mm.CPU_NMI_VECTOR, 0xFFFF))
_ROMS = ("basic", "chargen", "kernal")
_BASES = {mm.BASIC: mm.BASIC_BASE, mm.KERNAL: mm.KERNAL_BASE, mm.CHARGEN: mm.CHARGEN_BASE}
_LOG = 1 << 16
_CHIPS = frozenset(smc.TARGETS) - {"ram"}


class Call(NamedTuple):
    """A call the host makes from the idle loop: ``pc`` with ``a``, ``$01`` set to ``port``
    (None: as it is) and the interrupt flag set (``sei``) or as it is."""

    pc: int
    a: int = 0
    port: Optional[int] = None
    sei: bool = False


def real_roms():
    """The real BASIC, CHARGEN and KERNAL by base (``vagrant_moses.roms.load_roms``).

    Raises:
      vagrant_moses.roms.RomFetchError: a ROM is unavailable.
    """
    return vroms.load_roms(_ROMS)


def _cartridge_reset(m, cartridge):
    m.attach_cartridge(cartridge)
    vector = mm.CPU_RESET_VECTOR
    entry = m[vector] | m[vector + 1] << 8
    m.reset(entry)
    m.mpu.pc = entry
    return m


def boot(roms, ntsc=False, cartridge=None):
    """A vagrant-moses ``Machine`` with ``roms``, reset through the KERNAL's reset vector and
    run by a driver program until it idles at ``vagrant_moses.kernal.READY``. With a cartridge,
    return at reset so the caller sees the complete autostart sequence.

    Raises:
      RuntimeError: the KERNAL does not reach ``READY`` within :data:`BOOT_CYCLES`.
    """
    m = Machine(ntsc=ntsc, roms=roms)
    if cartridge is not None:
        return _cartridge_reset(m, cartridge)
    m.reset(
        _byte(m, roms, mm.CPU_RESET_VECTOR, 7) | _byte(m, roms, mm.CPU_RESET_VECTOR + 1, 7) << 8
    )
    out = m.run_program(Program(BOOT_CYCLES).run_to([kernal.READY]))
    if out.status != "halt":
        raise RuntimeError("the KERNAL did not reach READY: %s" % (out,))
    return m


def _byte(m, roms, addr, bits):
    """The byte the CPU reads at ``addr`` under port bits ``bits``, ROM or RAM."""
    kind = int(mm.region(addr, bits))
    if kind in _BASES and _BASES[kind] in roms:
        return roms[_BASES[kind]][addr - _BASES[kind]]
    return m.ram[addr]


def _idle(m, segments):
    """Where the three-byte idle loop goes: the highest run of ``$00``/``$FF`` bytes (the
    power-on fill) below the I/O page, above the stack and outside ``segments``."""
    mem = np.frombuffer(bytes(m.ram), np.uint8)[: mm.IO_BASE]
    free = (mem == 0) | (mem == 0xFF)
    for lo, hi in segments:
        free[lo : min(hi, mm.IO_BASE)] = False
    ok = np.lib.stride_tricks.sliding_window_view(free, 3).all(1)
    ok[:0x200] = False
    at = np.flatnonzero(ok)
    if not at.size:
        raise RuntimeError("no free RAM for the idle loop")
    return int(at[-1])


def _loop(m, idle):
    """Place the idle loop, a ``JMP`` to itself, at ``idle``."""
    m.ram[idle : idle + 3] = bytes([0x4C, idle & 0xFF, idle >> 8])


def observe(
    m,
    roms,
    cycles,
    calls=(),
    repeat=None,
    every=0,
    segments=(),
    regs=None,
    progress=False,
    end=None,
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
    inputs=(),
):
    """:class:`~awhbitahl.trace.Facts` of ``m`` (booted, with ``roms``) running ``cycles``
    cycles: leaving ``READY`` for ``regs`` (``pc`` and any of ``a x y sp p port_dir
    port_data``), or making ``calls`` (:class:`Call`) from an idle loop placed outside
    ``segments`` then ``repeat`` every ``every`` cycles; with neither, from where ``m`` is.
    ``end``, the drives on ``m`` as :func:`run` takes them, gives ``(facts, end RunState)``."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    if cartridge is not None:
        _cartridge_reset(m, cartridge)
    if inputs:
        prepare(m, inputs)
    idle = _idle(m, segments) if calls or repeat else None
    if idle is not None:
        _loop(m, idle)
        regs = {"pc": idle}
    host = _Host(m, regs, idle, calls, repeat, every)
    host.buttons = _buttons(m, tape, tape_play)
    return _observe(m, roms, cycles, host, progress, end)


class _Entries:
    """The beam position of each interrupt entry of a traced run on ``m``: the entry events'
    cycles, and the handler each one's vector named under the port and vector bytes then."""

    def __init__(self, m, rec, roms):
        self.m, self.rec, self.roms, self.t0 = m, rec, roms, m.cycle
        self.base = u8(m.ram)
        self.base[0], self.base[1] = m.port_dir, m.port_data
        self.watches = [rec.watch(lo, hi, _LOG) for lo, hi in _PLACES]
        self.logs = []

    def take(self):
        """Keep the watched writes so far."""
        for w in self.watches:
            log = self.rec.writes(w).log
            if log.size:
                self.logs.append(log.copy())

    def _held(self, cycles, hosted):
        """``{address: values}``: what each watched address held at each of ``cycles``, given
        the host's own writes ``hosted``."""
        log = np.concatenate(self.logs) if self.logs else np.zeros(0, smc.WRITE_FIELDS)
        host = np.array(hosted, np.int64).reshape(-1, 3)
        at = np.concatenate([log["cycle"].astype(np.int64), host[:, 0]])
        addr = np.concatenate([log["addr"].astype(np.int64), host[:, 1]])
        value = np.concatenate([log["value"].astype(np.int64), host[:, 2]])
        out = {}
        for lo, hi in _PLACES:
            for a in range(lo, hi + 1):
                sel = np.flatnonzero(addr == a)
                sel = sel[np.argsort(at[sel], kind="stable")]
                out[a] = np.full(len(cycles), self.base[a], np.int64)
                k = np.searchsorted(at[sel], cycles, "left") - 1
                out[a][k >= 0] = value[sel[k[k >= 0]]]
        return out

    def in_kernal(self, cycles, hosted):
        """Whether HIRAM mapped the KERNAL at each candidate loader store."""
        held = self._held(cycles, hosted)
        return ((held[1] | ~held[0]) & 2) != 0

    def _target(self, held, vec, bits):
        """Each entry's handler through the vector at ``vec`` under its port ``bits``."""
        out = np.zeros(len(bits), np.int64)
        for b in np.unique(bits):
            sel = bits == b
            for shift, a in ((0, vec), (8, vec + 1)):
                kind = int(mm.region(a, int(b)))
                if kind in _BASES and _BASES[kind] in self.roms:
                    out[sel] |= self.roms[_BASES[kind]][a - _BASES[kind]] << shift
                else:
                    out[sel] |= held[a][sel] << shift
        return out

    def beams(self, host, entries):
        """``{handler: [[line, line cycle], ...]}`` for the handlers of ``entries``, from the
        entries made while the trace's phase was open (as the :class:`_Host` ``host`` ran)."""
        events = [(c, n) for c, n in self.m.events if c >= self.t0 and n.endswith("_entry")]
        if not events or not entries:
            return {}
        cycles = np.array([c for c, _ in events], np.int64)
        live = _open(host.phased, self.t0, cycles)
        held = self._held(cycles, host.hosted)
        bits = (held[1] | ~held[0]) & 7
        nmi = np.array([n.startswith("nmi") for _, n in events], bool)
        handler = np.where(
            nmi,
            self._target(held, mm.CPU_NMI_VECTOR, bits),
            self._target(held, mm.CPU_IRQ_VECTOR, bits),
        )
        _, line, cyc = self.m.beam(cycles)
        out = defaultdict(set)
        for h, ln, cy in zip(handler[live], np.asarray(line)[live], np.asarray(cyc)[live]):
            if int(h) in entries:
                out[int(h)].add((int(ln), int(cy)))
        return {h: sorted(map(list, v)) for h, v in sorted(out.items())}


def _open(phased, t0, cycles):
    """Whether the trace's phase was open at each of ``cycles``, given the ``(cycle, open)``
    marks ``phased`` of a run from ``t0``."""
    marks = np.array([c for c, _ in phased] or [t0], np.int64)
    opened = np.array([o for _, o in phased] or [False], bool)
    at = np.searchsorted(marks, cycles, "right") - 1
    return (at >= 0) & opened[np.maximum(at, 0)]


class _Watched:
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
        live = _open(host.phased, self.t0, cycle)
        _, line, cyc = self.m.beam(cycle[live])
        out = defaultdict(set)
        rows = zip(pc[live], addr[live], write[live], np.asarray(line), np.asarray(cyc))
        for p, a, w, ln, cy in rows:
            out[(int(p), int(a), "write" if w else "read")].add((int(ln), int(cy)))
        return {k: sorted(map(list, v)) for k, v in sorted(out.items())}


def _loaders(roms):
    """KERNAL LOAD store PCs and their tape and serial receive buffers."""
    rom = bytes(roms.get(mm.KERNAL_BASE, b""))
    stores = ((0xFB41, 0xBD, 0xAC), (0xF51C, 0xA4, 0xAE))
    return {
        (pc, src)
        for pc, src, pointer in stores
        if rom.startswith(bytes((0x91, pointer)), pc - mm.KERNAL_BASE)
    }


def _trace(m, end, proto, desc=None, roms=None):
    """The native trace of ``m`` run by a fork of ``proto`` to cycle ``end``: ``(facts,
    host, entries)``; given ``roms``, ``entries`` is the :class:`_Entries` of the run and
    ``host.watch`` its :class:`_Watched`, else None. ``m`` is left disarmed where it ended."""
    rec = smc.Recorder(m, bytes(m.ram), banked=True)
    tr = smc.Tracer(rec, smc.trace_table(), NOWHERE if proto.idle is None else proto.idle, WINDOW)
    rec.begin()
    one = proto.fork(m, rec, tr)
    entries = None
    if roms is not None:
        entries = _Entries(m, rec, roms)
        t0 = m.cycle
        one.copies = _Copies(
            m, lambda cycles: _open(one.phased, t0, cycles), loaders=_loaders(roms)
        )
        one.tick, one.step = _ticks(entries.take, one.copies.take), frame_cycles(m.ntsc)
        one.watch = _Watched(m, one.phased, NOWHERE if proto.idle is None else proto.idle)
        one.drives = trace_drives(m)
    one.arm()
    one.go(end, desc)
    if one.watch is not None:
        one.watch.close()
        entries.take()
        one.copies = one.copies.close(lambda cycles: entries.in_kernal(cycles, one.hosted))
    rec.finish()
    facts = tr.facts()
    if one.watch is not None and one.watch.mappings is not None:
        mappings = one.watch.mappings
        facts = facts._replace(banks=[(pc, sorted(mappings[pc])) for pc in facts.starts])
    one.drives = drive_facts(one.drives)
    if entries is not None:
        entries.take()
    rec.disarm()
    m.set_trap(None, set())
    return facts, one, entries


def _ticks(*takes):
    """One tick making each of ``takes``."""

    def tick():
        for take in takes:
            take()

    return tick


def _observe(m, roms, cycles, proto, progress, end=None):
    """:func:`observe` of ``m`` run ``cycles`` cycles by a fork of the host ``proto``."""
    t0 = m.cycle
    f, one, seen = _trace(m, m.cycle + cycles, proto, "trace" if progress else None, roms)
    out = lift(
        f,
        entry_sp={a: sorted(v) for a, v in one.entry_sp.items()},
        entry_port={a: sorted(map(list, v)) for a, v in one.entry_port.items()},
        io_beams=one.watch.beams(one),
        bank_edges=sorted(one.watch.bank_edges),
        bank_fetches={k: sorted(v) for k, v in one.watch.bank_fetches.items()},
        bank_accesses={k: sorted(v) for k, v in one.watch.bank_accesses.items()},
        cart_reads={key: sorted(addrs) for key, addrs in one.watch.reads.items()},
        drives=one.drives,
        copies=one.copies[0],
        copies_dropped=one.copies[1],
    )
    out.entry_beams = seen.beams(one, out.entries)
    if end is None:
        return out
    return out, snapshot(
        m, t0, last_writes(one.watch.hits, mm.SID_BASE, mm.SID_LAST, mm.SID_STRIDE), end
    )


def _placed(image, segments, roms, ntsc, cartridge):
    m = boot(roms, ntsc, cartridge)
    mem = np.frombuffer(bytes(image), np.uint8)
    for lo, hi in segments:
        m.ram[lo:hi] = mem[lo:hi].tobytes()
    return m


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def run(
    image,
    entry,
    frames,
    segments,
    roms=None,
    ntsc=False,
    progress=False,
    inputs=(),
    drives=(),
    end=False,
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
):
    """Facts of ``frames`` frames of a booted C64 with ``image``'s ``segments`` (``[lo, hi)``)
    placed, entered at ``entry`` from BASIC's idle state as ``SYS`` enters it; ``inputs`` are
    vagrant-moses input events ``(cycle, kind, *args)``, ``cycle`` counted from the run's start,
    and ``drives`` ``(unit, model, disk)`` drives on the serial bus (``peripherals.attach``);
    ``end`` gives ``(facts, state)``, with the :class:`RunState` where the run ended."""
    roms = real_roms() if roms is None else roms
    m = _placed(image, segments, roms, ntsc, cartridge)
    kw = {
        "calls": [] if entry is None else [Call(entry)],
        "segments": segments,
        "progress": progress,
    }
    return _observed(m, roms, frames, inputs, drives, end, tape=tape, tape_play=tape_play, **kw)


def _observed(m, roms, frames, inputs, drives, end, **kw):
    """:func:`observe` (with ``kw``) for ``frames`` frames of ``m`` with ``inputs`` and
    ``drives`` (``peripherals.prepare``); ``end`` as :func:`run` takes it."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    drives = tuple(drives)
    prepare(m, inputs, drives)
    return observe(m, roms, frames * frame_cycles(m.ntsc), end=drives if end else None, **kw)


def _resumed(image, regs, roms, ntsc, chips, cartridge):
    """``(machine, regs)``: a booted C64 given ``image`` as its whole RAM, to leave ``READY``
    for ``regs``; or, with ``chips`` (an x64sc snapshot's bytes), a machine resumed at
    ``regs`` with the snapshot's chip state (``vagrant_moses.vsf.machine``) and no regs."""
    if chips is not None:
        ram = np.zeros(0x10000, np.uint8)
        mem = np.frombuffer(bytes(image)[:0x10000], np.uint8)
        ram[: mem.size] = mem
        m = vsf.machine(bytes(chips), ram.tobytes(), regs, roms)
        if cartridge is not None:
            m.attach_cartridge(cartridge)
        m.mpu.pc = regs["pc"]
        return m, None
    m = boot(roms, ntsc, cartridge)
    m.ram[0:0x10000] = bytes(image)[:0x10000]
    return m, dict(regs)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def resume(
    image,
    regs,
    frames,
    roms=None,
    ntsc=False,
    progress=False,
    chips=None,
    inputs=(),
    drives=(),
    end=False,
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
):
    """Facts of ``frames`` frames of a booted C64 given ``image`` as its whole RAM and the CPU
    ``regs``: ``pc``, and any of ``a``, ``x``, ``y``, ``sp``, ``p``, ``port_dir``,
    ``port_data`` (else the booted machine's); ``chips``, an x64sc snapshot (VSF) the RAM
    came from, gives the chips' state and PAL or NTSC. ``inputs`` count from the resume."""
    roms = real_roms() if roms is None else roms
    m, start = _resumed(image, regs, roms, ntsc, chips, cartridge)
    return _observed(
        m,
        roms,
        frames,
        inputs,
        drives,
        end,
        regs=start,
        progress=progress,
        tape=tape,
        tape_play=tape_play,
    )


def mask(m):
    """Mask every interrupt source of ``m``'s VIC-II and CIAs and acknowledge what is pending,
    as sidplayfp's PSID driver does before init."""
    m.io_write(mm.VIC_IRQ_ENABLE, 0)
    m.io_write(mm.VIC_IRQ_STATUS, 0xFF)
    for icr in (mm.CIA1_ICR, mm.CIA2_ICR):
        m.io_write(icr, 0x7F)
        m.io_read(icr)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def play(
    image,
    segments,
    entries,
    songs,
    frames,
    roms=None,
    ntsc=False,
    quiet=True,
    progress=False,
    inputs=(),
    drives=(),
    end=False,
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
):
    """Facts of a tune on a booted C64 with ``image``'s ``segments`` placed, per song (from 1):
    init with A the song less one, then play once a frame, for ``frames`` frames. ``entries``
    is ``((init, port), (play, port))`` (play None: none) with each one's ``$01``; ``quiet``
    masks the interrupts first (:func:`mask`, a PSID), else not (an RSID). ``inputs`` per song.
    Frames may be an integer or a mapping keyed by every requested song (else KeyError).
    ``end`` gives ``(facts, {song: RunState where the song's run ended})``."""
    roms, drives = real_roms() if roms is None else roms, tuple(drives)
    (init, init_port), (play_pc, play_port) = entries or ((None, None), (None, None))
    inputs, tape_play = tuple(inputs), tuple(tape_play)
    frame, ended = frame_cycles(ntsc), drives if end else None
    out, ends = Facts(), {}
    for song in songs:
        count = frames[song] if isinstance(frames, Mapping) else frames
        m = prepare(_placed(image, segments, roms, ntsc, cartridge), inputs, drives)
        if quiet and init is not None:
            mask(m)
        rep = Call(play_pc, 0, play_port, True) if play_pc else None
        first = [] if init is None else [Call(init, song - 1, init_port, True)]
        f = observe(
            m,
            roms,
            count * frame,
            first,
            rep,
            frame,
            segments,
            None,
            progress,
            ended,
            tape=tape,
            tape_play=tape_play,
        )
        if end:
            f, ends[song] = f
        out = out.union(f)
    return (out, ends) if end else out


_PROBE = 128


class Stage(NamedTuple):
    """A stage of a run (:func:`stages`): from its cut, the first execution of ``pc`` at
    ``cycle``, to cycle ``end``; its :class:`~awhbitahl.trace.Facts` and its
    :class:`RunState` at the cut."""

    pc: int
    cycle: int
    end: int
    facts: Facts
    state: RunState


class _Cutter(_Host):
    """The pass that finds a run's cuts: the first execution of each address in ``pcs``, of
    each candidate in ``cand`` while it holds a byte the run wrote (a stage) and the decode a
    :meth:`probe` waits for."""

    def __init__(self, m, start, idle, calls, cand=(), pcs=(), wrote=None):
        super().__init__(m, start, idle, calls, None, 0)
        self.t0 = m.cycle
        self.ref = u8(m.ram)
        self.wrote = np.zeros(0x10000, bool) if wrote is None else wrote
        self.cand, self.pcs = set(cand), set(pcs)
        self.cuts, self.reached = [], {}
        self.probing, self.decoded = False, None

    def _rearm(self, mc):
        if self.probing and not self.start:
            mc.set_trap(self.trap, mc.WATCH_ALL)
            return
        super()._rearm(mc)

    def trap(self, mc):
        if self.probing and not self.start:
            self.probing, self.decoded = False, mc.cycle - self.t0
            mc.stop = True
            self._rearm(mc)
        return super().trap(mc)

    def _site(self, mc, pc):
        if pc in self.pcs:
            self.pcs.discard(pc)
            self.reached[pc] = mc.cycle - self.t0
        if pc in self.cand and mm.region(pc, mc.bits) == mm.RAM and mc.ram[pc] != self.ref[pc]:
            self.cand.discard(pc)
            self.cuts.append((pc, mc.cycle - self.t0))
            self._seen(mc, pc)
        if pc in self.sites and pc not in self.cand and pc not in self.pcs:
            self.sites.discard(pc)
            self._rearm(mc)

    def _seen(self, mc, pc):
        """Take the run of bytes the run writes around ``pc`` as they are now as the new
        stage's own."""
        lo = np.flatnonzero(~self.wrote[:pc])
        hi = np.flatnonzero(~self.wrote[pc:])
        lo = int(lo[-1]) + 1 if lo.size else 0
        hi = pc + int(hi[0]) if hi.size else 0x10000
        self.ref[lo:hi] = u8(mc.ram)[lo:hi]

    def probe(self):
        """Run to the next decode: its cycle, or None when the CPU jams first."""
        self.probing, self.decoded = True, None
        self._rearm(self.m)
        while self.decoded is None and not self.m.jammed:
            self.m.run(self.m.cycle + _PROBE)
            self.m.stop = False
        self.probing = False
        self._rearm(self.m)
        return self.decoded


class _Plan(NamedTuple):
    """A run to repeat: the machine at its start, the host's arguments and the drives attached."""

    m: object
    regs: dict
    idle: Optional[int]
    calls: list
    drives: tuple = ()
    buttons: tuple = ()

    def host(self, m, cls=_Host, **kw):
        """A ``cls`` host of the run on ``m``, a clone of :attr:`m`."""
        host = cls(m, self.regs, self.idle, self.calls, **kw)
        host.buttons = self.buttons
        return host


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _plan(image, entry, segments, roms, ntsc, chips, inputs, drives, cartridge, tape, tape_play):
    """The :class:`_Plan` of a run entered at ``entry`` as ``SYS`` enters it with ``image``'s
    ``segments`` placed, or (``entry`` a dict of registers) resumed with ``image`` as RAM and
    the snapshot ``chips``, as :func:`resume`; ``inputs`` and ``drives``, which every clone keeps.

    Raises:
      ValueError: ``chips`` with an ``entry`` that is not a dict of registers.
    """
    drives = tuple(drives)
    idle, calls, start = None, [], None
    if isinstance(entry, dict):
        m, start = _resumed(image, entry, roms, ntsc, chips, cartridge)
    else:
        if chips is not None:
            raise ValueError("chips resume a snapshot: entry must be a dict of registers")
        m = _placed(image, segments, roms, ntsc, cartridge)
        if entry is not None:
            idle = _idle(m, segments)
            _loop(m, idle)
            start, calls = {"pc": idle}, [Call(entry)]
    prepare(m, inputs, drives)
    return _Plan(m, start, idle, calls, drives, _buttons(m, tape, tape_play))


def _candidates(plan, total, progress):
    """``(starts, written)``: the instruction starts a run stores a byte other than the one it
    started with to, and the addresses it stores to as a mask."""
    m = plan.m.clone()
    f, _, _ = _trace(m, m.cycle + total, plan.host(m), "trace" if progress else None)
    ref = u8(plan.m.ram)
    wrote = np.zeros(0x10000, bool)
    wrote[[a for a, _ in f.writes]] = True
    changed = {a for a, v in f.writes if any(x != ref[a] for x in v)}
    return changed.intersection(f.starts), wrote


def _cuts(plan, total, cand, pcs, cycles, progress, wrote=None):
    """``(stage cuts, {pc: cycle}, {cycle: decode cycle}, end)``: the stage cuts ``(pc,
    cycle)``, the first execution of each pc in ``pcs``, the first decode from each of
    ``cycles`` and the end of the run, the first decode from ``total`` or the jam."""
    m = plan.m.clone()
    host = plan.host(m, _Cutter, cand=cand, pcs=pcs, wrote=wrote)
    host.arm(set(cand) | set(pcs))
    decodes = {}
    pbar = tqdm(total=total, desc="cuts", unit="cyc", unit_scale=True) if progress else None
    last = None
    for c in sorted({c for c in cycles if c < total}) + [total]:
        if last is not None and last >= c:
            decodes[c] = last
            continue
        host.go(host.t0 + c, pbar=pbar)
        if m.jammed:
            break
        decodes[c] = last = host.probe()
    if pbar is not None:
        pbar.close()
    m.set_trap(None, set())
    end = decodes.pop(total, None)
    end = m.cycle - host.t0 if end is None else end
    return [c for c in host.cuts if c[1] < end], host.reached, decodes, end


def _replay(plan, marks, forks, progress):
    """``{cycle: (state, fork)}``: the run repeated to each cycle of ``marks`` (ascending),
    its :func:`snapshot` there and, at those in ``forks``, ``(machine, host)`` to continue."""
    m = plan.m.clone()
    host = plan.host(m)
    host.arm()
    t0, sid = m.cycle, np.zeros(mm.SID_STRIDE, np.uint8)
    window = (mm.SID_BASE, mm.SID_LAST + 1)

    def listen():
        rec = smc.Recorder(m, bytes(m.ram), banked=True)
        tr = smc.Tracer(rec, smc.trace_table(), NOWHERE, window, facts=False)
        rec.begin()
        tr.phase(smc.Tracer.CALL, m.mpu.sp)
        return rec, tr

    rec, tr = listen()
    out = {}
    pbar = tqdm(
        total=max(marks, default=0),
        desc="replay",
        unit="cyc",
        unit_scale=True,
        disable=not progress,
    )
    for c in marks:
        host.go(t0 + c, pbar=pbar)
        for addr, value, write in tr.snap()[0]:
            if write:
                sid[(addr - mm.SID_BASE) % mm.SID_STRIDE] = value
        fork = None
        if c in forks:
            rec.disarm()
            k = m.clone()
            fork = (k, host.fork(k))
            rec, tr = listen()
        out[c] = (snapshot(m, t0, sid, plan.drives), fork)
    pbar.close()
    rec.disarm()
    return out


def _total(frames, m):
    return frames * frame_cycles(m.ntsc)


def _at(plan, total, cuts, progress):
    """The cycle of each of ``cuts`` (:class:`Cut` or :func:`cut` text) in the run of
    ``plan`` of ``total`` cycles, None for one it never reaches."""
    cuts = [c if isinstance(c, Cut) else cut(c) for c in cuts]
    staged = any(c.kind in ("stage", "unpacked") for c in cuts)
    cand, wrote = _candidates(plan, total, progress) if staged else (set(), None)
    pcs = {c.value for c in cuts if c.kind == "pc"}
    cycles = {c.value for c in cuts if c.kind == "cycle"}
    found, reached, decodes, end = _cuts(plan, total, cand, pcs, cycles, progress, wrote)
    stage = [0] + [c for _, c in found]
    want = []
    for c in cuts:
        if c.kind == "end":
            want.append(end)
        elif c.kind == "pc":
            want.append(reached.get(c.value))
        elif c.kind == "cycle":
            want.append(decodes.get(c.value))
        elif c.kind == "stage":
            want.append(stage[c.value] if c.value < len(stage) else None)
        else:
            want.append(stage[-1] if len(stage) > 1 else None)
    return want


def states(
    image,
    entry,
    frames,
    segments=(),
    at=(Cut("end"),),
    roms=None,
    ntsc=False,
    progress=False,
    chips=None,
    inputs=(),
    drives=(),
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
):
    """The :class:`RunState` at each :class:`Cut` (or :func:`cut` text) of ``at``, None for one
    the run never reaches, in a run of ``frames`` frames of a booted C64: entered at ``entry``
    as ``SYS`` enters it with ``image``'s ``segments`` (``[lo, hi)``) placed, as :func:`run`;
    or, ``entry`` a dict of registers, given ``image`` as RAM (and ``chips``) as :func:`resume`."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    roms = real_roms() if roms is None else roms
    plan = _plan(
        image, entry, segments, roms, ntsc, chips, inputs, drives, cartridge, tape, tape_play
    )
    want = _at(plan, _total(frames, plan.m), at, progress)
    got = _replay(plan, sorted({w for w in want if w is not None}), (), progress)
    return [None if w is None else got[w][0] for w in want]


def stages(
    image,
    entry,
    frames,
    segments=(),
    roms=None,
    ntsc=False,
    progress=False,
    chips=None,
    inputs=(),
    drives=(),
    end=False,
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
):
    """The :class:`Stage` list of a run (as :func:`states` runs it): a stage starts at the run's
    start, then at each first execution of a byte the run wrote there since its start, or since
    the stage cut of the run of written bytes it lies in; an address cuts once. ``end=True``:
    ``(stages, state)`` with the :class:`RunState` ``states(..., at=["end"])`` gives."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    roms = real_roms() if roms is None else roms
    plan = _plan(
        image, entry, segments, roms, ntsc, chips, inputs, drives, cartridge, tape, tape_play
    )
    total = _total(frames, plan.m)
    cand, wrote = _candidates(plan, total, progress)
    found, _, _, last = _cuts(plan, total, cand, (), (), progress, wrote)
    first = plan.regs["pc"] if plan.regs else plan.m.mpu.pc
    pcs = [plan.calls[0].pc if plan.calls else first] + [p for p, _ in found]
    at = [0] + [c for _, c in found]
    got = _replay(plan, sorted({*at, last} if end else at), set(at), progress)
    out = []
    for k, (pc, c) in enumerate(zip(pcs, at)):
        stop = at[k + 1] if k + 1 < len(at) else last
        state, (m, proto) = got[c]
        facts = _observe(m, roms, stop - c, proto, progress)
        out.append(Stage(pc, c, stop, facts, state))
    return (out, got[last][0]) if end else out


def where(states_, value):
    """Where ``value`` (a byte, or a byte string) lives in the RAM of each of ``states_``
    (:class:`RunState` or :class:`Stage`; None stays None): its ascending start addresses."""
    needle = np.frombuffer(bytes([value]) if isinstance(value, int) else bytes(value), np.uint8)
    if not needle.size:
        raise ValueError("an empty value is everywhere")
    out = []
    for s in states_:
        if s is None:
            out.append(None)
            continue
        ram = (s.state if isinstance(s, Stage) else s).ram
        hits = np.lib.stride_tricks.sliding_window_view(ram, needle.size) == needle
        out.append(np.flatnonzero(hits.all(1)).tolist())
    return out


class WhoWrites(NamedTuple):
    """The writes to a range up to a cut (:func:`who_writes`): ``last`` ``{address: {kind, pc,
    op, cycle}}`` for each byte whose value a write changed, ``log`` the writes oldest first as
    dicts of ``cycle addr pc value old op kind``, ``dropped`` the writes ``log`` lost."""

    last: dict
    log: list
    dropped: int


def _writer(row, t0):
    kind = smc.WRITERS[int(row["kind"])]
    op = int(row["op"]) if kind in ("cpu", "cpu_port") else None
    return {"kind": kind, "pc": int(row["pc"]), "op": op, "cycle": int(row["cycle"]) - t0}


def who_writes(
    image,
    entry,
    frames,
    lo,
    hi=None,
    segments=(),
    at=Cut("end"),
    limit=smc.WATCH_LIMIT,
    roms=None,
    ntsc=False,
    progress=False,
    chips=None,
    inputs=(),
    drives=(),
    *,
    cartridge=None,
    tape=None,
    tape_play=(),
):
    """:class:`WhoWrites` of ``lo..hi`` (inclusive; ``hi`` None: ``lo`` alone) in a run as
    :func:`states` runs it, up to the :class:`Cut` ``at`` (None if the run never reaches it):
    each byte's last writer (``vagrant_moses.smc.Recorder.writers``) and the latest ``limit``
    writes (``Recorder.watch``). Cycles count from the run's start; host writes are not kept."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    hi = lo if hi is None else hi
    roms = real_roms() if roms is None else roms
    plan = _plan(
        image, entry, segments, roms, ntsc, chips, inputs, drives, cartridge, tape, tape_play
    )
    until = _at(plan, _total(frames, plan.m), [at], progress)[0]
    if until is None:
        return None
    m = plan.m.clone()
    rec = smc.Recorder(m, bytes(m.ram), banked=True)
    w = rec.watch(lo, hi, limit)
    rec.begin()
    host = plan.host(m, rec=rec)
    host.arm()
    t0 = m.cycle
    host.go(t0 + until, "writes" if progress else None)
    rec.finish()
    rows = rec.writers(lo, hi)
    logged = rec.writes(w)
    rec.disarm()
    m.set_trap(None, set())
    keep = (rows["kind"] != 0) & (rows["kind"] != smc.WRITERS.index("host"))
    last = {lo + int(k): _writer(rows[k], t0) for k in np.flatnonzero(keep)}
    log = [
        dict(_writer(r, t0), addr=int(r["addr"]), value=int(r["value"]), old=int(r["old"]))
        for r in logged.log
    ]
    return WhoWrites(last, log, int(logged.dropped))
