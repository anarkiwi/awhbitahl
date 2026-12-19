"""Observed facts of a program running free on vagrant-moses' C64 with ROMs and interrupts,
from one native trace pass (docs/trace.md, *Free-running*); run states at cut points, stages,
value search over states and the last writers of a range."""

from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple, Optional

import numpy as np
from tqdm import tqdm
from vagrant_moses import kernal
from vagrant_moses import memmap as mm
from vagrant_moses import roms as vroms
from vagrant_moses import smc, vsf
from vagrant_moses.machine import Machine
from vagrant_moses.program import Program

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
_NMI = smc.SOURCES.index("nmi") if "nmi" in smc.SOURCES else 0
_LOG = 1 << 16
_I = 0x04
_CHIPS = frozenset(smc.TARGETS) - {"ram"}


class Call(NamedTuple):
    """A call the host makes from the idle loop: ``pc`` with ``a``, ``$01`` set to ``port``
    (None: as it is) and the interrupt flag set (``sei``) or as it is."""

    pc: int
    a: int = 0
    port: Optional[int] = None
    sei: bool = False


def frame_cycles(ntsc=False):
    """CPU cycles in one video frame."""
    v = mm.video(ntsc)
    return v.lines * v.cycles_per_line


def real_roms():
    """The real BASIC, CHARGEN and KERNAL by base (``vagrant_moses.roms.load_roms``).

    Raises:
      vagrant_moses.roms.RomFetchError: a ROM is unavailable.
    """
    return vroms.load_roms(_ROMS)


def boot(roms, ntsc=False):
    """A vagrant-moses ``Machine`` with ``roms``, reset through the KERNAL's reset vector and
    run by a driver program until it idles at ``vagrant_moses.kernal.READY``.

    Raises:
      RuntimeError: the KERNAL does not reach ``READY`` within :data:`BOOT_CYCLES`.
    """
    m = Machine(ntsc=ntsc, roms=roms)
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


class _Host:
    """One pass: enters ``calls`` from the idle loop at ``idle``, then ``every`` cycles calls
    ``repeat``; with a ``tracer``, traces calls, and idle time unless there is a ``repeat``.
    ``tick``, when set, is called every ``step`` cycles of :meth:`go`; ``hosted`` holds the
    host's own writes ``(cycle, address, value)``."""

    # pylint: disable=too-many-instance-attributes,too-many-arguments,too-many-positional-arguments

    def __init__(self, m, start, idle, calls, repeat=None, every=0, rec=None, tracer=None):
        self.cont = start is None
        self.m, self.start, self.idle, self.calls = m, dict(start or {}), idle, list(calls)
        self.repeat, self.every, self.due = repeat, every, None
        self.rec, self.tr = rec, tracer
        self.entry_sp = defaultdict(set)
        self.entry_port = defaultdict(set)
        self.sites, self.idling = set(), idle is not None
        self.phased, self.hosted, self.tick, self.step = [], [], None, 0
        self.watch = None

    def arm(self, sites=()):
        """Trap at ``sites`` and the idle loop."""
        self.sites = set(sites)
        if self.cont:
            self._phase(self.m, smc.Tracer.CALL, self.m.mpu.sp)
        self._rearm(self.m)

    def fork(self, m, rec=None, tracer=None):
        """A host of the same calls on ``m``, which is where this one's machine is now: one
        that has left ``READY`` continues the run as it is."""
        h = type(self).__new__(type(self))
        _Host.__init__(
            h, m, self.start or None, self.idle, self.calls, self.repeat, self.every, rec, tracer
        )
        h.due, h.idling = self.due, self.idling
        return h

    def _phase(self, mc, phase, sp=0):
        """Enter the trace's ``phase``, noting the cycle it opens or closes on."""
        if self.tr is not None:
            self.tr.phase(phase, sp)
            self.phased.append((mc.cycle, phase != smc.Tracer.NONE))

    def _rearm(self, mc):
        if self.start:
            mc.set_trap(self.trap, frozenset({kernal.READY}))
            return
        idle = {self.idle} if self.idling else set()
        mc.set_trap(self.trap, frozenset(self.sites | idle))

    def _begin(self, mc):
        """Leave ``READY`` for the start registers."""
        r = mc.mpu
        for addr, k in ((0, "port_dir"), (1, "port_data")):
            if k in self.start:
                self._write(addr, self.start.pop(k))
        pc = self.start.pop("pc")
        for k, v in self.start.items():
            setattr(r, k, v)
        r.pc = pc
        self.start = {}
        if self.idle is None:
            self._phase(mc, smc.Tracer.CALL, r.sp)
        self._rearm(mc)

    def _write(self, addr, value):
        self.hosted.append((self.m.cycle, addr, value))
        if self.rec is not None:
            self.rec.host_write(addr, value)
        else:
            self.m[addr] = value

    def _enter(self, mc, call):
        r = mc.mpu
        ret = (self.idle - 1) & 0xFFFF
        self._write(0x100 | r.sp, ret >> 8)
        self._write(0x100 | ((r.sp - 1) & 0xFF), ret & 0xFF)
        r.sp = (r.sp - 2) & 0xFF
        if call.port is not None:
            self._write(1, call.port)
        r.a = call.a & 0xFF
        if call.sei:
            r.p = r.p | _I
        r.pc = call.pc
        self.entry_sp[call.pc].add(r.sp)
        self.entry_port[call.pc].add((mc.port_dir, mc.port_data))
        self._phase(mc, smc.Tracer.CALL, r.sp)

    def trap(self, mc):
        if self.start:
            self._begin(mc)
            return True
        pc = mc.mpu.pc
        if pc != self.idle:
            self._site(mc, pc)
            return False
        if self.repeat is not None:
            self._phase(mc, smc.Tracer.NONE)
        if self.calls:
            self._enter(mc, self.calls.pop(0))
            return True
        if self.repeat is None:
            self._phase(mc, smc.Tracer.CALL, mc.mpu.sp)
            mc.mpu.p = mc.mpu.p & ~_I
            self.idling = False
            self._rearm(mc)
            return False
        if self.due is None:
            self.due = mc.cycle
        if mc.cycle < self.due:
            self.idling = False
            self._rearm(mc)
            mc.stop = True
            return False
        self.due += self.every
        self._enter(mc, self.repeat)
        return True

    def _site(self, mc, pc):
        """A trapped ``pc`` other than the idle loop's; a subclass's hook."""

    def go(self, end, desc=None, pbar=None):
        """Run to cycle ``end``, stopping at each paced call's due cycle; ``desc`` shows a bar,
        or ``pbar`` advances the caller's."""
        own = pbar is None and desc is not None
        if own:
            pbar = tqdm(total=end - self.m.cycle, desc=desc, unit="cyc", unit_scale=True)
        ticked = self.m.cycle
        while self.m.cycle < end and not self.m.jammed:
            before = self.m.cycle
            due = self.due if self.due is not None and self.due > before else end
            limit = min(due, end, ticked + self.step) if self.step else min(due, end)
            self.m.run(limit)
            self.m.stop = False
            if self.watch is not None:
                self.watch.take(self.m.last_stop)
            if self.due is not None and self.m.cycle >= self.due:
                self.idling = True
                self._rearm(self.m)
            tick = self.tick if self.m.cycle >= ticked + self.step else None
            if tick is not None:
                tick()
                ticked = self.m.cycle
            if pbar is not None:
                pbar.update(self.m.cycle - before)
        if own:
            pbar.close()


def _loop(m, idle):
    """Place the idle loop, a ``JMP`` to itself, at ``idle``."""
    m.ram[idle : idle + 3] = bytes([0x4C, idle & 0xFF, idle >> 8])


def _schedule(m, inputs):
    """``m`` with the input events ``inputs`` scheduled, their cycles counted from its cycle now
    (``ValueError``: an event before it, or one vagrant-moses does not take)."""
    events = [tuple(e) for e in inputs]
    if any(e[0] < 0 for e in events):
        raise ValueError("an input's cycle counts from the run's start: it cannot be negative")
    m.schedule_inputs([(m.cycle + int(e[0]),) + e[1:] for e in events])
    return m


def observe(
    m, roms, cycles, calls=(), repeat=None, every=0, segments=(), regs=None, progress=False
):
    """:class:`~awhbitahl.trace.Facts` of ``m`` (booted, with ``roms``) running ``cycles``
    cycles: leaving ``READY`` for ``regs`` (``pc`` and any of ``a x y sp p port_dir
    port_data``), or making ``calls`` (:class:`Call`) from an idle loop placed outside
    ``segments`` then ``repeat`` every ``every`` cycles; with neither, from where ``m`` is."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    idle = _idle(m, segments) if calls or repeat else None
    if idle is not None:
        _loop(m, idle)
        regs = {"pc": idle}
    return _observe(m, roms, cycles, _Host(m, regs, idle, calls, repeat, every), progress)


class _Entries:
    """The beam position of each interrupt entry of a traced run on ``m``: the entry events'
    cycles, and the handler each one's vector named under the port and vector bytes then."""

    def __init__(self, m, rec, roms):
        self.m, self.rec, self.roms, self.t0 = m, rec, roms, m.cycle
        self.base = _u8(m.ram)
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
    """The CPU's data accesses to the I/O chips in a run on ``m``, from a watchpoint on the I/O
    page: each one's pc, address, write flag and own bus cycle; dummy accesses are not kept."""

    def __init__(self, m):
        self.m, self.t0, self.hits = m, m.cycle, []
        self.id = m.watchpoint(mm.IO_BASE, mm.IO_LAST, "rw", dummy=False)

    def take(self, stop):
        """Keep ``stop`` (a run's ``last_stop``) if it is an access to an I/O chip."""
        if stop is not None and stop.reason == "watch" and stop.chip in _CHIPS:
            self.hits.append((stop.pc, stop.addr, stop.write, stop.cycle))

    def close(self):
        """Take the hits still waiting and clear the watchpoint."""
        for _ in range(self.m.pending_hits()):
            self.m.run(self.m.cycle + 1)
            self.m.stop = False
            self.take(self.m.last_stop)
        self.m.clear_watchpoint(self.id)

    def beams(self, host):
        """``{(pc, addr, kind): [[line, line cycle], ...]}``, ``kind`` ``"read"`` or ``"write"``,
        for the accesses made while the trace's phase was open (as the :class:`_Host` ran)."""
        pc, addr, write, cycle = np.array(self.hits, np.int64).reshape(-1, 4).T
        live = _open(host.phased, self.t0, cycle)
        _, line, cyc = self.m.beam(cycle[live])
        out = defaultdict(set)
        rows = zip(pc[live], addr[live], write[live], np.asarray(line), np.asarray(cyc))
        for p, a, w, ln, cy in rows:
            out[(int(p), int(a), "write" if w else "read")].add((int(ln), int(cy)))
        return {k: sorted(map(list, v)) for k, v in sorted(out.items())}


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
        one.tick, one.step = entries.take, frame_cycles(m.ntsc)
        one.watch = _Watched(m)
    one.arm()
    one.go(end, desc)
    if one.watch is not None:
        one.watch.close()
    rec.finish()
    facts = tr.facts()
    if entries is not None:
        entries.take()
    rec.disarm()
    m.set_trap(None, set())
    return facts, one, entries


def _kind(kinds):
    """An entry's name from its ``smc.SOURCES`` kinds (4: BRK, through the IRQ vector)."""
    return "irq" if any(k != _NMI for k in kinds) else "nmi"


def _observe(m, roms, cycles, proto, progress):
    """:func:`observe` of ``m`` run ``cycles`` cycles by a fork of the host ``proto``."""
    f, one, seen = _trace(m, m.cycle + cycles, proto, "trace" if progress else None, roms)
    entries = {pc: _kind(k) for pc, k in sorted(f.entries)}
    return Facts(
        starts=list(f.starts),
        edges=[tuple(e) for e in f.edges],
        writes={a: list(v) for a, v in f.writes},
        page1={p: [lo, hi] for p, lo, hi in f.page1},
        heights={a: list(v) for a, v in f.heights},
        entry_sp={a: sorted(v) for a, v in one.entry_sp.items()},
        banks={a: list(v) for a, v in f.banks},
        entry_port={a: sorted(map(list, v)) for a, v in one.entry_port.items()},
        fetches={s: sorted(v) for s, v in f.fetches},
        accesses={(p, bool(st)): sorted(v) for (p, st), v in sorted(f.accesses)},
        entries=entries,
        entry_beams=seen.beams(one, entries),
        io_beams=one.watch.beams(one),
    )


def _placed(image, segments, roms, ntsc):
    m = boot(roms, ntsc)
    mem = np.frombuffer(bytes(image), np.uint8)
    for lo, hi in segments:
        m.ram[lo:hi] = mem[lo:hi].tobytes()
    return m


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def run(image, entry, frames, segments, roms=None, ntsc=False, progress=False, inputs=()):
    """Facts of ``frames`` frames of a booted C64 with ``image``'s ``segments`` (``[lo, hi)``)
    placed, entered at ``entry`` from BASIC's idle state as ``SYS`` enters it; ``inputs`` are
    vagrant-moses input events ``(cycle, kind, *args)``, ``cycle`` counted from the run's start."""
    roms = real_roms() if roms is None else roms
    m = _schedule(_placed(image, segments, roms, ntsc), inputs)
    cycles = frames * frame_cycles(ntsc)
    return observe(m, roms, cycles, [Call(entry)], segments=segments, progress=progress)


def _resumed(image, regs, roms, ntsc, chips):
    """``(machine, regs)``: a booted C64 given ``image`` as its whole RAM, to leave ``READY``
    for ``regs``; or, with ``chips`` (an x64sc snapshot's bytes), a machine resumed at
    ``regs`` with the snapshot's chip state (``vagrant_moses.vsf.machine``) and no regs."""
    if chips is not None:
        ram = np.zeros(0x10000, np.uint8)
        mem = np.frombuffer(bytes(image)[:0x10000], np.uint8)
        ram[: mem.size] = mem
        m = vsf.machine(bytes(chips), ram.tobytes(), regs, roms)
        m.mpu.pc = regs["pc"]
        return m, None
    m = boot(roms, ntsc)
    m.ram[0:0x10000] = bytes(image)[:0x10000]
    return m, dict(regs)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def resume(image, regs, frames, roms=None, ntsc=False, progress=False, chips=None, inputs=()):
    """Facts of ``frames`` frames of a booted C64 given ``image`` as its whole RAM and the CPU
    ``regs``: ``pc``, and any of ``a``, ``x``, ``y``, ``sp``, ``p``, ``port_dir``,
    ``port_data`` (else the booted machine's); ``chips``, an x64sc snapshot (VSF) the RAM
    came from, gives the chips' state and PAL or NTSC. ``inputs`` count from the resume."""
    roms = real_roms() if roms is None else roms
    m, start = _resumed(image, regs, roms, ntsc, chips)
    _schedule(m, inputs)
    return observe(m, roms, frames * frame_cycles(m.ntsc), regs=start, progress=progress)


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
):
    """Facts of a tune on a booted C64 with ``image``'s ``segments`` placed, per song (from 1):
    init with A the song less one, then play once a frame, for ``frames`` frames. ``entries``
    is ``((init, port), (play, port))`` (play None: none) with each one's ``$01``; ``quiet``
    masks the interrupts first (:func:`mask`, a PSID), else not (an RSID). ``inputs`` per song."""
    roms = real_roms() if roms is None else roms
    (init, init_port), (play_pc, play_port) = entries
    frame = frame_cycles(ntsc)
    out = Facts()
    for song in songs:
        m = _schedule(_placed(image, segments, roms, ntsc), inputs)
        if quiet:
            mask(m)
        rep = Call(play_pc, 0, play_port, True) if play_pc else None
        first = [Call(init, song - 1, init_port, True)]
        out = out.union(
            observe(m, roms, frames * frame, first, rep, frame, segments, None, progress)
        )
    return out


#: The kinds of :class:`Cut`.
CUTS = ("pc", "cycle", "stage", "unpacked", "end")
_REGS = ("pc", "a", "x", "y", "sp", "p", "port_dir", "port_data")
_PROBE = 128


class Cut(NamedTuple):
    """A point of a run to take its state at: ``("pc", addr)`` the first execution of
    ``addr``, ``("cycle", n)`` the first instruction from cycle ``n`` of the run, ``("stage",
    k)`` the cut of stage ``k`` (:func:`stages`; 0 the run's start), ``("unpacked",)`` the last
    stage's cut and ``("end",)`` the end of the run (where the CPU jammed, if it did)."""

    kind: str
    value: int = 0


def cut(text):
    """The :class:`Cut` ``text`` names: ``end``, ``unpacked``, ``pc=ADDR``, ``cycle=N`` or
    ``stage=K``; a number is decimal, ``0x`` or ``$`` hexadecimal.

    Raises:
      ValueError: ``text`` names no cut.
    """
    kind, _, value = str(text).strip().lower().partition("=")
    if kind not in CUTS or (kind in ("end", "unpacked")) == bool(value):
        raise ValueError(f"not a cut: {text!r} (one of end, unpacked, pc=, cycle=, stage=)")
    if not value:
        return Cut(kind)
    n = int(value[1:], 16) if value.startswith("$") else int(value, 0)
    if n < 0 or (kind == "pc" and n > 0xFFFF):
        raise ValueError(f"not a cut: {text!r}")
    return Cut(kind, n)


class RunState(NamedTuple):
    """The machine at a point of a run, ``cycle`` cycles from its start, before the instruction
    at ``pc`` (with ``jammed``, the ``JAM`` the CPU stopped at): the CPU registers, the CPU
    port's direction and data (``$00``/``$01``), the 64 KiB RAM, the colour RAM's nybbles,
    the VIC-II's and CIAs' registers as the machine holds them and the last value the run
    wrote to each SID register (none: 0), all ``uint8`` arrays; and the raster ``line`` and
    ``line_cycle`` of the VIC-II's beam then (``vagrant_moses`` ``machine.beam``)."""

    cycle: int
    pc: int
    a: int
    x: int
    y: int
    sp: int
    p: int
    port_dir: int
    port_data: int
    jammed: bool
    ram: np.ndarray
    colour: np.ndarray
    vic: np.ndarray
    sid: np.ndarray
    cia1: np.ndarray
    cia2: np.ndarray
    line: int = -1
    line_cycle: int = -1

    def regs(self):
        """The registers as :func:`resume` takes them."""
        return {k: getattr(self, k) for k in _REGS}


class Stage(NamedTuple):
    """A stage of a run (:func:`stages`): from its cut, the first execution of ``pc`` at
    ``cycle``, to cycle ``end``; its :class:`~awhbitahl.trace.Facts` and its
    :class:`RunState` at the cut."""

    pc: int
    cycle: int
    end: int
    facts: Facts
    state: RunState


def _u8(buf):
    """A copy of the machine's ``buf`` (RAM, colour RAM or a chip's registers)."""
    return np.frombuffer(buf, np.uint8).copy()


def snapshot(m, t0=0, sid=None):
    """The :class:`RunState` of the machine ``m`` now, its cycle counted from ``t0``, with the
    SID registers ``sid`` (default all 0)."""
    r = m.mpu
    _, line, line_cycle = m.beam(m.cycle)
    return RunState(
        cycle=m.cycle - t0,
        pc=r.pc,
        a=r.a,
        x=r.x,
        y=r.y,
        sp=r.sp,
        p=r.p,
        port_dir=m.port_dir,
        port_data=m.port_data,
        jammed=bool(m.jammed),
        ram=_u8(m.ram),
        colour=_u8(m.colour) & 0x0F,
        vic=_u8(m.vic.regs),
        sid=np.zeros(mm.SID_STRIDE, np.uint8) if sid is None else np.array(sid, np.uint8),
        cia1=_u8(m.cia1.regs),
        cia2=_u8(m.cia2.regs),
        line=int(line),
        line_cycle=int(line_cycle),
    )


class _Cutter(_Host):
    """The pass that finds a run's cuts: the first execution of each address in ``pcs``, of
    each candidate in ``cand`` while it holds a byte the run wrote (a stage) and the decode a
    :meth:`probe` waits for."""

    def __init__(self, m, start, idle, calls, cand=(), pcs=(), wrote=None):
        super().__init__(m, start, idle, calls, None, 0)
        self.t0 = m.cycle
        self.ref = _u8(m.ram)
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
        self.ref[lo:hi] = _u8(mc.ram)[lo:hi]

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
    """A run to repeat: the machine at its start and the host's arguments."""

    m: object
    regs: dict
    idle: Optional[int]
    calls: list

    def host(self, m, cls=_Host, **kw):
        """A ``cls`` host of the run on ``m``, a clone of :attr:`m`."""
        return cls(m, self.regs, self.idle, self.calls, **kw)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _plan(image, entry, segments, roms, ntsc, chips=None, inputs=()):
    """The :class:`_Plan` of a run entered at ``entry`` as ``SYS`` enters it with ``image``'s
    ``segments`` placed, or (``entry`` a dict of registers) resumed with ``image`` as RAM and
    the snapshot ``chips``, as :func:`resume`; ``inputs`` scheduled, which every clone keeps.

    Raises:
      ValueError: ``chips`` with an ``entry`` that is not a dict of registers.
    """
    if isinstance(entry, dict):
        m, start = _resumed(image, entry, roms, ntsc, chips)
        return _Plan(_schedule(m, inputs), start, None, [])
    if chips is not None:
        raise ValueError("chips resume a snapshot: entry must be a dict of registers")
    m = _schedule(_placed(image, segments, roms, ntsc), inputs)
    idle = _idle(m, segments)
    _loop(m, idle)
    return _Plan(m, {"pc": idle}, idle, [Call(entry)])


def _candidates(plan, total, progress):
    """``(starts, written)``: the instruction starts a run stores a byte other than the one it
    started with to, and the addresses it stores to as a mask."""
    m = plan.m.clone()
    f, _, _ = _trace(m, m.cycle + total, plan.host(m), "trace" if progress else None)
    ref = _u8(plan.m.ram)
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
        out[c] = (snapshot(m, t0, sid), fork)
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
):
    """The :class:`RunState` at each :class:`Cut` (or :func:`cut` text) of ``at``, None for one
    the run never reaches, in a run of ``frames`` frames of a booted C64: entered at ``entry``
    as ``SYS`` enters it with ``image``'s ``segments`` (``[lo, hi)``) placed, as :func:`run`;
    or, ``entry`` a dict of registers, given ``image`` as RAM (and ``chips``) as :func:`resume`."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    roms = real_roms() if roms is None else roms
    plan = _plan(image, entry, segments, roms, ntsc, chips, inputs)
    want = _at(plan, _total(frames, plan.m), at, progress)
    got = _replay(plan, sorted({w for w in want if w is not None}), (), progress)
    return [None if w is None else got[w][0] for w in want]


def stages(
    image, entry, frames, segments=(), roms=None, ntsc=False, progress=False, chips=None, inputs=()
):
    """The :class:`Stage` list of a run (as :func:`states` runs it): a stage starts at the run's
    start, then at each first execution of a byte the run wrote there since its start, or since
    the stage cut of the run of written bytes it lies in; an address cuts once."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    roms = real_roms() if roms is None else roms
    plan = _plan(image, entry, segments, roms, ntsc, chips, inputs)
    total = _total(frames, plan.m)
    cand, wrote = _candidates(plan, total, progress)
    found, _, _, end = _cuts(plan, total, cand, (), (), progress, wrote)
    first = plan.regs["pc"] if plan.regs else plan.m.mpu.pc
    pcs = [plan.calls[0].pc if plan.calls else first] + [p for p, _ in found]
    at = [0] + [c for _, c in found]
    got = _replay(plan, at, set(at), progress)
    out = []
    for k, (pc, c) in enumerate(zip(pcs, at)):
        stop = at[k + 1] if k + 1 < len(at) else end
        state, (m, proto) = got[c]
        facts = _observe(m, roms, stop - c, proto, progress)
        out.append(Stage(pc, c, stop, facts, state))
    return out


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
):
    """:class:`WhoWrites` of ``lo..hi`` (inclusive; ``hi`` None: ``lo`` alone) in a run as
    :func:`states` runs it, up to the :class:`Cut` ``at`` (None if the run never reaches it):
    each byte's last writer (``vagrant_moses.smc.Recorder.writers``) and the latest ``limit``
    writes (``Recorder.watch``). Cycles count from the run's start; host writes are not kept."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    hi = lo if hi is None else hi
    roms = real_roms() if roms is None else roms
    plan = _plan(image, entry, segments, roms, ntsc, chips, inputs)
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
