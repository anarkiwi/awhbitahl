"""Observed facts of a program running free on vagrant-moses' C64 with ROMs and interrupts:
a native trace pass, then a pass trapping only the memory and stored-to sites it found, for
fetched opcodes and per-site data addresses (docs/trace.md, *Free-running*)."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple, Optional

import numpy as np
from cloudchaymber.isa import MEM_MODES, MODE_LEN, OPCODES, is_read, is_rmw, is_store
from tqdm import tqdm
from vagrant_moses import memmap as mm
from vagrant_moses import roms as vroms
from vagrant_moses import smc
from vagrant_moses.machine import Machine
from vagrant_moses.program import Program

from .trace import Facts

__all__ = [
    "BOOT_CYCLES",
    "Call",
    "Cut",
    "READY",
    "RunState",
    "Stage",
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
    "trace_table",
]

#: The KERNAL's keyboard wait in BASIC's input loop: where a booted machine idles.
READY = 0xE5CD
#: The cycles a cold start may take to reach :data:`READY`.
BOOT_CYCLES = 5_000_000
#: The trace's sentinel when there is no idle loop: an address the run is taken never to decode.
NOWHERE = 0xFFFF
#: The I/O window the trace logs.
WINDOW = (mm.IO_BASE, mm.IO_LAST + 1)
#: The hardware vector each kind of interrupt is entered through.
VECTORS = {"nmi": mm.CPU_NMI_VECTOR, "irq": mm.CPU_IRQ_VECTOR}
_ROMS = ("basic", "chargen", "kernal")
_FORMS = ("zp", "zpx", "zpy", "abs", "absx", "absy", "indx", "indy", "ind")
_REG = {"STA": 1, "STX": 2, "STY": 3, "SAX": 4}
_PUSHES = {"PHA": 1, "PHP": 1, "JSR": 2, "BRK": 3}
_BASES = {mm.BASIC: mm.BASIC_BASE, mm.KERNAL: mm.KERNAL_BASE, mm.CHARGEN: mm.CHARGEN_BASE}
_INDEX = {"zp": None, "zpx": "x", "zpy": "y", "abs": None, "absx": "x", "absy": "y"}
_STATIC = ("zp", "abs")
_I = 0x04


class Call(NamedTuple):
    """A call the host makes from the idle loop: ``pc`` with ``a``, ``$01`` set to ``port``
    (None: as it is) and the interrupt flag set (``sei``) or as it is."""

    pc: int
    a: int = 0
    port: Optional[int] = None
    sei: bool = False


@lru_cache(maxsize=None)
def trace_table():
    """``vagrant_moses.smc.Tracer``'s opcode table from cloudchaymber's: the address form
    (bits 0-3), a data read (bit 4) or store (bit 5) there, the register a plain store stores
    (bits 6-8) and the bytes pushed (bits 9-10)."""
    t = np.zeros(256, "<u2")
    for op, (mn, mode) in OPCODES.items():
        data = mode in MEM_MODES and mn not in ("JSR", "JMP")
        read = data and (is_read(op) or is_rmw(op))
        store = data and (is_store(op) or is_rmw(op))
        flags = read << 4 | store << 5 | _REG.get(mn, 0) << 6 | _PUSHES.get(mn, 0) << 9
        if flags or mode == "ind":
            t[op] = flags | (_FORMS.index(mode) + 1 if mode in _FORMS else 0)
    return t.tobytes()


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
    run by a driver program until it idles at :data:`READY`.

    Raises:
      RuntimeError: the KERNAL does not reach :data:`READY` within :data:`BOOT_CYCLES`.
    """
    m = Machine(ntsc=ntsc, roms=roms)
    m.reset(
        _byte(m, roms, mm.CPU_RESET_VECTOR, 7) | _byte(m, roms, mm.CPU_RESET_VECTOR + 1, 7) << 8
    )
    out = m.run_program(Program(BOOT_CYCLES).run_to([READY]))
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


def _access(out, pc, op, addr):
    if is_read(op) or is_rmw(op):
        out[(pc, False)].add(addr)
    if is_store(op) or is_rmw(op):
        out[(pc, True)].add(addr)


class _Host:
    """One pass: enters ``calls`` from the idle loop at ``idle``, then ``every`` cycles calls
    ``repeat``; with a ``tracer``, traces calls, and idle time unless there is a ``repeat``."""

    # pylint: disable=too-many-instance-attributes,too-many-arguments,too-many-positional-arguments

    def __init__(self, m, start, idle, calls, repeat=None, every=0, rec=None, tracer=None):
        self.cont = start is None
        self.m, self.start, self.idle, self.calls = m, dict(start or {}), idle, list(calls)
        self.repeat, self.every, self.due = repeat, every, None
        self.rec, self.tr = rec, tracer
        self.fetches = defaultdict(set)
        self.accesses = defaultdict(set)
        self.entry_sp = defaultdict(set)
        self.entry_port = defaultdict(set)
        self.sites, self.stored, self.idling = set(), {}, idle is not None

    def arm(self, sites=(), stored=None):
        """Trap at ``sites`` and the idle loop; a static site is dropped once seen when every
        byte of it holds the only value ``stored`` (``{address: values}``) ever puts there."""
        self.sites, self.stored = set(sites), stored or {}
        if self.cont and self.tr is not None:
            self.tr.phase(smc.Tracer.CALL, self.m.mpu.sp)
        self._rearm(self.m)

    def fork(self, m, rec=None, tracer=None):
        """A host of the same calls on ``m``, which is where this one's machine is now: one
        that has left :data:`READY` continues the run as it is."""
        h = type(self).__new__(type(self))
        _Host.__init__(
            h, m, self.start or None, self.idle, self.calls, self.repeat, self.every, rec, tracer
        )
        h.due, h.idling = self.due, self.idling
        return h

    def _rearm(self, mc):
        if self.start:
            mc.set_trap(self.trap, frozenset({READY}))
            return
        idle = {self.idle} if self.idling else set()
        mc.set_trap(self.trap, frozenset(self.sites | idle))

    def _begin(self, mc):
        """Leave :data:`READY` for the start registers."""
        r = mc.mpu
        for addr, k in ((0, "port_dir"), (1, "port_data")):
            if k in self.start:
                self._write(addr, self.start.pop(k))
        pc = self.start.pop("pc")
        for k, v in self.start.items():
            setattr(r, k, v)
        r.pc = pc
        self.start = {}
        if self.tr is not None and self.idle is None:
            self.tr.phase(smc.Tracer.CALL, r.sp)
        self._rearm(mc)

    def _write(self, addr, value):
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
        if self.tr is not None:
            self.tr.phase(smc.Tracer.CALL, r.sp)

    def trap(self, mc):
        if self.start:
            self._begin(mc)
            return True
        pc = mc.mpu.pc
        if pc != self.idle:
            self._site(mc, pc)
            return False
        if self.tr is not None and self.repeat is not None:
            self.tr.phase(smc.Tracer.NONE)
        if self.calls:
            self._enter(mc, self.calls.pop(0))
            return True
        if self.repeat is None:
            if self.tr is not None:
                self.tr.phase(smc.Tracer.CALL, mc.mpu.sp)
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
        op = mc[pc]
        self.fetches[pc].add(op)
        mn, mode = OPCODES[op]
        if mode not in MEM_MODES or mn in ("JSR", "JMP") or mode in _STATIC:
            self._settle(mc, pc, mode)
        if mode not in MEM_MODES or mn in ("JSR", "JMP"):
            return
        r = mc.mpu
        lo = mc[(pc + 1) & 0xFFFF]
        if mode in _INDEX:
            index = 0 if _INDEX[mode] is None else getattr(r, _INDEX[mode])
            zp = mode.startswith("zp")
            base = lo if zp else lo | mc[(pc + 2) & 0xFFFF] << 8
            addr = (base + index) & (0xFF if zp else 0xFFFF)
        else:
            zp = (lo + r.x) & 0xFF if mode == "indx" else lo
            ptr = mc[zp] | mc[(zp + 1) & 0xFF] << 8
            addr = (ptr + r.y) & 0xFFFF if mode == "indy" else ptr
        _access(self.accesses, pc, op, addr)

    def _settle(self, mc, pc, mode):
        """Stop trapping ``pc`` when no store can change the instruction's bytes."""
        for k in range(MODE_LEN[mode]):
            a = (pc + k) & 0xFFFF
            if not self.stored.get(a, set()) <= {mc[a]}:
                return
        self.sites.discard(pc)
        self._rearm(mc)

    def go(self, end, desc=None, pbar=None):
        """Run to cycle ``end``, stopping at each paced call's due cycle; ``desc`` shows a bar,
        or ``pbar`` advances the caller's."""
        own = pbar is None and desc is not None
        if own:
            pbar = tqdm(total=end - self.m.cycle, desc=desc, unit="cyc", unit_scale=True)
        while self.m.cycle < end and not self.m.jammed:
            before = self.m.cycle
            due = self.due if self.due is not None and self.due > before else end
            self.m.run(min(due, end))
            self.m.stop = False
            if self.due is not None and self.m.cycle >= self.due:
                self.idling = True
                self._rearm(self.m)
            if pbar is not None:
                pbar.update(self.m.cycle - before)
        if own:
            pbar.close()


def _loop(m, idle):
    """Place the idle loop, a ``JMP`` to itself, at ``idle``."""
    m.ram[idle : idle + 3] = bytes([0x4C, idle & 0xFF, idle >> 8])


def observe(
    m, roms, cycles, calls=(), repeat=None, every=0, segments=(), regs=None, progress=False
):
    """:class:`~awhbitahl.trace.Facts` of ``m`` (booted, with ``roms``) leaving :data:`READY`
    for ``regs`` (``pc`` and any of ``a x y sp p port_dir port_data``) and running ``cycles``
    cycles; or making ``calls`` (:class:`Call`) from an idle loop placed outside ``segments``,
    then ``repeat`` every ``every`` cycles, traced (and idle time too without a ``repeat``)."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    idle = _idle(m, segments) if calls or repeat else None
    if idle is not None:
        _loop(m, idle)
        regs = {"pc": idle}
    return _observe(m, roms, cycles, _Host(m, regs, idle, calls, repeat, every), progress)


def _trace(m, end, proto, desc=None):
    """The native trace of a clone of ``m`` run by a fork of ``proto`` to cycle ``end``:
    ``(facts, host, clone)``."""
    first = m.clone()
    rec = smc.Recorder(first, bytes(first.ram), banked=True)
    tr = smc.Tracer(rec, trace_table(), NOWHERE if proto.idle is None else proto.idle, WINDOW)
    rec.begin()
    one = proto.fork(first, rec, tr)
    one.arm()
    one.go(end, desc)
    rec.finish()
    return tr.facts(), one, first


def _observe(m, roms, cycles, proto, progress):
    """:func:`observe` of ``m`` run ``cycles`` cycles by forks of the host ``proto``."""
    end = m.cycle + cycles
    f, one, first = _trace(m, end, proto, "trace" if progress else None)
    written = {a for a, _ in f.writes}
    bits = dict(f.banks)
    code = {
        s: {bytes(_byte(first, roms, (s + k) & 0xFFFF, b) for k in range(3)) for b in bits[s]}
        for s in f.starts
    }
    fixed = {
        s: next(iter(c))
        for s, c in code.items()
        if len(c) == 1 and not any((s + k) & 0xFFFF in written for k in range(3))
    }
    sites = {s for s in f.starts if s not in fixed or OPCODES[fixed[s][0]][1] not in _STATIC}
    accesses = defaultdict(set)
    for s, c in fixed.items():
        if OPCODES[c[0]][1] in _STATIC:
            _access(accesses, s, c[0], c[1] | (c[2] << 8 if OPCODES[c[0]][1] == "abs" else 0))
    two = proto.fork(m)
    two.arm(sites, {a: set(v) for a, v in f.writes})
    two.go(end, "sites" if progress else None)
    m.set_trap(None, set())
    entries = {}
    for b in {b for v in bits.values() for b in v}:
        for kind, vec in VECTORS.items():
            target = _byte(m, roms, vec, b) | _byte(m, roms, vec + 1, b) << 8
            if target in code:
                entries[target] = kind
    return Facts(
        starts=list(f.starts),
        edges=[tuple(e) for e in f.edges],
        writes={a: list(v) for a, v in f.writes},
        page1={p: [lo, hi] for p, lo, hi in f.page1},
        heights={a: list(v) for a, v in f.heights},
        entry_sp={a: sorted(v) for a, v in one.entry_sp.items()},
        banks={a: list(v) for a, v in f.banks},
        entry_port={a: sorted(map(list, v)) for a, v in one.entry_port.items()},
        fetches={s: sorted(two.fetches.get(s) or {c[0] for c in code[s]}) for s in f.starts},
        accesses={k: sorted(v | accesses[k]) for k, v in sorted((two.accesses | accesses).items())},
        entries=dict(sorted(entries.items())),
    )


def _placed(image, segments, roms, ntsc):
    m = boot(roms, ntsc)
    mem = np.frombuffer(bytes(image), np.uint8)
    for lo, hi in segments:
        m.ram[lo:hi] = mem[lo:hi].tobytes()
    return m


def run(image, entry, frames, segments, roms=None, ntsc=False, progress=False):
    """Facts of ``frames`` frames of a booted C64 with ``image``'s ``segments`` (``[lo, hi)``)
    placed, entered at ``entry`` from BASIC's idle state as ``SYS`` enters it."""
    roms = real_roms() if roms is None else roms
    m = _placed(image, segments, roms, ntsc)
    cycles = frames * frame_cycles(ntsc)
    return observe(m, roms, cycles, [Call(entry)], segments=segments, progress=progress)


def resume(image, regs, frames, roms=None, ntsc=False, progress=False):
    """Facts of ``frames`` frames of a booted C64 given ``image`` as its whole RAM and the CPU
    ``regs``: ``pc``, and any of ``a``, ``x``, ``y``, ``sp``, ``p``, ``port_dir``,
    ``port_data`` (else the booted machine's)."""
    roms = real_roms() if roms is None else roms
    m = boot(roms, ntsc)
    m.ram[0:0x10000] = bytes(image)[:0x10000]
    return observe(m, roms, frames * frame_cycles(ntsc), regs=regs, progress=progress)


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
    image, segments, entries, songs, frames, roms=None, ntsc=False, quiet=True, progress=False
):
    """Facts of a tune on a booted C64 with ``image``'s ``segments`` placed, per song (from 1):
    init with A the song less one, then play once a frame, for ``frames`` frames. ``entries``
    is ``((init, port), (play, port))`` (play None: none) with each one's ``$01``; ``quiet``
    masks the interrupts first (:func:`mask`, a PSID), else the KERNAL's run (an RSID)."""
    roms = real_roms() if roms is None else roms
    (init, init_port), (play_pc, play_port) = entries
    frame = frame_cycles(ntsc)
    out = Facts()
    for song in songs:
        m = _placed(image, segments, roms, ntsc)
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
    wrote to each SID register (none: 0), all ``uint8`` arrays."""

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


def _plan(image, entry, segments, roms, ntsc):
    """The :class:`_Plan` of a run entered at ``entry`` as ``SYS`` enters it with ``image``'s
    ``segments`` placed, or (``entry`` a dict of registers) resumed with ``image`` as RAM."""
    if isinstance(entry, dict):
        m = boot(roms, ntsc)
        m.ram[0:0x10000] = bytes(image)[:0x10000]
        return _Plan(m, dict(entry), None, [])
    m = _placed(image, segments, roms, ntsc)
    idle = _idle(m, segments)
    _loop(m, idle)
    return _Plan(m, {"pc": idle}, idle, [Call(entry)])


def _candidates(plan, total, progress):
    """``(starts, written)``: the instruction starts a run stores a byte other than the one it
    started with to, and the addresses it stores to as a mask."""
    f, _, _ = _trace(plan.m, plan.m.cycle + total, plan.host(plan.m), "trace" if progress else None)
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
        tr = smc.Tracer(rec, trace_table(), NOWHERE, window, facts=False)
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


def _total(frames, ntsc):
    return frames * frame_cycles(ntsc)


def states(
    image, entry, frames, segments=(), at=(Cut("end"),), roms=None, ntsc=False, progress=False
):
    """The :class:`RunState` at each :class:`Cut` (or :func:`cut` text) of ``at``, None for one
    the run never reaches, in a run of ``frames`` frames of a booted C64: entered at ``entry``
    as ``SYS`` enters it with ``image``'s ``segments`` (``[lo, hi)``) placed, as :func:`run`;
    or, ``entry`` a dict of registers, given ``image`` as its whole RAM, as :func:`resume`."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    roms = real_roms() if roms is None else roms
    cuts = [c if isinstance(c, Cut) else cut(c) for c in at]
    plan = _plan(image, entry, segments, roms, ntsc)
    total = _total(frames, ntsc)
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
    got = _replay(plan, sorted({w for w in want if w is not None}), (), progress)
    return [None if w is None else got[w][0] for w in want]


def stages(image, entry, frames, segments=(), roms=None, ntsc=False, progress=False):
    """The :class:`Stage` list of a run (as :func:`states` runs it): a stage starts at the run's
    start, then at each first execution of a byte the run wrote there since its start, or since
    the stage cut of the run of written bytes it lies in; an address cuts once."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    roms = real_roms() if roms is None else roms
    plan = _plan(image, entry, segments, roms, ntsc)
    total = _total(frames, ntsc)
    cand, wrote = _candidates(plan, total, progress)
    found, _, _, end = _cuts(plan, total, cand, (), (), progress, wrote)
    pcs = [plan.calls[0].pc if plan.calls else plan.regs["pc"]] + [p for p, _ in found]
    at = [0] + [c for _, c in found]
    got = _replay(plan, at, set(at), progress)
    out = []
    for k, (pc, c) in enumerate(zip(pcs, at)):
        stop = at[k + 1] if k + 1 < len(at) else end
        state, (m, proto) = got[c]
        facts = _observe(m, roms, stop - c, proto, progress)
        out.append(Stage(pc, c, stop, facts, state))
    return out
