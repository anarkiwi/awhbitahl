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
    "READY",
    "boot",
    "frame_cycles",
    "mask",
    "observe",
    "play",
    "real_roms",
    "resume",
    "run",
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

    def __init__(self, m, start, idle, calls, repeat, every, rec=None, tracer=None):
        self.m, self.start, self.idle, self.calls = m, dict(start), idle, list(calls)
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
        self._rearm(self.m)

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

    def go(self, end, desc=None):
        """Run to cycle ``end``, stopping at each paced call's due cycle."""
        pbar = None
        if desc is not None:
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
        if pbar is not None:
            pbar.close()


def observe(
    m, roms, cycles, calls=(), repeat=None, every=0, segments=(), regs=None, progress=False
):
    """:class:`~awhbitahl.trace.Facts` of ``m`` (booted, with ``roms``) leaving :data:`READY`
    for ``regs`` (``pc`` and any of ``a x y sp p port_dir port_data``) and running ``cycles``
    cycles; or making ``calls`` (:class:`Call`) from an idle loop placed outside ``segments``,
    then ``repeat`` every ``every`` cycles, traced (and idle time too without a ``repeat``)."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    idle = _idle(m, segments) if calls or repeat else None
    if idle is not None:
        m.ram[idle : idle + 3] = bytes([0x4C, idle & 0xFF, idle >> 8])
        regs = {"pc": idle}
    first = m.clone()
    end = m.cycle + cycles
    rec = smc.Recorder(first, bytes(first.ram), banked=True)
    tr = smc.Tracer(rec, trace_table(), NOWHERE if idle is None else idle, WINDOW)
    rec.begin()
    one = _Host(first, regs, idle, calls, repeat, every, rec, tr)
    one.arm()
    one.go(end, "trace" if progress else None)
    rec.finish()
    f = tr.facts()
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
    two = _Host(m, regs, idle, calls, repeat, every)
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
