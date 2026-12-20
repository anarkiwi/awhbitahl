"""Cycle scheduling and call handling for free runs and their replays."""

from collections import defaultdict

from tqdm import tqdm
from vagrant_moses import kernal
from vagrant_moses import memmap as mm
from vagrant_moses import smc

_I = 0x04


def frame_cycles(ntsc=False):
    """CPU cycles in one video frame."""
    v = mm.video(ntsc)
    return v.lines * v.cycles_per_line


class Host:
    """One pass: enters ``calls`` from the idle loop at ``idle``, then ``every`` cycles calls
    ``repeat``; with a ``tracer``, traces calls, and idle time unless there is a ``repeat``.
    ``tick``, when set, is called every ``step`` cycles of :meth:`go`; ``hosted`` holds the
    host's own writes ``(cycle, address, value)``."""

    # pylint: disable=too-many-instance-attributes,too-many-arguments,too-many-positional-arguments

    def __init__(self, m, start, idle, calls, repeat=None, every=0, rec=None, tracer=None):
        self.cont = start is None
        self.m, self.start, self.idle, self.calls = m, dict(start or {}), idle, list(calls)
        self.repeat, self.every, self.due = repeat, every, None
        self.played, self.playing, self.goal = 0, False, None
        self.rec, self.tr = rec, tracer
        self.entry_sp = defaultdict(set)
        self.entry_port = defaultdict(set)
        self.sites, self.idling = set(), idle is not None
        self.phased, self.hosted, self.tick, self.step = [], [], None, 0
        self.watch, self.drives, self.copies = None, {}, None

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
        Host.__init__(
            h, m, self.start or None, self.idle, self.calls, self.repeat, self.every, rec, tracer
        )
        h.due, h.idling = self.due, self.idling
        h.played, h.playing = self.played, self.playing
        return h

    def _phase(self, mc, phase, sp=0):
        """Enter the trace's ``phase``, noting the cycle it opens or closes on."""
        if self.tr is not None:
            self.tr.phase(phase, sp)
            self.phased.append((mc.cycle, phase != smc.Tracer.NONE))
            if self.watch is not None and phase == smc.Tracer.CALL:
                self.watch.decode(mc)

    def _rearm(self, mc):
        if self.start:
            sites = frozenset({kernal.READY}) if mc.cart_state() is None else mc.WATCH_ALL
            mc.set_trap(self.trap, sites)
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
        if self.playing:
            self.played += 1
            self.playing = False
            if self.played == self.goal:
                mc.stop = True
                return False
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
        self.due += self.every(mc) if callable(self.every) else self.every
        self.playing = True
        self._enter(mc, self.repeat)
        return True

    def _site(self, mc, pc):
        """A trapped ``pc`` other than the idle loop's; a subclass's hook."""

    def go(self, end, desc=None, pbar=None, *, plays=None):
        """Run to ``end`` or until ``played`` reaches ``plays`` completed repeat calls.
        ``desc`` shows a bar, or ``pbar`` advances a caller's cycle bar."""
        self.goal = plays
        own = pbar is None and desc is not None
        counted = own and plays is not None
        if own:
            total = plays - self.played if counted else end - self.m.cycle
            pbar = tqdm(total=total, desc=desc, unit="call" if counted else "cyc", unit_scale=True)
        ticked = self.m.cycle
        while self.m.cycle < end and not self.m.jammed:
            if plays is not None and self.played >= plays:
                break
            before, done = self.m.cycle, self.played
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
                pbar.update(self.played - done if counted else self.m.cycle - before)
        if own:
            pbar.close()
