"""The orbit of an entry on a machine of Python devices, run in Python over the jennings
``NativeMPU.step`` with every access of the devices' addresses answered by their methods: the
reference the native orbit and memo are tested against (docs/devices.md)."""

import importlib

from jennings.machine import DUMMY, NONE, timing


class _Reference:  # pylint: disable=too-many-instance-attributes
    """The calls of :func:`reference_orbit` on clones of ``machine``'s Python devices."""

    def __init__(self, mpu, machine):
        np = importlib.import_module("numpy")
        self.mpu, self.ram = mpu, np.frombuffer(mpu.memory, np.uint8)
        self.devs = [d.clone() for d in machine.devices]
        self.parts, self.where = [], {}
        for d, dev in enumerate(machine.devices):
            first = len(self.parts)
            for i, p in enumerate(dev.parts):
                self.parts.append(
                    (d, i, p, [first + q for q in range(len(dev.parts)) if p.deps >> q & 1])
                )
                for lo, hi in p.ranges:
                    self.where.update({a: len(self.parts) - 1 for a in range(lo, hi)})
        self.relevant = set()
        for q, (_, _, p, _) in enumerate(self.parts):
            if p.steals or p.schedules:
                self.relate(q)
        self.inputs = {a for _, _, p, _ in self.parts for lo, hi in p.inputs for a in range(lo, hi)}
        self.scheduler = next((d for d in self.devs if hasattr(d, "next_entry")), None)
        self.regs = next((d for d in self.devs if hasattr(d, "entry_regs")), None)
        self.period, self.next, self.k, self.offset = machine.period, machine.entry, 0, 0
        self.entered = machine.entry
        self.grew, self.shadow = False, {a: int(self.ram[a]) for a in self.where}
        self.inst = None

    def read(self, addr, t=None, flags=0):
        """A device read at cycle ``t``, or with none the proof's memory as ``leave`` reads it."""
        if t is None:
            return int(self.ram[addr])
        q = self.routed(addr)
        self.relate(q)
        return int(self.devs[self.parts[q][0]].read(addr, t, flags))

    def write(self, addr, v):
        """The proof's memory as ``leave`` writes it."""
        self.ram[addr] = v
        if addr in self.shadow:
            self.shadow[addr] = v

    def routed(self, addr):
        """The part ``addr`` reaches with the 6510 port as it is, or None."""
        q = self.where.get(addr)
        if q is None:
            return None
        bank = (int(self.ram[1]) | ~int(self.ram[0])) & 7
        return q if self.parts[q][2].banks >> bank & 1 else None

    def relate(self, q):
        """Make part ``q`` and its dependences relevant."""
        if q not in self.relevant:
            self.relevant.add(q)
            self.grew = True
            for r in self.parts[q][3]:
                self.relate(r)

    def state(self):
        """The devices' part of the next call's entry state."""
        out = b"".join(
            bytes(self.devs[d].canon(i, self.next))
            for q, (d, i, _, _) in enumerate(self.parts)
            if q in self.relevant
        )
        phased = self.scheduler is None and len(self.period) > 1
        return out + (bytes([self.k % len(self.period)]) if phased else b"")

    def enter(self):
        """A call enters."""
        t = self.next
        self.offset = t - self.mpu.processorCycles
        for d in self.devs:
            d.enter(t)
        self.entered = t
        if self.scheduler is None:
            self.next = t + self.period[self.k % len(self.period)]
        self.k += 1

    def leave(self):
        """A call returns, just past its final ``RTS``."""
        t = self.mpu.processorCycles + self.offset
        for d in self.devs:
            d.leave(t, self)
        if self.scheduler is not None:
            self.next = max(t, int(self.scheduler.next_entry(t)))

    def ready(self, t):
        """The first cycle from ``t`` every device lets a read go ahead on."""
        while True:
            u = t
            for d in self.devs:
                u = d.ready(u)
            if u == t:
                return t
            t = u

    def cycle(self, i):
        """The machine cycle of bus cycle ``i`` of the instruction."""
        inst = self.inst
        while inst["ci"] <= i:
            if not inst["tm"].writes >> inst["ci"] & 1:
                inst["t"] = self.ready(inst["t"])
            inst["at"], inst["t"], inst["ci"] = inst["t"], inst["t"] + 1, inst["ci"] + 1
        return inst["at"]

    def begin(self):
        """Before an instruction: its timing, and the dummy reads it makes."""
        mpu, ram = self.mpu, self.ram
        pc = mpu.pc
        op, tm = int(ram[pc]), timing(int(ram[pc]))
        idx = (0, mpu.x, mpu.y)[tm.index]
        b1, b2 = int(ram[(pc + 1) & 0xFFFF]), int(ram[(pc + 2) & 0xFFFF])
        base = {6: b1 | b2 << 8, 7: b1 | b2 << 8, 9: int(ram[b1]) | int(ram[(b1 + 1) & 0xFF]) << 8}
        base = base.get(tm.mode, 0)
        cross = bool((base ^ (base + idx)) & 0xFF00)
        t0 = mpu.processorCycles + self.offset
        self.inst = {"tm": tm, "op": op, "t": t0, "t0": t0, "ci": 0, "at": t0, "cross": cross}
        self.inst["old"] = None
        if tm.zdummy != NONE and self.routed(b1) is not None:
            self.read(b1, self.cycle(tm.zdummy), DUMMY)
        if tm.dummy != NONE and (not tm.dummy_cross or cross):
            a = base & 0xFF00 | (base + idx) & 0xFF
            if self.routed(a) is not None:
                self.read(a, self.cycle(tm.dummy), DUMMY)

    def slot(self, addr, write):
        """The bus cycle of the instruction's access of ``addr``."""
        mpu, inst = self.mpu, self.inst
        tm = inst["tm"]
        got = importlib.import_module("cloudchaymber.isa").addresses(
            self.ram, mpu.pc, mpu.x, mpu.y, mpu.sp, mpu.a
        )
        order = got["stack"] + got["ptr"]
        if addr in order and addr not in got["data"]:
            return tm.at[order.index(addr)]
        if write:
            return tm.at[-1]
        return tm.at[tm.data] + (tm.cross and inst["cross"] and not tm.rmw)

    def on_read(self, addr):
        """The read subscription: the device's byte where it answers."""
        if self.routed(addr) is None:
            return None
        v = self.read(addr, self.cycle(self.slot(addr, False)))
        self.inst["old"] = v
        return v

    def on_write(self, addr, v):
        """The write subscription: the device takes the byte where it answers."""
        q = self.routed(addr)
        if q is None:
            self.shadow[addr] = v
            return v
        dev, i = self.devs[self.parts[q][0]], self.slot(addr, True)
        if self.inst["tm"].rmw:
            dev.write(addr, self.inst["old"], self.cycle(i - 1), DUMMY)
        dev.write(addr, v, self.cycle(i), 0)
        return self.shadow[addr]

    def settle(self, n):
        """After an instruction of ``n`` cycles: the cycles stolen."""
        self.cycle(n - 1)
        return self.inst["t"] - self.inst["t0"] - n


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def reference_orbit(image, pc, acc, max_cycles, limit, machine, volatile=(), entries=None):
    """``(end, states, accesses, edges)`` of calls of ``pc`` on ``machine`` from the whole-memory
    ``image``, as ``NativeMPU.orbit(..., machine=)`` gives them over all RAM, run in Python
    over ``NativeMPU.step``; ``machine``'s devices must be Python objects. Each call's
    ``(A, X, Y, P)`` at entry is added to the set ``entries`` where one is given."""
    np = importlib.import_module("numpy")
    mem = importlib.import_module("jennings.memory").NativeMemory(bytes(image))
    native = importlib.import_module("jennings.devices.mpu6502")
    mpu, HOME = native.MPU(memory=mem), native.HOME
    ref = _Reference(mpu, machine)
    vol = {a for r in machine.volatile(volatile) for a in r}
    for a in ref.where:
        mem.subscribe_to_read([a], ref.on_read)
        mem.subscribe_to_write([a], ref.on_write)
    accesses, edges, call = set(), set(), {"volatile": False}

    def seen(addr, write):
        accesses.add(mpu.pc << 17 | write << 16 | addr)
        hit = addr in vol or addr in ref.inputs and ref.routed(addr) is not None
        call["volatile"] |= not write and hit

    mem.observe_data_access(lambda a: seen(a, 0), lambda a, v: seen(a, 1))
    states, end, held = 0, "open", set()
    for k in range(limit + 1):
        key = (bytes(np.frombuffer(mem, np.uint8)), ref.state())
        if key in held:
            end = "closed"
            break
        held.add(key)
        states += 1
        if k == limit:
            break
        ref.enter()
        start = mpu.sp
        for byte in (0x00, 0x01):
            mem[0x100 | mpu.sp] = byte
            mpu.sp = (mpu.sp - 1) & 0xFF
        mpu.a, mpu.pc = acc, pc
        if ref.regs is not None:
            mpu.a, mpu.x, mpu.y, mpu.p = bytes(ref.regs.entry_regs(ref.entered))
        if entries is not None:
            entries.add((mpu.a, mpu.x, mpu.y, mpu.p))
        stop = mpu.processorCycles + max_cycles + 1
        prev = None
        while mpu.sp <= start - 1 and mpu.processorCycles < stop:
            if prev is not None:
                edges.add(prev << 16 | mpu.pc)
            prev = mpu.pc
            ref.begin()
            before = mpu.processorCycles
            mpu.step()
            mpu.processorCycles += ref.settle(mpu.processorCycles - before)
        rose = mpu.sp > start - 1
        returned = (mpu.sp, mpu.pc) == (start, HOME)
        if returned:
            ref.leave()
        if ref.grew:
            held.clear()
            ref.grew = False
        if call["volatile"]:
            end = "volatile"
            break
        if mpu.jammed:
            end = "jam"
            break
        if not returned:
            end = "left" if rose else "cycles"
            break
    return end, states, sorted(accesses), sorted(edges)
