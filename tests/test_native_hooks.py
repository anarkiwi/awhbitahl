"""The drivers on a memory with Python hooks call them as the jennings core does."""

import pytest
from jennings.devices.mpu6502 import MPU
from jennings.memory import NativeMemory
from test_components_parts import ram_at

from awhbitahl import components as C
from awhbitahl.native import mpu_of

PLAY = 0x1000
# LDA $D41B ; STA $10 ; LDA $D41C ; STA $11 ; INC $12 ; RTS
CODE = [0xAD, 0x1B, 0xD4, 0x85, 0x10, 0xAD, 0x1C, 0xD4, 0x85, 0x11, 0xE6, 0x12, 0x60]
CALLS = 6


class Stopped(Exception):
    """A hook's exception."""


class Log:
    """Read and write hooks that log each access in order; reads answer a count."""

    def __init__(self, fail_at=None):
        self.seen, self.fail_at = [], fail_at

    def read(self, addr):
        self.seen.append(("r", addr))
        if len(self.seen) == self.fail_at:
            raise Stopped(addr)
        return len(self.seen) & 0xFF

    def write(self, addr, value):
        self.seen.append(("w", addr, value))
        return value ^ 0xFF

    def attach(self, mem):
        mem.subscribe_to_read([0xD41B, 0xD41C], self.read)
        mem.subscribe_to_write([0x11], self.write)
        return self


def _reference(fail_at=None):
    mpu = MPU(memory=NativeMemory(bytes(ram_at(CODE, PLAY))))
    log = Log(fail_at).attach(mpu.memory)
    try:
        for _ in range(CALLS):
            mpu.run_to_rts(PLAY, 0, 1000)
    except Stopped:
        pass
    return log.seen, bytes(mpu.memory[0x10:0x13])


def test_a_census_calls_the_hooks_as_the_core_does():
    ran = C.Calls(ram_at(CODE, PLAY), PLAY)
    log = Log().attach(ran.machine.memory)
    ran.run(CALLS)
    seen, cells = _reference()
    assert log.seen == seen and len(seen) == 3 * CALLS
    assert bytes(ran.machine.memory[0x10:0x13]) == cells and cells[2] == CALLS


def test_the_first_exception_stops_the_run_and_the_mpu_keeps_its_state():
    ran = C.Calls(ram_at(CODE, PLAY), PLAY)
    log = Log(fail_at=5).attach(ran.machine.memory)
    with pytest.raises(Stopped):
        ran.run(CALLS)
    seen, cells = _reference(fail_at=5)
    assert log.seen == seen and len(seen) == 5
    assert bytes(ran.machine.memory[0x10:0x13]) == cells


def test_a_drive_that_raises_gives_back_registers_layout_and_the_ram_it_left():
    def raised(mpu, drive):
        mpu.memory.set_page(0xE, bytes([0xEA]) * 0x1000)
        Log(fail_at=5).attach(mpu.memory)
        with pytest.raises(Stopped):
            drive(mpu)
        return mpu.save_state(ram=False), bytes(mpu.memory[0:0x10000])

    def calls(mpu):
        for _ in range(CALLS):
            mpu.run_to_rts(PLAY, 0, 1000)

    ours = raised(
        mpu_of(NativeMemory(bytes(ram_at(CODE, PLAY)))),
        lambda m: m.trajectory(PLAY, 0, 1000, CALLS, [0x12]),
    )
    ref = raised(MPU(memory=NativeMemory(bytes(ram_at(CODE, PLAY)))), calls)
    assert ours == ref and ours[1][0x10:0x13] == bytes([4, 0xFF ^ 2, 1])


def test_data_observers_see_a_trajectory_as_the_core_does():
    def observed(mem):
        got = []
        mem.observe_data_access(
            on_read=lambda a: got.append(("load", a)),
            on_write=lambda a, v: got.append(("store", a, v)),
            reads=range(0x10, 0x13),
            writes=range(0x10, 0x13),
        )
        return got

    mem = NativeMemory(bytes(ram_at(CODE, PLAY)))
    got = observed(mem)
    stop, rows = mpu_of(mem).trajectory(PLAY, 0, 1000, CALLS, [0x12])
    ref = MPU(memory=NativeMemory(bytes(ram_at(CODE, PLAY))))
    want = observed(ref.memory)
    for _ in range(CALLS):
        ref.run_to_rts(PLAY, 0, 1000)
    assert stop == "sp" and rows[:, 0].tolist() == list(range(CALLS))
    assert got == want and len(got) == 4 * CALLS


def test_a_plain_memory_has_no_hooks_to_carry():
    mem = NativeMemory(bytes(ram_at(CODE, PLAY)))
    assert mem.hooks() is None
    stop, rows = mpu_of(mem).trajectory(PLAY, 0, 1000, 2, [0x12])
    assert stop == "sp" and rows[:, 0].tolist() == [0, 1] and mem[0x12] == 2
