"""Branches a coverage map saw go one way, and the coverage driver's instruction counter."""

import pytest

import awhbitahl.coverage
from awhbitahl.coverage import FALLTHRU, RETURN, TAKEN, CoverageMPU, call
from awhbitahl.coverage.report import one_way

# LDA $10 ; BEQ +2 ; LDX #1 ; LDY $11 ; BNE -2 (to itself) ; RTS
BRANCHES = [0xA5, 0x10, 0xF0, 0x02, 0xA2, 0x01, 0xA4, 0x11, 0xD0, 0xFE, 0x60]


def _covered(m10, m11=0):
    mpu = CoverageMPU()
    mpu.memory[0x1000 : 0x1000 + len(BRANCHES)] = BRANCHES
    mpu.memory[0x10], mpu.memory[0x11] = m10, m11
    call(mpu, 0x1000)
    return mpu


def test_one_way_names_the_untaken_target():
    mem = _covered(0).memory
    assert awhbitahl.coverage.one_way is one_way
    assert one_way(_covered(0).cov, mem) == {(0x1002, 0x1004), (0x1008, 0x1008)}
    assert one_way(_covered(1).cov, mem) == {(0x1002, 0x1006), (0x1008, 0x1008)}
    both = _covered(0).cov
    both |= _covered(1).cov
    assert one_way(both, mem) == {(0x1008, 0x1008)}
    bt = both.flags & (TAKEN | FALLTHRU)
    assert bt[0x1002] == TAKEN | FALLTHRU


def _poll(where):
    """LDA where ; CMP #$03 ; BNE -7 ; INC $10 ; LDA where ; RTS"""
    lo, hi = where & 0xFF, where >> 8
    return [0xAD, lo, hi, 0xC9, 0x03, 0xD0, 0xF9, 0xE6, 0x10, 0xAD, lo, hi, 0x60]


def _init_cover(mpu, init, song, where, steps=1_000_000):
    """An init driver with a counter at ``where`` advancing every 64 steps for polls."""
    sp = mpu.sp
    mpu._push_word((RETURN - 1) & 0xFFFF)
    mpu.a, mpu.pc = song, init
    for n in range(steps):
        mpu.memory[where] = n >> 6 & 0xFF
        mpu.step()
        if mpu.pc == RETURN and mpu.sp == sp:
            return
    raise RuntimeError(f"init ${init:04X} did not return")


def _poller(where):
    mpu = CoverageMPU()
    poll = _poll(where)
    mpu.memory[0x1000 : 0x1000 + len(poll)] = poll
    return mpu


def _state(mpu):
    c = mpu.cov
    return (
        bytes(mpu.memory),
        (mpu.a, mpu.x, mpu.y, mpu.sp, mpu.pc, mpu.p, mpu.processorCycles),
        c.flags.tobytes(),
        c.hits.tobytes(),
        c.edges,
        c.entries,
    )


@pytest.mark.parametrize("where, other", [(0x0300, 0x9F40), (0x9F40, 0x0300)])
def test_call_counter_is_the_init_cover_counter(where, other):
    ref, got = _poller(where), _poller(where)
    _init_cover(ref, 0x1000, 7, where)
    call(got, 0x1000, a=7, counter=(where, 64))
    assert _state(got) == _state(ref)
    assert got.a == 3 and got.memory[0x10] == 1 and got.cov.hits[0x1000] > 64
    assert got.memory[other] == 0
    plain = _poller(where)
    with pytest.raises(RuntimeError):
        call(plain, 0x1000, max_steps=1000)
    assert plain.memory[where] == 0
    elsewhere = _poller(where)
    with pytest.raises(RuntimeError):
        call(elsewhere, 0x1000, max_steps=1000, counter=(other, 1))
    assert elsewhere.memory[where] == 0 and elsewhere.memory[other] == 999 & 0xFF
    fast = _poller(where)
    call(fast, 0x1000, counter=(where, 1))
    assert fast.cov.hits[0x1000] < 4
