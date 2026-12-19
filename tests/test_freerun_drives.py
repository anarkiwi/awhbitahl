"""awhbitahl.freerun's disk drives: a program opening drive 8's command channel finds the drive
only when one is attached, in the run, each clone, fork and replay the run makes."""

import numpy as np
import pytest
from progs import assemble
from vagrant_moses import roms as vroms
from vagrant_moses.images.d64 import D64
from vagrant_moses.images.disks import to_disk

from awhbitahl import freerun, peripherals

pytestmark = pytest.mark.skipif(
    not vroms.roms_available(tuple(vroms.DEFAULT_ROMS) + ("dos1541",)),
    reason="the real C64 or 1541 ROMs are unavailable",
)

# CLOSE 15, READST to $C103; run from $C200 once the program has copied it there.
BODY = """
.org $C200
body:
  LDA #15
  JSR $FFC3
  JSR $FFB7
  STA $C103
closed:
  RTS
"""
# OPEN 15,8,15,"I", READST to $C100, then the body copied to $C200 and run.
OPEN = """
.org $C000
start:
  LDA #15
  LDX #8
  LDY #15
  JSR $FFBA
  LDA #1
  LDX #lo(name)
  LDY #hi(name)
  JSR $FFBD
  JSR $FFC0
  JSR $FFB7
status:
  STA $C100
  LDX #{last}
copy:
  LDA body,X
  STA $C200,X
  DEX
  BPL copy
  JMP $C200
name:
  .byte $49
body:
  .byte {body}
end:
"""
FRAMES = 60
NOT_PRESENT = 0x80


@pytest.fixture(name="roms", scope="module")
def fixture_roms():
    return freerun.real_roms()


@pytest.fixture(name="drives", scope="module")
def fixture_drives():
    blank = D64(np.zeros((683, 256), np.uint8))
    return [(8, "1541", to_disk("d64", blank, progress=False))]


def _open():
    body, run_at = assemble(BODY, 0xC200)
    code = body[0xC200 : run_at["closed"] + 1]
    src = OPEN.format(last=len(code) - 1, body=", ".join("$%02X" % b for b in code))
    img, labels = assemble(src, 0xC000)
    return img, dict(labels, **run_at), [(0xC000, labels["end"])]


def test_open_finds_the_drive_only_when_attached(roms, drives):
    img, _, segments = _open()
    f = freerun.run(img, 0xC000, FRAMES, segments, roms, drives=drives)
    assert f.writes[0xC100] == [0] and f.writes[0xC103] == [0]
    bare = freerun.run(img, 0xC000, FRAMES, segments, roms)
    assert bare.writes[0xC100] == [NOT_PRESENT] and bare.writes[0xC103] == [NOT_PRESENT]
    again = freerun.run(img, 0xC000, FRAMES, segments, roms, drives=drives)
    assert again.to_dict() == f.to_dict() and again.io_beams == f.io_beams


def test_stages_fork_the_drive_mid_conversation(roms, drives):
    img, _, segments = _open()
    st = freerun.stages(img, 0xC000, FRAMES, segments, roms, drives=drives)
    assert [s.pc for s in st] == [0xC000, 0xC200]
    assert st[1].state.ram[0xC100] == 0 and st[1].facts.writes[0xC103] == [0]
    bare = freerun.stages(img, 0xC000, FRAMES, segments, roms)
    assert bare[1].state.ram[0xC100] == NOT_PRESENT
    assert bare[1].facts.writes[0xC103] == [NOT_PRESENT]


def test_states_and_who_writes_replay_the_drive(roms, drives):
    img, labels, segments = _open()
    at = ["pc=$C200", "pc=%d" % labels["closed"]]
    copied, closed = freerun.states(img, 0xC000, FRAMES, segments, at, roms, drives=drives)
    assert copied.ram[0xC100] == 0 and closed.ram[0xC103] == 0
    w = freerun.who_writes(img, 0xC000, FRAMES, 0xC100, 0xC103, segments, roms=roms, drives=drives)
    assert w.last[0xC100]["pc"] == labels["status"] and w.last[0xC100]["cycle"] < copied.cycle
    (stored,) = [r for r in w.log if r["addr"] == 0xC103]
    assert stored["value"] == 0 and copied.cycle < stored["cycle"] < closed.cycle
    (bare,) = freerun.states(img, 0xC000, FRAMES, segments, at[1:], roms)
    assert bare.ram[0xC103] == NOT_PRESENT and bare.cycle < closed.cycle


def test_resume_and_play_attach_the_drives(roms, drives):
    img, _, segments = _open()
    ram = bytearray(freerun.boot(roms).ram)
    for lo, hi in segments:
        ram[lo:hi] = img[lo:hi]
    f = freerun.resume(ram, {"pc": 0xC000}, FRAMES, roms, drives=drives)
    assert f.writes[0xC100] == [0]
    entries = ((0xC000, 0x37), (None, None))
    tune = freerun.play(img, segments, entries, [1], FRAMES, roms, drives=drives)
    assert tune.writes[0xC100] == [0] and tune.writes[0xC103] == [0]


@pytest.mark.parametrize(
    "bad", [(8, "1541"), (8, "1999", None), (12, "1541", None), (8, "1581", "disk")]
)
def test_a_drive_vagrant_moses_does_not_take_is_refused(roms, bad):
    img, _, segments = _open()
    with pytest.raises(ValueError):
        freerun.run(img, 0xC000, 1, segments, roms, drives=[bad])


def test_a_unit_attaches_once(roms):
    with pytest.raises(ValueError):
        peripherals.attach(freerun.boot(roms), [(8, "1541", None), (8, "1571", None)])
    m = peripherals.attach(freerun.boot(roms), [(9, "1571", None)])
    assert m.drives == [9]  # pylint: disable=no-member
