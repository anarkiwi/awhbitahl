"""awhbitahl.freerun: observed facts of programs, snapshots and tunes on a booted C64."""

import json

import dejennings as dj
import pytest
from cloudchaymber.isa import OPCODES
from progs import assemble
from vagrant_moses import roms as vroms

from awhbitahl import freerun, trace
from awhbitahl.coverage.listing import facts_oracle

pytestmark = pytest.mark.skipif(
    not vroms.roms_available(), reason="the real C64 ROMs are unavailable"
)

# An IRQ handler through the KERNAL, an indexed table read and a store into its own opcode.
PROGRAM = """
.org $C000
start:
  SEI
  LDA #lo(irq)
  STA $0314
  LDA #hi(irq)
  STA $0315
  CLI
loop:
  LDX count
  LDA tab,X
  INC count
  LDA flip
  EOR #$20
  STA flip
flip:
  NOP
  JMP loop
irq:
  INC $D020
  LDA $DC0D
  JMP $EA31
count:
  .byte 0
tab:
  .byte 1,2,3,4
"""


@pytest.fixture(name="roms", scope="module")
def fixture_roms():
    return freerun.real_roms()


def _program():
    img, labels = assemble(PROGRAM, 0xC000)
    return img, labels, [(0xC000, labels["tab"] + 4)]


def test_run_enters_like_sys_and_sees_interrupts_and_sites(roms):
    img, labels, segments = _program()
    f = freerun.run(img, 0xC000, 20, segments, roms)
    assert {labels["start"], labels["loop"], labels["irq"]} <= set(f.starts)
    assert f.entries[0xFF48] == "irq"
    assert (labels["irq"] + 6, 0xEA31) in f.edges
    assert f.accesses[(labels["loop"] + 3, False)] == list(
        range(labels["tab"], labels["tab"] + 256)
    )
    assert f.accesses[(labels["irq"], True)] == [0xD020]
    assert f.fetches[labels["flip"]] == [0xCA, 0xEA]
    assert f.fetches[labels["start"]] == [0x78]
    assert f.entry_sp == {0xC000: [0xF1]}
    assert f.banks[labels["loop"]] == [7]
    assert sorted(set(f.writes[labels["flip"]])) == [0xCA, 0xEA]


def test_resume_takes_the_snapshot_s_registers_and_its_ram_vectors(roms):
    img, labels = assemble(
        """
.org $C000
go:
  STA $0400
  STX $0401
  STY $0402
spin:
  JMP spin
irq:
  INC $0410
  LDA $DC0D
  RTI
""",
        0xC000,
    )
    img[0xFFFE:0x10000] = labels["irq"].to_bytes(2, "little")
    regs = {"pc": labels["go"], "a": 0x11, "x": 0x22, "y": 0x33, "sp": 0xF0, "p": 0x20}
    f = freerun.resume(img, regs | {"port_dir": 0x2F, "port_data": 0x35}, 3, roms)
    assert f.writes[0x400] == [0x11] and f.writes[0x401] == [0x22] and f.writes[0x402] == [0x33]
    assert {labels["go"], labels["spin"], labels["irq"]} <= set(f.starts)
    assert f.banks[labels["go"]] == [5]
    assert f.entries == {labels["irq"]: "irq"}
    assert len(f.writes[0x410]) >= 2


def test_play_calls_init_per_song_then_play_once_a_frame(roms):
    img, labels = assemble(
        """
.org $1000
init:
  STA $1100
  RTS
play:
  LDX $1100
  LDA tab,X
  INC $1101
  RTS
tab:
  .byte 7,8,9
""",
        0x1000,
    )
    segments = [(0x1000, labels["tab"] + 3)]
    entries = ((labels["init"], 0x37), (labels["play"], 0x35))
    f = freerun.play(img, segments, entries, [1, 3], 10, roms)
    assert f.writes[0x1100] == [0, 2]
    assert f.accesses[(labels["play"] + 3, False)] == [labels["tab"], labels["tab"] + 2]
    assert len(f.writes[0x1101]) == 10
    assert f.entry_port[labels["play"]] == [[0x2F, 0x35]]
    assert f.entry_port[labels["init"]] == [[0x2F, 0x37]]
    assert set(f.starts) == {
        labels["init"],
        labels["init"] + 3,
        *(labels["play"] + k for k in (0, 3, 6, 9)),
    }


def test_facts_round_trip_union_and_oracle(roms):
    img, labels, segments = _program()
    f = freerun.run(img, 0xC000, 5, segments, roms)
    back = trace.Facts.loads(f.dumps())
    assert back.fetches == f.fetches and back.accesses == f.accesses and back.entries == f.entries
    assert "fetches" not in trace.Facts(starts=[1]).to_dict()
    g = trace.Facts(
        starts=[0x10], edges=[(0x10, 0x12)], fetches={labels["flip"]: [0x60]},
        page1={labels["loop"]: [0x1F0, 0x1F1]}, entry_port={0x10: [[0, 0]]},
    )  # fmt: skip
    u = f.union(g)
    assert u.fetches[labels["flip"]] == [0x60, 0xCA, 0xEA] and 0x10 in u.starts
    assert (0x10, 0x12) in u.edges and u.page1[labels["loop"]] == [0x1F0, 0x1F1]
    assert u.entry_port[0x10] == [[0, 0]] and u.entries == f.entries
    o = facts_oracle(f)
    assert isinstance(o, dj.Oracle) and o.entries == frozenset({0xFF48})
    assert o.fetches[labels["flip"]] == frozenset({0xCA, 0xEA})
    lst = dj.descend(dj.Image().place(0xC000, bytes(img[0xC000 : labels["tab"] + 4])), oracle=o)
    assert labels["irq"] in lst.insns
    json.dumps(f.to_dict())


def test_trace_table_forms_and_effects():
    t = freerun.trace_table()
    entry = {mn + "/" + md: int.from_bytes(t[2 * op : 2 * op + 2], "little")
             for op, (mn, md) in OPCODES.items()}  # fmt: skip
    assert entry["STA/abs"] == 4 | 1 << 5 | 1 << 6
    assert entry["LDA/indy"] == 8 | 1 << 4
    assert entry["INC/zpx"] == 2 | 1 << 4 | 1 << 5
    assert entry["JMP/ind"] == 9
    assert entry["JSR/abs"] == 4 | 2 << 9
    assert entry["NOP/impl"] == 0


def test_boot_reaches_ready_and_frames():
    assert freerun.frame_cycles() == 312 * 63 and freerun.frame_cycles(True) == 263 * 65
    m = freerun.boot(freerun.real_roms())
    assert m.mpu.pc == freerun.READY
