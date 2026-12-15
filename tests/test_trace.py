"""awhbitahl.trace: the facts two passes of a host driver observe, and the effective-address
evidence."""

import pytest
from cloudchaymber.isa import OPCODES, is_memory
from jennings.devices.mpu6502 import NativeMPU
from jennings.memory import NativeMemory
from progs import assemble

from awhbitahl import trace

# Counters, a voice record and its device registers, channel arrays, split tables, a pointer.
PROGRAM = """
play:
  INC $40
  BNE nc
  INC $41
nc:
  CLC
  LDA $42
  ADC #$30
  STA $42
  LDA $43
  ADC #$00
  STA $43
  LDX #14
voice:
  LDA $1800,X
  CLC
  ADC #1
  STA $1800,X
  LDA $1801,X
  ADC #0
  STA $1801,X
  LDA $1802,X
  STA $C000,X
  LDA $1803,X
  STA $C001,X
  LDA $1804,X
  STA $C002,X
  LDA $1805,X
  STA $C003,X
  INC $1806,X
  TXA
  SEC
  SBC #7
  TAX
  BPL voice
  LDX #2
chan:
  LDY $1900,X
  LDA flo,Y
  CLC
  ADC $1910,X
  STA $1920,X
  LDA fhi,Y
  ADC #0
  STA $1930,X
  LDA $1940,X
  ASL
  TAY
  LDA ptab,Y
  STA $FB
  LDA ptab+1,Y
  STA $FC
  LDY #2
rd:
  LDA ($FB),Y
  STA $C020,Y
  DEY
  BPL rd
  INC $1900,X
  LDA $1900,X
  AND #3
  STA $1900,X
  DEX
  BPL chan
  RTS
flo: .byte 1,2,3,4
fhi: .byte 5,6,7,8
ptab: .byte lo(d0),hi(d0),lo(d1),hi(d1)
d0: .byte 1,2,3
d1: .byte 4,5,6
"""

CHANNELS = {0x1940: 0, 0x1941: 1, 0x1942: 1, 0x1901: 1, 0x1902: 2}

# A split address table indexed by X feeding the pointer at $FB; parallel arrays $1A00/$1A80.
SPLIT = """
play:
  LDX $30
  INX
  CPX #3
  BNE ok
  LDX #0
ok:
  STX $30
  LDA tlo,X
  STA $FB
  LDA thi,X
  STA $FC
  LDY #0
  LDA ($FB),Y
  STA $1A00,X
  STA $1A80,X
  RTS
tlo: .byte lo(d0),lo(d1),lo(d2)
thi: .byte hi(d0),hi(d1),hi(d2)
d0: .byte 1
d1: .byte 2
d2: .byte 3
"""

# A push, a subroutine reading and rewriting the pushed byte through page 1, a pull, stores.
STACK = """
entry:
  PHA
jsr:
  JSR sub
pla:
  PLA
sta:
  STA $C000
ret:
  RTS
sub:
  TSX
peek:
  LDA $0103,X
poke:
  STA $0103,X
st20:
  STA $20
subret:
  RTS
"""

# A delay loop of 256 * 256 iterations.
DELAY = """
entry:
  LDY #0
outer:
  LDX #0
inner:
  DEX
  BNE inner
  DEY
  BNE outer
  RTS
"""

SPIN = """
entry:
  JMP entry
"""


def _ea_run(src, calls, init=None):
    img, lab = assemble(src)
    for a, v in (init or {}).items():
        img[a] = v
    play = lab["play"]
    return lab, trace.collect(img, lambda s: [s.call(play) for _ in range(calls)], ea=True)


def test_accesses_per_instruction():
    """Each memory instruction makes the data accesses the EA fold expects, in order."""
    for op, (_, md) in OPCODES.items():
        if trace._MODE[op] < 0:
            assert md not in trace.MODES or not is_memory(op)
            continue
        mem = NativeMemory(bytes(0x80) + b"\x00\x20" + bytes(0xF7E) + bytes([op, 0x80, 0x10, 0x60]))
        mpu = NativeMPU(memory=mem)
        seen = []
        mem.observe_data_access(on_read=seen.append, on_write=lambda a, v, s=seen: s.append(a))
        mpu.run_to_rts(0x1000, 0, 100)
        mem.observe_data_access()
        assert len(seen) == trace._K[op], (hex(op), md, seen)
        if md in ("indx", "indy"):
            assert seen[:2] == [0x80, 0x81], hex(op)


def test_ea_facts():
    lab, facts = _ea_run(PROGRAM, 40, CHANNELS)
    ea = facts.ea
    (rec,) = ea[lab["voice"]].values()
    assert rec["mode"] == "absx" and rec["n"] == 40 * 3
    assert trace.EA.strided(rec, "index").values() == [0, 7, 14]
    assert trace.EA.strided(rec, "base").values() == [0x1800]
    assert trace.EA.strided(rec, "addr").values() == [0x1800, 0x1807, 0x180E]
    (ind,) = ea[lab["rd"]].values()
    assert ind["mode"] == "indy" and trace.EA.strided(ind, "base").values() == [0xFB]
    assert trace.EA.strided(ind, "ptr").values() == [lab["d0"], lab["d1"]]
    assert trace.EA.strided(ind, "index").values() == [0, 1, 2]
    assert trace.EA.strided(rec, "ptr") is None
    (zp,) = ea[lab["play"]].values()
    assert zp["mode"] == "zp" and zp["n"] == 40 and set(zp) == {"mode", "n", "addr"}
    assert trace.EA.strided(zp, "addr").values() == [0x40]
    back = trace.Facts.loads(facts.dumps())
    assert back.ea == facts.ea and back.to_dict() == facts.to_dict()
    assert "ea" not in trace.Facts().to_dict()


def test_ea_bounded(monkeypatch):
    """The evidence is a fixed size per instruction however many calls ran."""
    monkeypatch.setattr(trace.EA, "LIMIT", 64)
    sizes = []
    for calls in (10, 10_000):
        _, facts = _ea_run(SPLIT, calls)
        sizes.append(
            {
                (pc, op): {k: v for k, v in r.items() if k != "n"}
                for pc, ops in facts.ea.items()
                for op, r in ops.items()
            }
        )
    assert sizes[0] == sizes[1]


def test_ea_empty():
    ea = trace.EA()
    ea.fold()
    assert not ea.records()


@pytest.mark.parametrize("ea", [False, True])
def test_stack_facts(ea):
    img, lab = assemble(STACK)
    facts = trace.collect(img, lambda s: [s.call(lab["entry"], a) for a in range(4)], ea=ea)
    (sp,) = facts.entry_sp[lab["entry"]]
    assert list(facts.entry_sp) == [lab["entry"]]
    want = {"entry": 0, "jsr": -1, "pla": -1, "sta": 0, "ret": 0}
    want |= {"sub": -3, "peek": -3, "poke": -3, "st20": -3, "subret": -3}
    assert facts.heights == {lab[k]: [h] for k, h in want.items()}
    assert facts.starts == sorted(lab[k] for k in want)
    assert facts.page1 == {lab[k]: [0x100 + sp, 0x100 + sp] for k in ("peek", "poke")}
    assert facts.writes[0x20] == facts.writes[0xC000] == [0, 1, 2, 3]
    assert [a for a in facts.writes if 0x100 <= a < 0x200] == [0x100 + sp]
    assert facts.writes[0x100 + sp] == [0, 1, 2, 3]
    pairs = [("entry", "jsr"), ("jsr", "sub"), ("subret", "pla"), ("pla", "sta"), ("sta", "ret")]
    assert {(lab[p], lab[q]) for p, q in pairs} <= set(facts.edges)
    assert all(p != lab["ret"] for p, _ in facts.edges)
    assert bool(facts.ea) == ea


def test_folds_between_calls():
    """Facts are the same whether the traced calls are folded once or several times."""
    img, lab = assemble(DELAY)
    one = trace.collect(img, lambda s: s.call(lab["entry"]))
    many = trace.collect(img, lambda s: [s.call(lab["entry"]) for _ in range(10)])
    assert many == one
    assert one.heights == {pc: [0] for pc in one.starts}
    assert (lab["inner"] + 1, lab["inner"]) in one.edges


def test_cycle_budget_ends_a_call():
    img, lab = assemble(SPIN)
    facts = trace.collect(img, lambda s: [s.call(lab["entry"]) for _ in range(2)], 1_000)
    assert facts.starts == [lab["entry"]] and facts.edges == [(lab["entry"], lab["entry"])]


def test_progress(capsys):
    img, lab = assemble(STACK)

    def calls(s):
        for a in range(4):
            s.call(lab["entry"], a)

    assert trace.collect(img, calls, progress=True, total=4) == trace.collect(img, calls)
    err = capsys.readouterr().err
    assert "facts trace" in err and "facts writes" in err


def test_session_untraced():
    """An untraced session runs calls on its own copy of the image and records nothing."""
    img, lab = assemble(STACK)
    s = trace.Session(img, 1_000, False, None)
    s.call(lab["entry"], 7)
    assert s.mem[0x20] == 7 and s.mem[0xC000] == 7 and img[0x20] == 0
    keys, edges = s.fold()
    assert not len(keys) and not len(edges) and not s.entry_sp


def test_facts_dict_roundtrip():
    f = trace.Facts(
        starts=[0x1000, 0x1002],
        edges=[(0x1000, 0x1002)],
        writes={0x20: [1, 2]},
        page1={0x1002: [0x1F0, 0x1F2]},
        heights={0x1000: [0], 0x1002: [-2, 0]},
        entry_sp={0x1000: [0xFD]},
        banks={0x1000: [5, 7]},
        entry_port={0x1000: [[0x2F, 0x37]]},
    )
    d = f.to_dict()
    assert "ea" not in d and trace.Facts.from_dict(d) == f
    assert trace.Facts.loads(f.dumps()) == f
    assert trace.Facts.from_dict({}) == trace.Facts()
    keyed = {k: {str(a): v for a, v in d[k].items()} for k in d if isinstance(d[k], dict)}
    assert trace.Facts.from_dict(d | keyed) == f
