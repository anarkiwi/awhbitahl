import io
from collections import defaultdict
from pathlib import Path

import coverage
import numpy as np
import pytest
from cloudchaymber import vsa
from cloudchaymber.vsa.smc import Writer, analyze
from helpers import assemble_image, play_songs

from awhbitahl.coverage import (
    EXEC,
    FALLTHRU,
    RETURN,
    TAKEN,
    CoverageMap,
    CoverageMPU,
    CoverageVM,
    call,
)
from awhbitahl.coverage.elf import line_starts, load_elf
from awhbitahl.coverage.obligations import (
    check,
    obligation_rows,
    obligations,
    write_obligations,
)
from awhbitahl.coverage.report import held, write_data

ELF = Path(__file__).parent / "fixtures" / "sequencer" / "sequencer.bin.elf"
ORG = 0x0800
HANDLERS = ("fx_off", "fx_vibrato", "fx_slide", "fx_pulse")


class _RecVM(CoverageVM):
    __slots__ = ("trace", "writes", "moves")

    def __init__(self, mem_bytes, cov=None):
        super().__init__(mem_bytes, cov)
        self.trace, self.writes, self.moves = set(), set(), set()

    def _wr(self, addr, val, sz):
        for i in range(sz):
            self.writes.add((self.cur_pc, (addr + i) & 0xFFFF, (val >> (8 * i)) & 0xFF))
        CoverageVM._wr(self, addr, val, sz)

    def step(self, pc, cache, lifter):
        self.trace.add((pc, self.mem[pc], tuple(self.reg)))
        nxt = CoverageVM.step(self, pc, cache, lifter)
        self.moves.add((pc, nxt))
        return nxt


class _RecMPU(CoverageMPU):
    VM = _RecVM


@pytest.fixture(scope="module", name="fixture")
def _fixture():
    mem, syms = load_elf(ELF)
    mpus, cov = play_songs(mem, syms, mpu_class=_RecMPU)
    smc = analyze(mem, {syms["init"]: {"a": {0, 1}}, syms["play"]: {}}, **cov.oracle())
    return mem, syms, smc, [mpu._vm for mpu in mpus], cov


def test_fixture_dynamic_within_static(fixture):
    _, _, smc, runs, _ = fixture
    names = {"a": 0, "x": 1, "y": 2, "sp": 3, "c": 8, "z": 9, "i": 10, "d": 11, "v": 13, "n": 14}
    code = {
        (pc + k) & 0xFFFF
        for pc, ops in smc.starts.items()
        for op in ops
        for k in range(vsa.template(op).len)
    }
    edges = smc.edges | {(a, t) for a, ts in smc.unresolved_transfers.items() for t in ts}
    for vm in runs:
        for pc, op, reg in vm.trace:
            assert op in smc.starts[pc]
            for n, i in names.items():
                assert reg[i] in smc.regs[pc][n], (hex(pc), n)
        for pc, addr, val in vm.writes:
            if addr in code:
                cell = smc.cells[addr]
                assert pc in cell.writers and val in cell.values
        assert vm.moves <= edges


def test_fixture_cells(fixture):
    mem, syms, smc, runs, _ = fixture
    observed = defaultdict(set)
    for vm in runs:
        for _, addr, val in vm.writes:
            observed[addr].add(val)
    cases = {
        syms["seq_rd"] + 1: syms["next_pattern"] + 3,
        syms["seq_rd"] + 2: syms["next_pattern"] + 9,
        syms["pat_rd"] + 1: syms["fetch"] + 3,
        syms["pat_rd"] + 2: syms["fetch"] + 9,
        syms["outw"] + 1: syms["voice"] + 3,
    }
    assert set(smc.cells) == set(cases)
    for addr, writer in cases.items():
        cell = smc.cells[addr]
        assert cell.writers == {writer: True} and cell.classes == {"addr"}
        assert cell.data_dependent and observed[addr] | {int(mem[addr])} <= cell.values
    rts = syms["dispatch"] + 14
    assert {syms[h] for h in HANDLERS} <= smc.unresolved_transfers[rts]
    assert not smc.unresolved_stores and not smc.unresolved_opcodes
    lines = line_starts(ELF, mem)
    assert set(smc.starts) <= set(lines)


def test_fixture_indexed_stores_per_voice(fixture):
    _, syms, smc, _, _ = fixture
    voices = {syms["frq_lo"] + k for k in range(3)}
    stores = [pc for pc, w in smc.writers.items() if w.targets == voices]
    assert {syms["voice"] + 32, syms["snap"] + 3} <= set(stores)
    for h, cell in (("fx_slide", "slide"), ("fx_pulse", "pulse"), ("fx_vibrato", "vib_depth")):
        assert smc.writers[syms[h]].targets == {syms[cell] + k for k in range(3)}
    assert smc.writers[syms["outw"]].targets == {
        0xB400 + r + y for r in (0, 7, 14) for y in (0, 1, 3, 4, 5, 6)
    }


def test_fixture_unseeded(fixture):
    mem, syms, smc, _, _ = fixture
    entries = {syms["init"]: {"a": {0, 1}}, syms["play"]: {}}
    unseeded = analyze(mem, entries | {syms[h]: {} for h in HANDLERS})
    lines = set(line_starts(ELF, mem))
    after = syms["dispatch"] - 6
    assert set(smc.starts) == lines and set(unseeded.starts) == lines - {after, after + 3}
    assert {syms[h] for h in HANDLERS} <= unseeded.unresolved_transfers[syms["dispatch"] + 14]


def test_jsr_push_overwrites_stack_code():
    mem, lb = assemble_image(["LDX #$81", "TXS", "jsr:", "JSR $0900", "JMP $0180"])
    mem[0x0900] = 0x60
    mem[0x0182:0x0185] = [0x4C, 0x85, 0x01]
    mem[0x0185:0x0188] = [0x4C, 0x85, 0x01]
    smc = analyze(mem, [ORG])
    jsr = lb["jsr"]
    assert smc.writers[jsr] == Writer(frozenset({0x0180, 0x0181}), frozenset({0x05, 0x08}))
    assert smc.starts[0x0180] == {0x05} and smc.cells[0x0180].writers == {jsr: False}
    mpu = CoverageMPU(memory=mem.tolist(), pc=ORG)
    while mpu.pc != 0x0185:
        mpu.step()
    assert {(jsr, 0x0180, 0x0180), (jsr, 0x0181, 0x0180)} <= mpu.cov.defuse
    assert (0x0180, 0x0805) in mpu.cov.variants and check(smc, mpu.cov) == []


def _held(smc, cov):
    return [(ob, held(rows, cov).any()) for ob, rows in obligation_rows(smc)]


def _percent(path, cov, work):
    data = work / ".cov6502"
    write_data(cov, str(path), data_file=str(data))
    rc = work / "rc"
    rc.write_text("[run]\nplugins = awhbitahl.coverage.plugin\nbranch = True\n")
    c = coverage.Coverage(data_file=str(data), config_file=str(rc))
    c.load()
    return c.report(morfs=[str(path)], file=io.StringIO())


def test_fixture_obligations(fixture, tmp_path):
    mem, syms, smc, _, cov = fixture
    obs = obligations(smc)
    assert {(o.kind, o.cell) for o in obs} == {("def", a) for a in smc.cells}
    assert all(h for _, h in _held(smc, cov))
    labels = {syms[n] + k: "%s+%d" % (n, k) for n in ("seq_rd", "pat_rd", "outw") for k in (1, 2)}
    path = write_obligations(smc, tmp_path / "smc.txt", labels)
    text = path.read_text()
    assert "seq_rd+1" in text and "written by $%04X" % (syms["voice"] + 3) in text
    assert _percent(path, cov, tmp_path) == 100.0
    init = CoverageMap()
    for song in (0, 1):
        mpu = CoverageMPU(memory=mem.tolist())
        call(mpu, syms["init"], a=song)
        init |= mpu.cov
    missing = {ob.writer for ob, h in _held(smc, init) if not h}
    assert missing == {syms["fetch"] + 3, syms["fetch"] + 9, syms["voice"] + 3}
    assert _percent(path, init, tmp_path) == 40.0


def test_fixture_check_and_roundtrip(fixture, tmp_path):
    _, syms, smc, _, cov = fixture
    assert check(smc, cov) == []
    cell = syms["outw"] + 1
    wrong = smc.cells[cell]._replace(writers={}, values=frozenset({0}))
    bad = smc._replace(cells={**smc.cells, cell: wrong})
    found = check(bad, cov)
    assert ("writer", syms["voice"] + 3, cell) in found
    assert {f[3] for f in found if f[0] == "value"} == {7, 14}
    cov.save(tmp_path / "run")
    loaded = CoverageMap.load(tmp_path / "run.npz")
    assert loaded == cov and loaded.variants and loaded.defuse and loaded.image.any()
    np.savez(
        tmp_path / "old",
        flags=cov.flags,
        hits=cov.hits,
        edges=np.zeros((0, 2)),
        entries=np.zeros((0, 2)),
    )
    old = CoverageMap.load(tmp_path / "old.npz")
    assert not old.variants and not old.defuse and not old.image.any()


def _toggle():
    mem, _ = assemble_image(
        [
            "CMP #$00",
            "BEQ $080B",
            "LDA #$20",
            "STA $0811",
            "BNE $0810",
            "LDA #$28",
            "STA $0811",
            "JMP $0830",
        ]
    )
    mem[0x0820] = mem[0x0828] = 0x60
    return mem


def test_toggle_variant_obligations(tmp_path):
    mem = _toggle()
    smc = analyze(mem, [ORG])
    obs = obligations(smc)
    assert [(o.kind, o.writer, o.value) for o in obs] == [
        ("def", 0x0806, -1),
        ("def", 0x080D, -1),
        ("value", -1, 0x20),
        ("value", -1, 0x28),
    ]
    mpu = CoverageMPU(memory=mem.tolist())
    call(mpu, ORG, a=1)
    one = [h for _, h in _held(smc, mpu.cov)]
    assert one == [True, False, True, False]
    path = write_obligations(smc, tmp_path / "toggle.txt")
    assert _percent(path, mpu.cov, tmp_path) == 50.0
    call(mpu, ORG, a=0)
    assert all(h for _, h in _held(smc, mpu.cov)) and check(smc, mpu.cov) == []
    assert _percent(path, mpu.cov, tmp_path) == 100.0


def test_image_variant_obligation():
    mem, _ = assemble_image(["LDA #$40", "STA $0807", "RTS", "LDA #$07", "RTS"])
    smc = analyze(mem, [ORG, 0x0806])
    assert smc.cells[0x0807].variants == {0x07, 0x40}
    mpu = CoverageMPU(memory=mem.tolist())
    call(mpu, 0x0806)
    assert [h for _, h in _held(smc, mpu.cov)] == [False, True, False]
    call(mpu, ORG)
    call(mpu, 0x0806)
    assert all(h for _, h in _held(smc, mpu.cov))
