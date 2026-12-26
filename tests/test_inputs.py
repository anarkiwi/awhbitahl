"""The inputs of a played entry (docs/facts.md#inputs): the facts hold whatever each read of a
volatile byte answers, or the entry is refused by the instruction an answer decides."""

import numpy as np
import pytest
from jennings.devices.mpu6502 import MPU
from jennings.memory import NativeMemory
from progs import IO, assemble

from awhbitahl import runfacts, synth
from awhbitahl.layout import access_fields

CALLS = 24
TAIL = """
idx: .byte $00
cell: .byte $00
tab: .byte $01,$02,$03,$04
"""
#: Per program: its body, and of ``cell`` and ``patch + 1`` whether an answer reaches them.
FREE = {
    "flags unused": ("BIT $C020\nLDA #$05\nSTA {cell}\nSTA $C000", (False, False)),
    "written out": ("LDA $C020\nSTA $C001", (False, False)),
    "kept and written out": ("LDY {cell}\nSTY $C001\nLDA $C020\nSTA {cell}", (True, False)),
    "no bit left": ("LDA $C020\nAND #$00\nTAX\nLDA {tab},X\nSTA $C001", (False, False)),
    "other bits decide": (
        "LDA $C020\nAND #$F0\nORA #$01\nAND #$0F\nBNE on\nINC {cell}\non: STA $C001",
        (False, False),
    ),
    "overwritten": (
        "LDA $C020\nSTA {cell}\nLDA #$00\nSTA {cell}\nLDA {cell}\nBNE on\nSTA $C001\non: NOP",
        (True, False),
    ),
    "pushed and pulled": ("LDA $C020\nPHA\nPHP\nPLA\nPLA\nSTA $C001", (False, False)),
    "patched operand": ("LDA $C020\nSTA {patch + 1}\npatch: LDA #$00\nSTA $C001", (False, True)),
    "changed in place": ("INC $C020\nLDA #$00\nSTA $C001", (False, False)),
}
DECIDED = {
    "transfer": "LDA $C020\nAND #$01\nBNE on\nINC {cell}\non: NOP",
    "load": "LDA $C020\nAND #$03\nTAX\nLDA {tab},X\nSTA $C001",
    "store": "LDA $C020\nAND #$03\nTAX\nSTA {tab},X",
    "transfer, a call later": "LDA {cell}\nBNE on\nNOP\non: LDA $C020\nSTA {cell}",
    "transfer, by a count": "LDX {idx}\nINC {idx}\nCPX #$04\nBNE on\n"
    "BIT $C020\nBMI on\nNOP\non: NOP",
    "transfer, by the stack pointer": "TSX\nTXA\nLDX $C020\nTXS\nTAX\nTXS",
}


def _program(body):
    return assemble(f"play: {body}\nRTS\n{TAIL}")


def _drawn(img, pc, seed):
    """The accesses and edges of the calls with each read of the I/O page drawn."""
    rng, mpu = np.random.default_rng(seed), MPU(memory=NativeMemory(img))
    mpu.memory.subscribe_to_read(range(*IO), lambda addr: int(rng.integers(256)))
    logs, edges = [], set()
    for _ in range(CALLS):
        ran, log = mpu.run_to_rts_accesses(pc, 0, 10_000)
        at = np.asarray(ran.pc, np.int64)
        edges |= set(zip(at[:-1].tolist(), at[1:].tolist()))
        logs.append(np.asarray(log, np.int64))
    at, store, ea = access_fields(np.concatenate(logs))
    return set(zip(at.tolist(), store.astype(bool).tolist(), ea.tolist())), edges


@pytest.mark.parametrize("name", FREE)
def test_facts_hold_for_every_answer(name):
    body, reached = FREE[name]
    img, at = _program(body)
    facts = runfacts.certify([bytes(img)], at["play"], (IO,), calls=CALLS)
    held = {(q, w, a) for (q, w), ea in facts.accesses.items() for a in ea}
    for seed in range(8):
        assert _drawn(img, at["play"], seed) == (held, set(facts.edges))
    every = tuple(range(256))
    assert (facts.cells.get(at["cell"]) == every) is reached[0]
    assert (facts.fetches.get(at.get("patch", 0) + 1) == every) is reached[1]


@pytest.mark.parametrize("name", DECIDED)
def test_an_answer_deciding_an_address_or_transfer_is_refused(name):
    img, at = _program(DECIDED[name])
    with pytest.raises(runfacts.Unproven, match=rf"C020 decides the {name.split(',')[0]} at"):
        runfacts.certify([bytes(img)], at["play"], (IO,), calls=CALLS)


def test_every_call_claimed_still_refuses_inputs():
    img, at = _program(FREE["written out"][0])
    with pytest.raises(runfacts.Unproven, match="loads a volatile address"):
        runfacts.certify([bytes(img)], at["play"], (IO,))


@pytest.mark.parametrize("use, reached", [("", True), ("\nBIT $C020\nBMI on", False)])
def test_a_synthetic_run_reads_the_inputs_the_songs_read(use, reached):
    """A side only song data opens, past a read whose answer decides nothing there or does."""
    img, at = _program(
        f"BIT $C020\nLDX {{idx}}\nLDA {{tab}},X\nBPL on{use}\nSTA $C002\non: STA $C001\n"
        "INX\nTXA\nAND #$03\nSTA {idx}"
    )
    facts = runfacts.certify([bytes(img)], at["play"], (IO,), calls=CALLS)
    got = synth.synth([bytes(img)], at["play"], (IO,), facts, quiet=True)
    stores = {a for (_, store), ea in got.facts.accesses.items() if store for a in ea}
    assert (0xC002 in stores) is reached
