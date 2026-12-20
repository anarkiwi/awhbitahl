"""Mapped branch closure and bank-specific witness provenance."""

import json

import pytest

from awhbitahl import banked, factsources, provenance, runfacts, synth

MAP = banked.Map({(7, 0xA000): b"\x05"}, {(7, 0xD000): 1})
ENTRY = 0x800


def state(code):
    mem = bytearray(65536)
    mem[:2] = (7, 7)
    mem[0xA000] = 2
    body = bytes.fromhex(code)
    mem[ENTRY : ENTRY + len(body)] = body
    return bytes(mem)


def solve(image, verify=None):
    song = runfacts.certify([image], ENTRY, (), machine=MAP)
    return synth.synth([image], ENTRY, (), song, machine=MAP, verify=verify, quiet=True)


def test_banked_witness():
    """One store hits output or RAM depending on the operand of the branch."""
    seen = []
    got = solve(state("ad0020 f004 a935 8501 ad00a0 aa bd0030 8d00d0 60"), seen.append)
    (run,) = got.runs
    assert seen == [run]
    assert run.side == (0x803, 0x805)
    assert run.changed == ((0x2000, 1, 1),)
    assert got.song.bank_accesses[0x80D, False, 7] == {0x3005}
    assert got.facts.bank_accesses[0x80D, False, 5] == {0x3002}
    assert got.facts.bank_fetches[0x809, 5] == {0xAD}
    assert synth.explain(got, *run.side).outcome == "closed"
    again = runfacts.certify([run.state], ENTRY, (), machine=MAP, calls=1)
    assert run.facts == again
    src = factsources.Sources(got)
    assert (
        src.record("bank_access", (0x809, False, 5, 0xA000))["origins"][0]["origin"] == "synthetic"
    )
    assert src.record("bank_access", (0x809, False, 7, 0xA000))["origins"][0]["origin"] == "song"
    assert src.record("bank_pc", (0x809, 5))["joined"]
    assert src.record("bank_fetch", (0x809, 5, 0xAD))["joined"]
    assert src.record("bank_access", (0x810, True, 5, 0xD000))["left_out"] == "unproven store"
    assert src.record("bank_access", (0x810, True, 7, 0xD000))["joined"]
    assert json.dumps(got.song.certificates)


def test_indexed_and_output():
    got = solve(state("a200 bd0020 f003 8d00d0 60"))
    assert got.runs[0].changed[0][0] == 0x2000
    assert synth.join(got.song, got).bank_accesses[0x807, True, 7] == {0xD000}


def test_fixed_mapping_and_volatile_refusal():
    rom = solve(state("ad00a0 d003 ad0020 60"))
    assert rom.sides[0].outcome == "open" and not rom.runs
    refused = solve(state("ad0020 f003 ad00d0 60"))
    assert "volatile read" in refused.sides[0].why
    assert not refused.facts.executed
    image = state("ad0020 f003 ad00a0 60")
    got = solve(image)
    fixed = provenance.State("fixed", image, (), (0x2000,))
    assert not synth.synth([fixed], ENTRY, (), got.song, machine=MAP).runs
    with pytest.raises(ValueError, match="requires"):
        synth.synth([image], ENTRY, (), got.song)
    with pytest.raises(ValueError, match="differs"):
        synth.synth([image], ENTRY, (), got.song, machine=banked.Map())
    with pytest.raises(ValueError, match="differs"):
        synth.synth([image], ENTRY, [(0xD000, 0xE000)], got.song, machine=MAP)


def test_bank_specific_state_provenance():
    image = state("ad00a0 60")
    other = bytes([7, 5]) + image[2:]
    song = runfacts.certify([image, other], ENTRY, (), machine=MAP)
    got = synth.synth([image, other], ENTRY, (), song, machine=MAP, quiet=True)
    src = factsources.Sources(got)
    for bank, label in ((7, "0"), (5, "1")):
        row = src.record("bank_access", (ENTRY, False, bank, 0xA000))
        assert [o["state"] for o in row["origins"]] == [label]


def test_multi_root_relation():
    got = solve(state("a5fb 45fc 45fd 45fe 45ff d001 ea 60"))
    (run,) = got.runs
    assert run.changed == ((0xFB, 1, 1),)
