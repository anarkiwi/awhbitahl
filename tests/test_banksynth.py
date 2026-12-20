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
    for b, index, origin in ((7, 5, "song"), (5, 2, "synthetic")):
        key = (0x80D, False, b, 0, 0x3000 + index, 0x3000, index)
        assert src.record("bank_base", key)["origins"][0]["origin"] == origin
    store = (0x810, True, 5, 0, 0xD000, 0)
    assert src.record("bank_value", store)["left_out"] == "unproven store"
    assert store[:-1] not in synth.join(got.song, got).bank_values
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


def test_two_mutable_roots():
    image = state("a5fb 25fc d001 ea 60")
    got = solve(image)
    (run,) = got.runs
    assert run.side == (0x804, 0x807)
    assert [a for a, _, _ in run.changed] == [0xFB, 0xFC]
    assert run.state[0xFB] & run.state[0xFC]
    src = factsources.Sources(got)
    for pc, addr in ((0x800, 0xFB), (0x802, 0xFC)):
        key = (pc, False, 7, 0, addr, run.state[addr])
        row = src.record("bank_value", key)
        assert row["joined"] and row["origins"][0]["origin"] == "synthetic"
        assert len(row["origins"][0]["changed"]) == 2
    held = provenance.State("held", image, (), (0xFB,))
    fixed = synth.synth([held], ENTRY, (), got.song, machine=MAP, quiet=True)
    assert not fixed.runs and fixed.sides[0].outcome == "open"
    assert "incompatible" in fixed.sides[0].why


def test_joint_chain():
    image = bytearray(state("a5fb 05fc 05fd f001 ea 60"))
    image[0xFB:0xFE] = [24, 3, 129]
    (run,) = solve(bytes(image)).runs
    assert run.state[0xFB:0xFE] == bytes(3)


@pytest.mark.parametrize("setup", ["", "a905 8501"])
def test_fixed_carry_reason(setup):
    got = solve(state(setup + " 18 b001 ea 60"))
    (side,) = got.sides
    assert side.outcome == "unreachable"
    assert "C is 0" in side.why
    assert "flag ranges" in synth.explain(got, *side[:2]).decides


@pytest.mark.parametrize(
    "code", ["a200 a5fb 35fb 25fc d001 ea 60", "a000 a5fb 31f9 25fc d001 ea 60"]
)
def test_alias_with_second_input(code):
    data = bytearray(state(code))
    data[0xF9] = 0xFB
    image = bytes(data)
    got = solve(image)
    (run,) = got.runs
    assert run.side == (0x808, 0x80B)
    assert [a for a, _, _ in run.changed] == [0xFB, 0xFC]
    assert run.state[0xFB] & run.state[0xFC]


def test_guarded_edit():
    image = state("a5fb c5fc d005 a5fb d001 ea 60")
    got = solve(image)
    by = {r.side: r for r in got.runs}
    witness = by[0x808, 0x80B]
    assert witness.state[0xFB] == witness.state[0xFC] != 0
    assert (0x804, 0x806) in witness.facts.edges
    assert {p for p, _, _ in synth.explain(got, *witness.side).conditions} == {0x804, 0x808}


@pytest.mark.parametrize(
    "code,reason",
    [
        ("200c08 18 b001 ea 60 60", "unmodelled control"),
        ("8d0001 18 b001 ea 60", "stack or code store"),
        ("91fb 18 b001 ea 60", "indirect write"),
    ],
)
def test_unsupported_proof_is_open(code, reason):
    got = solve(state("a905 8501 " + code))
    (side,) = got.sides
    assert side.outcome == "open" and "no value roots" in side.why
    assert reason in side.why


def test_alias_conflict_never_supplies_two_values():
    got = solve(state("a200 a5fb 55fb d001 ea 60"))
    assert not got.runs
    assert got.sides[0].outcome == "open"
    assert "unresolved range proof" in got.sides[0].why
