"""Exact port-switched ROM and I/O orbits."""

import pytest

from awhbitahl import banked, runfacts


def _state(hexcode):
    ram = bytearray(65536)
    ram[0:2] = [7, 7]
    code = bytes.fromhex(hexcode)
    ram[0x800 : 0x800 + len(code)] = code
    return ram


def test_toggle():
    ram = _state("ad 00 a0 aa bd 00 20 a5 01 49 01 85 01 60")
    ram[0xA000] = 2
    machine = banked.Map({(7, 0xA000): b"\x05"})
    facts = runfacts.certify([ram], 0x800, (), machine=machine)
    assert facts.banks[0x800] == {6, 7}
    assert facts.bank_accesses[0x804, False, 7] == {0x2005}
    assert facts.bank_accesses[0x804, False, 6] == {0x2002}
    assert facts.accesses[0x804, False] == {0x2005, 0x2002}
    assert facts.bank_fetches[0x800, 7] == {0xAD}
    assert facts.certificates[0]["repeat"] is not None
    for count in (1, [1]):
        single = runfacts.certify([ram], 0x800, (), calls=count, machine=machine)
        assert single.executed == facts.executed
        assert single.banks[0x800] == {7}
        assert single.accesses[0x804, False] == {0x2005}
    with pytest.raises(runfacts.Unproven, match="limit"):
        runfacts.certify([ram], 0x800, (), limit=1, machine=machine)


def test_under_rom_and_output():
    ram = _state("a9 02 8d 00 a0 8d 00 d0 a9 00 85 01 ae 00 a0 bd 00 d0 60")
    machine = banked.Map({(7, 0xA000): b"\x05"}, {(7, 0xD000): 1})
    got = runfacts.certify([ram], 0x800, (), machine=machine)
    assert got.accesses[0x80F, False] == {0xD002}
    assert got.bank_accesses[0x805, True, 7] == {0xD000}
    ram[0x800:0x804] = bytes.fromhex("ad 00 d0 60")
    with pytest.raises(runfacts.Unproven, match="volatile"):
        runfacts.certify([ram], 0x800, (), machine=machine)


def test_ddr_fetch():
    ram = _state("a9 00 85 01 85 00 4c 00 a0")
    got = runfacts.certify([ram], 0x800, (), machine=banked.Map({(7, 0xA000): b"\x60"}))
    assert got.bank_fetches[0xA000, 7] == {0x60}
    assert (0x806, 0xA000) in got.edges


@pytest.mark.parametrize(
    "machine",
    [banked.Map(pull=0), banked.Map({(7, 1): b"x"}), banked.Map({(7, 3): b"x"}, {(7, 3): 1})],
)
def test_invalid(machine):
    with pytest.raises(ValueError):
        runfacts.certify([_state("60")], 0x800, (), machine=machine)
