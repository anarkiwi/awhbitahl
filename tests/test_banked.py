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


def test_independent_banked_segments():
    # Each part indexes a table and returns the registers to a fixed boundary state.
    left = "a9 00 85 01 e6 10 a6 10 e0 03 90 04 a2 00 86 10 bd 00 a0 a2 00 a9 07 85 01 c9 07"
    right = "e6 11 a6 11 e0 05 90 04 a2 00 86 11 bd 00 a0 a2 00 a9 07 c9 07 60"
    ram = _state(left + " " + right)
    cut = 0x800 + len(bytes.fromhex(left))
    roms = {(7, 0xA000): b"table"}
    machine = banked.Map(roms, cut=cut)
    with pytest.raises(runfacts.Unproven):
        runfacts.certify([ram], 0x800, (), machine=banked.Map(roms), limit=6)
    joint = runfacts.certify([ram], 0x800, (), machine=banked.Map(roms))
    parts = runfacts.certify([ram], 0x800, (), machine=machine, limit=6)
    assert parts.certificates[0]["repeats"] == [3, 1]
    assert parts.bank_accesses == joint.bank_accesses
    assert parts.bank_fetches == joint.bank_fetches
    assert parts.edges == joint.edges
    assert banked.trace(ram, 0x800, machine, limit=6) == banked.trace(ram, 0x800, banked.Map(roms))
    # A read across the cut couples the two counters.
    ram[cut : cut + 2] = bytes.fromhex("a5 10")
    ram[cut + 2 : cut + 2 + len(bytes.fromhex(right))] = bytes.fromhex(right)
    with pytest.raises(runfacts.Unproven):
        runfacts.certify([ram], 0x800, (), machine=machine, limit=6)
    assert runfacts.certify([ram], 0x800, (), machine=machine).certificates[0]["repeat"] == 1


@pytest.mark.parametrize(
    "code, cut",
    [
        ("60", 0x900),
        ("a2 02 ca d0 fd 60", 0x802),
        ("a5 20 49 01 85 20 a9 00 60", 0x806),
        ("a5 20 49 01 85 20 60", 0x800),
    ],
)
def test_split_requires_stable_boundary(code, cut):
    state = _state(code)
    machine = banked.Map(cut=cut)
    facts = runfacts.certify([state], 0x800, (), machine=machine)
    assert facts.certificates[0]["method"] == "banked"
    assert banked.trace(state, 0x800, machine) == banked.trace(state, 0x800, banked.Map())


def test_upper_port_bits_are_observable_only_on_read_or_lifter_entry():
    state = _state("a9 17 85 01 60")
    state[0] = 255
    state[0x1FE] = 1
    machine = banked.Map()
    got = runfacts.certify([state], 0x800, (), machine=machine, limit=1)
    assert got.certificates[0]["repeat"] == 0
    assert banked.trace(state, 0x800, machine).entry_port[0x800] == [[255, 7], [255, 23]]

    code = bytes.fromhex("a6 01 bd 00 20 a2 00 a9 17 85 01 60")
    state[0x800 : 0x800 + len(code)] = code
    got = runfacts.certify([state], 0x800, (), machine=machine, limit=2)
    assert got.bank_accesses[0x802, False, 7] == {0x2007, 0x2017}
    assert got.certificates[0]["repeat"] == 1


def test_measure_prefix_and_repeat():
    ram = _state("ad 00 a0 85 fb 60")
    machine = banked.Map({(7, 0xA000): b"\x05"})
    prefix = banked.measure(ram, 0x800, machine, 1)
    assert prefix.calls == 1 and prefix.repeat is None and prefix.logs == []
    assert prefix.cycles == 4 + 3 + 6
    assert prefix.accesses[0x800, False, 7] == {0xA000}
    assert prefix.fetches[0x803, 7] == {0x85}
    assert prefix.starts == {0x800, 0x803, 0x805}
    full = banked.measure(ram, 0x800, machine, 8, trace_calls=1)
    assert (full.calls, full.repeat) == (2, 1)
    assert full.cycles == 2 * prefix.cycles
    assert full.logs == [[(0x800 << 17) | 0xA000, (0x803 << 17) | 0x100FB]]
    with pytest.raises(runfacts.Unproven):
        banked.measure(ram, 0x800, machine, 1, max_cycles=1)


def test_banked_slots():
    ram = _state("a003 b1fb 91fb e6fb 60")
    ram[0xFB:0xFD] = [0xFD, 0x20]
    ram[0x2100] = 42
    got = runfacts.certify([ram], 0x800, (), machine=banked.Map(), calls=1)
    for pc, store in ((0x802, False), (0x804, True)):
        assert got.bank_values[pc, False, 7, 0, 0xFB] == {0xFD}
        assert got.bank_values[pc, False, 7, 1, 0xFC] == {0x20}
        assert got.bank_values[pc, store, 7, 2, 0x2100] == {42}
        assert got.bank_bases[pc, store, 7, 2, 0x2100] == {(0x20FD, 3)}
    assert got.bank_values[0x806, False, 7, 0, 0xFB] == {0xFD}
    assert got.bank_values[0x806, True, 7, 1, 0xFB] == {0xFE}


def test_indexed_wrap_and_pointer_x():
    ram = _state("a203 b5ff bdfeff a1f8 60")
    ram[0xFB:0xFD] = [0x12, 0x34]
    got = runfacts.certify([ram], 0x800, (), machine=banked.Map(), calls=1)
    assert got.bank_bases[0x802, False, 7, 0, 2] == {(0xFF, 3)}
    assert got.bank_bases[0x804, False, 7, 0, 1] == {(0xFFFE, 3)}
    assert got.bank_bases[0x807, False, 7, 2, 0x3412] == {(0xFB, 0x3412)}


def test_mapped_indirect():
    ram = _state("a5 01 49 02 85 01 6c ff a0")
    ram[0xA0FF], ram[0xA000] = 0x10, 0x08
    ram[0x810] = ram[0x812] = 0x60
    machine = banked.Map({(7, 0xA0FF): b"\x12", (7, 0xA000): b"\x08"})
    got = runfacts.certify([ram], 0x800, (), machine=machine)
    assert got.bank_jumps == {(0x806, 5, 0xA0FF): {0x810}, (0x806, 7, 0xA0FF): {0x812}}
