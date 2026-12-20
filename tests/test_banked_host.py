"""Host page maps and executable RAM underneath ROM."""

import pytest

from awhbitahl import banked, bankmap, runfacts


def test_banked_host():
    ram = bytearray(65536)
    ram[:2] = (7, 0)
    # JSR $8000; LDA $01; EOR #1; STA $01; RTS
    ram[0x1000:0x100A] = bytes.fromhex("20 00 80 a5 01 49 01 85 01 60")
    ram[0x8000:0x8002] = bytes.fromhex("ea 60")
    rom = bytearray(65536)
    rom[0x8000] = 0x60
    row = bytearray(256)
    row[128:160] = bytes([1]) * 32
    row[192:208] = bytes([2]) * 16
    machine = bankmap.from_pages(configs=[bytes(256), row], lut=[0, 1] * 4, rom=rom, pull=255)
    assert machine.io[1, 0xC000] == 4096
    facts = runfacts.certify([bytes(ram)], 0x1000, [], machine=machine)
    assert facts.bank_fetches[0x8000, 0] == {0xEA}
    assert facts.bank_fetches[0x8000, 1] == {0x60}
    assert facts.banks[0x8001] == {0}


@pytest.mark.parametrize(
    "change",
    [
        {"mask": 3},
        {"rom": b""},
        {"lut": [-1] * 8},
        {"configs": [bytes(255)]},
        {"configs": [bytes([1]) + bytes(255)]},
        {"configs": [bytes(255) + bytes([3])]},
    ],
)
def test_bad_map(change):
    config = dict(configs=[bytes(256)], rom=bytes(65536), lut=[0] * 8)
    with pytest.raises(ValueError):
        bankmap.from_pages(**(config | change))


def test_lifter_trace():
    ram = bytearray(65536)
    ram[:2] = (7, 1)
    ram[0x1000:0x1004] = bytes.fromhex("20 00 80 60")
    rom = bytearray(65536)
    rom[0x8000:0x8006] = bytes.fromhex("a9 42 8d 05 01 60")
    row = bytearray(256)
    row[128] = 1
    machine = bankmap.from_pages(configs=[row], lut=[0] * 8, rom=rom)
    got = banked.trace(ram, 0x1000, machine)
    assert got.starts == [0x1000, 0x1003, 0x8000, 0x8002, 0x8005]
    assert got.heights[0x8000] == [-2]
    assert got.heights[0x1003] == [0]
    assert got.page1 == {0x8002: [0x105, 0x105]}
    assert got.writes[0x105] == [0x42]
    assert got.banks[0x8000] == [1]
    assert got.entry_port == {0x1000: [[7, 1]]}
