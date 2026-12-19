"""The shared low-level layouts: flat images, value bitsets, keys, registers and tables."""

import numpy as np
import pytest
from cloudchaymber.isa import OPCODES, RMW_MNEMONICS, is_memory, is_rmw, pack_status

from awhbitahl import layout as L
from awhbitahl.native import REG, least_period, repeat_of


def test_flat_keeps_the_address_space_of_a_longer_buffer():
    image = bytearray(range(256)) * 300
    got = L.flat(image)
    assert isinstance(got, bytes) and len(got) == 0x10000
    assert got[0x1234] == 0x34 and got[-1] == 0xFF
    assert L.flat(b"\x01\x02") == b"\x01\x02"


def test_bitsets_decode_little_endian_values():
    raw = bytearray(64)
    raw[0] = 0b0000_0101
    raw[31] = 0x80
    raw[32 + 1] = 0x01
    bits = L.bitsets(bytes(raw))
    assert bits.shape == (2, 256)
    assert np.flatnonzero(bits[0]).tolist() == [0, 2, 255]
    assert np.flatnonzero(bits[1]).tolist() == [8]
    assert L.byte_sets(bytes(raw)) == [{0, 2, 255}, {8}]
    assert not L.byte_sets(b"")


def test_access_keys_round_trip():
    assert L.access_key(0x1234, 1, 0xD418) == 0x1234 << 17 | 1 << 16 | 0xD418
    accesses = {(0x1000, False): frozenset({0x20, 0xFFFF}), (0x1003, True): frozenset({0})}
    keys = np.array(sorted(L.access_keys(accesses)), np.uint64)
    assert keys.tolist() == [0x1000 << 17 | 0x20, 0x1000 << 17 | 0xFFFF, 0x1003 << 17 | 1 << 16]
    pcs, store, addr = L.access_fields(keys)
    assert pcs.tolist() == [0x1000, 0x1000, 0x1003]
    assert store.tolist() == [0, 0, 1] and addr.tolist() == [0x20, 0xFFFF, 0]
    assert L.accesses_of(keys) == accesses
    assert L.access_fields(0xFFFF << 17 | 0xABCD) == (0xFFFF, 0, 0xABCD)


def test_edge_keys_round_trip():
    a, b = np.array([0x1000, 0xFFFF], np.uint32), np.array([0x1002, 0x0000], np.uint32)
    keys = L.edge_key(a, b)
    assert keys.tolist() == [0x1000_1002, 0xFFFF_0000]
    assert L.edges_of(keys) == [(0x1000, 0x1002), (0xFFFF, 0)]
    assert L.edge_key(2, 3) == 0x20003


def test_register_tables_match_their_literal_definitions():
    assert L.FLAG_BITS == {"c": 0, "z": 1, "i": 2, "d": 3, "v": 6, "n": 7}
    assert L.STATE_REGS == (1, 2, 8, 9, 10, 11, 13, 14)
    assert L.ROOT_REGS == {
        "X": REG + 1,
        "Y": REG + 2,
        "C": REG + 8,
        "Z": REG + 9,
        "I": REG + 10,
        "D": REG + 11,
        "V": REG + 13,
        "N": REG + 14,
    }
    assert list(L.TAINT_REGS.items()) == [
        (REG + 1, ("x", None)),
        (REG + 2, ("y", None)),
        (REG + 8, ("p", 0)),
        (REG + 9, ("p", 1)),
        (REG + 10, ("p", 2)),
        (REG + 11, ("p", 3)),
        (REG + 13, ("p", 6)),
        (REG + 14, ("p", 7)),
    ]


def test_flag_bits_place_each_flag_as_pack_status_does():
    for name, bit in L.FLAG_BITS.items():
        reg = [0] * 16
        reg[next(i for i, n in L.REGISTER_NAMES.items() if n.lower() == name)] = 1
        assert pack_status(reg) == 1 << bit


def test_opcode_tables_match_their_former_definitions():
    assert L.NO_DATA == ("imm", "impl", "acc", "rel")
    rmw = {"ASL", "LSR", "ROL", "ROR", "INC", "DEC", "SLO", "RLA", "SRE", "RRA", "ISC", "DCP"}
    assert RMW_MNEMONICS == rmw
    modes = ("zp", "abs", "zpx", "zpy", "absx", "absy", "indx", "indy")
    k = np.ones(256, np.int64)
    for op, (_, md) in OPCODES.items():
        if md in modes and is_memory(op):
            k[op] = (2 if md in ("indx", "indy") else 0) + (2 if is_rmw(op) else 1)
            assert L.N_ACC[op] == k[op], hex(op)
    assert L.N_ACC[0xB1] == 3 and L.N_ACC[0xFE] == 2 and L.N_ACC[0xEA] == 0
    assert L.INDEXES[0xBD] and L.INDEXES[0x91] and not L.INDEXES[0xAD]


def test_first_repeat_finds_the_first_row_seen_before():
    rows = np.array([[1, 2], [3, 4], [5, 6], [3, 4], [1, 2]], np.uint8)
    assert L.first_repeat(rows) == (1, 2)
    assert L.first_repeat(rows[:3]) is None
    assert L.first_repeat(np.asfortranarray(rows[:, ::-1])) == (1, 2)


@pytest.mark.parametrize("seed", range(4))
def test_first_repeat_agrees_with_a_row_scan(seed):
    rows = np.random.default_rng(seed).integers(0, 3, (30, 2)).astype(np.uint8)
    seen, want = {}, None
    for j, row in enumerate(map(bytes, rows)):
        if row in seen:
            want = (seen[row], j - seen[row])
            break
        seen[row] = j
    assert L.first_repeat(rows) == want


def test_least_period_is_the_least_shift_a_column_equals_itself_by():
    rng = np.random.default_rng(1)
    for _ in range(2000):
        n = int(rng.integers(1, 200))
        col = np.resize(rng.integers(0, 3, int(rng.integers(1, 40))).astype(np.uint8), n)
        if rng.random() < 0.3:
            col[rng.integers(0, n)] ^= 1
        want = next((p for p in range(1, n // 2 + 1) if np.array_equal(col[:-p], col[p:])), None)
        assert least_period(col) == want


def test_repeat_of_is_the_first_repeat_that_holds_on():
    rng = np.random.default_rng(2)
    for _ in range(500):
        n, w = int(rng.integers(2, 60)), int(rng.integers(1, 4))
        rows = rng.integers(0, 3, (n, w)).astype(np.uint8)
        masks = [int(m) for m in rng.integers(1, 4, w)]
        cut = rows & np.array(masks, np.uint8)
        first = L.first_repeat(cut)
        want = None
        if first is not None and np.array_equal(cut[first[0] : -first[1]], cut[sum(first) :]):
            want = first
        cols = [np.ascontiguousarray(rows[:, c]) for c in range(w)]
        assert repeat_of(cols, masks) == want
    assert repeat_of([], []) == (0, 1)
