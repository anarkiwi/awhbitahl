"""awhbitahl.freerun's copy provenance: a block copy to screen RAM, one to the RAM under I/O and
one through ``TAX``/``TXA`` are runs of ``Facts.copies``; a block decrypted in place with the
stack pointer as key, and one transformed with ``EOR``, are not."""

import numpy as np
import pytest
from progs import assemble
from vagrant_moses import roms as vroms

from awhbitahl import copies, freerun
from awhbitahl.trace import Facts

pytestmark = pytest.mark.skipif(
    not vroms.roms_available(), reason="the real C64 ROMs are unavailable"
)

TRICKS = """
.org $C000
start:
  SEI
  LDX #8
plain:
  LDA blk1,X
  STA $0400,X
  DEX
  BPL plain
  LDA #$34
  STA $01
  LDX #5
under:
  LDA blk2,X
  STA $D000,X
  DEX
  BPL under
  LDA #$37
  STA $01
  LDY #3
moved:
  LDA blk3,Y
  TAX
  TXA
  STA $0500,Y
  DEY
  BPL moved
  LDY #3
xored:
  LDA blk4,Y
  EOR #$5A
  STA $0600,Y
  DEY
  BPL xored
  JSR decr
done:
  JMP done
decr:
  TSX
  STX $FB
  LDY #3
key:
  LDA enc,Y
  EOR $FB
  STA enc,Y
  DEY
  BPL key
  RTS
blk1:
  .byte 1,2,3,4,5,6,7,8,9
blk2:
  .byte 10,11,12,13,14,15
blk3:
  .byte 16,17,18,19
blk4:
  .byte 20,21,22,23
enc:
  .byte 24,25,26,27
end:
"""


@pytest.fixture(name="tricks", scope="module")
def fixture_tricks():
    img, labels = assemble(TRICKS, 0xC000)
    return freerun.run(img, 0xC000, 2, [(0xC000, labels["end"])]), labels


def _to(f, lo, hi):
    """The runs of ``f`` whose destination is in ``lo..hi``."""
    return [r for r in f.copies if lo <= r[0] <= hi]


def test_block_copies_are_runs(tricks):
    f, labels = tricks
    assert _to(f, 0x0400, 0x04FF) == [[0x0400, labels["blk1"], 9, False]]
    assert _to(f, 0x0500, 0x05FF) == [[0x0500, labels["blk3"], 4, False]]
    assert f.copies_dropped == 0


def test_a_copy_to_ram_under_io_is_flagged(tricks):
    f, labels = tricks
    assert _to(f, 0xD000, 0xDFFF) == [[0xD000, labels["blk2"], 6, True]]
    assert f.for_bank(4).copies == [[0xD000, labels["blk2"], 6, True]]


def test_transformed_bytes_are_not_copies(tricks):
    f, labels = tricks
    assert not _to(f, 0x0600, 0x06FF)
    assert not _to(f, labels["enc"], labels["enc"] + 3)
    srcs = {s + i for _, s, n, _ in f.copies for i in range(n)}
    assert not srcs & set(range(labels["blk4"], labels["end"]))


def test_copies_round_trip(tricks):
    f, _ = tricks
    back = Facts.loads(f.dumps())
    assert back.copies == f.copies and back == f
    assert "copies" not in Facts().to_dict() and "copies_dropped" not in Facts().to_dict()
    old = f.to_dict()
    del old["copies"]
    back = Facts.from_dict(old)
    assert not back.copies and back.copies_dropped == 0
    assert Facts.from_dict({"copies_dropped": 3}).to_dict()["copies_dropped"] == 3


def test_union_merges_per_destination():
    a = Facts(copies=[[0x0400, 0x1000, 4, False]], copies_dropped=1)
    b = Facts(copies=[[0x0404, 0x1004, 2, False], [0x0402, 0x2000, 1, False]], copies_dropped=2)
    u = a.union(b)
    assert u.copies == [[0x0400, 0x1000, 6, False], [0x0402, 0x2000, 1, False]]
    assert u.copies_dropped == 3
    assert a.union(Facts()).copies == a.copies
    assert not Facts().union(Facts()).copies


def test_runs_split_where_under_io_or_the_step_changes():
    dst = np.array([0xCFFE, 0xCFFF, 0xD000, 0x10, 0x11, 0x12])
    src = np.array([0x2000, 0x2001, 0x2002, 0x30, 0x31, 0x40])
    under = (dst >= 0xD000) & (dst <= 0xDFFF)
    keys = copies._keys(dst, src, under)  # pylint: disable=protected-access
    got = copies.runs(np.concatenate([keys, keys[:2]]))
    assert got == [
        [0x10, 0x30, 2, False],
        [0x12, 0x40, 1, False],
        [0xCFFE, 0x2000, 2, False],
        [0xD000, 0x2002, 1, True],
    ]
    assert sorted(copies.pairs(got).tolist()) == sorted(keys.tolist())
    assert copies.runs([]) == [] and copies.pairs([]).size == 0


class _Copy:
    src_bank = None
    pc = 0

    def __init__(self, cycle, dst, src, chip="ram", src_chip="ram"):
        self.cycle, self.dst, self.src, self.chip, self.src_chip = cycle, dst, src, chip, src_chip
        self.under_io = chip == "ram" and 0xD000 <= dst <= 0xDFFF


class _Machine:
    """A stand-in for the native machine's copy recorder, its log given."""

    def __init__(self, log, dropped=0):
        self.log, self.dropped, self.armed = list(log), dropped, None

    def copies_arm(self, limit):
        self.armed = limit

    def copies(self, take=False):
        out = self.log
        if take:
            self.log = []
        return out

    def copies_dropped(self):
        return self.dropped

    def copies_disarm(self):
        self.armed = None


def test_recorder_keeps_memory_copies_at_live_cycles_and_counts_drops():
    m = _Machine(
        [
            _Copy(10, 0x400, 0x1000),
            _Copy(11, 0x401, 0x1001),
            _Copy(12, 0xD020, 0x1002, chip="vic"),
            _Copy(13, 0x402, 0xDC01, src_chip="cia1"),
            _Copy(14, 0x403, 0xE000, src_chip="kernal"),
            _Copy(99, 0x404, 0x1004),
        ],
        dropped=5,
    )
    rec = copies.Recorder(m, live=lambda c: c < 50, limit=7)
    assert m.armed == 7
    rec.take()
    m.log = [_Copy(15, 0x400, 0x1000)]
    got = rec.close()
    assert got["copies"] == [[0x400, 0x1000, 2, False], [0x403, 0xE000, 1, False]]
    assert got["copies_dropped"] == 5 and not got["cart_copies"]
    assert m.armed is None


@pytest.mark.parametrize("pc, source", [(0xFB41, 0xBD), (0xF51C, 0xA4)])
def test_copy_under_kernal_loader(pc, source):
    """The same store from RAM beneath the KERNAL is a program copy."""
    image, labels = assemble(f"""
.org $C000
  SEI
  LDA #$34
  STA $01
  LDA ${source:02X}
  JMP ${pc:04X}
end:
.org ${pc:04X}
  STA $0400
done:
  JMP done
""")
    facts = freerun.run(image, 0xC000, 1, [(0xC000, labels["end"]), (pc, labels["done"] + 3)])
    assert [0x0400, source, 1, False] in facts.copies


def test_union_keeps_distinct_sites_and_projects_copies():
    first = [[0x400, 0x1000, 2, False]]
    second = [[0x402, 0x1002, 2, False]]
    left = Facts(copies=first, copy_pcs={(0x8000, 7): first}, cart_copies={(0x8000, 1): first})
    right = Facts(
        copies=second,
        copy_pcs={(0x8000, 7): second, (0x8000, 4): second},
        cart_copies={(0x8000, 1): second, (0x8000, 0): second},
    )
    merged = left.union(right)
    assert merged.copy_pcs[0x8000, 7] == [[0x400, 0x1000, 4, False]]
    assert merged.cart_copies == {(0x8000, 1): [[0x400, 0x1000, 4, False]], (0x8000, 0): second}
    assert merged.for_bank(4).copies == second
    assert not merged.for_bank(6).copies
    assert merged == Facts.loads(merged.dumps())
