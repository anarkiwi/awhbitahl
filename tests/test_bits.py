"""Bit-level feed: a feed location's bits no address, control transfer or such bit depends on
take no part in a certificate's repeat, and verify checks that they do not."""

import numpy as np
import test_components as T

from awhbitahl import components as C

PLAY = T.PLAY

#: A byte counted up every call whose two low bits alone choose a table entry.
MASKED = """
    inc n
    lda n
    and #3
    tax
    lda tab,x
    sta $0400
    rts
n   !byte 0
tab !byte 1, 2, 3, 4
"""


def test_bit_masks_follow_dependences_to_a_fixed_point():
    site = (PLAY << 2 | 0) << 26 | 0x10 << 8 | 0x01
    rows = 0x02 << 0  # bit 0 of $10 depends on bit 1 of $11
    got = {
        "bit_sites": np.array([site], np.uint64).tobytes(),
        "bit_deps": np.array([0x10 << 32 | 0x11], np.uint64).tobytes(),
        "bit_rows": np.array([rows], np.uint64).tobytes(),
    }
    assert C.bit_masks(got, (0x10, 0x11, 0x12)) == {0x10: 0x01, 0x11: 0x02, 0x12: 0}
