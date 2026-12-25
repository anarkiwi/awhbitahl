# pylint: disable=protected-access
"""The situations of a routine with a class per call: their accesses, entries and keys."""

import numpy as np
import progs as W
import pytest

from awhbitahl import synth
from awhbitahl.layout import access_key
from awhbitahl.native import REG, Need

#: Each call counts on, copies a table span as long as its count, and past 200 stores a flag.
SPAN = """
play:  inc cnt
       ldx cnt
loop:  lda tab,x
       sta buf,x
       dex
       bne loop
       lda cnt
       cmp #200
       bcc done
high:  sta flag
done:  rts
cnt:   .byte 0
flag:  .byte 0
.org $2000
tab:   .byte 0
.org $3000
buf:   .byte 0
"""
CALLS = 256
#: The classes whose count reaches :data:`SPAN`'s flag store: counts 200 to 255.
HIGH = list(range(199, 255))


@pytest.fixture(scope="module", name="span")
def fixture_span():
    img, labels = W.assemble(SPAN, 0x1000)
    return synth._censused("s", bytes(img), labels["play"], CALLS), labels


def test_a_situation_per_call_each_access_in_five_bytes(span):
    src, _ = span
    n = int(src.ends[-1])
    assert len(src.situations) == CALLS and n > 64 * CALLS
    assert [a.dtype for a in (src.pcs, src.store, src.addr)] == [np.uint16, bool, np.uint16]
    assert sum(a.nbytes for a in (src.pcs, src.store, src.addr)) == 5 * n


def test_a_class_s_accesses_are_its_call_s_in_order(span):
    src, labels = span
    log = src.accesses(3)
    at = log >> 17
    x = np.arange(4, 0, -1)
    want = np.empty(8, np.int64)
    want[0::2] = access_key(labels["loop"], 0, labels["tab"] + x)
    want[1::2] = access_key(labels["loop"] + 3, 1, labels["buf"] + x)
    assert (log[(at == labels["loop"]) | (at == labels["loop"] + 3)] == want).all()
    assert log[0] == access_key(labels["play"], 0, labels["cnt"])


def test_reaching_by_access_and_by_trace(span):
    src, labels = span
    assert src.situations.reaching([labels["high"]], 0) == HIGH
    assert src.situations.reaching([], labels["high"]) == HIGH
    assert src.situations.reaching([], labels["play"]) == list(range(CALLS))


def test_a_situation_is_its_call_s_entry(span):
    """The memory, registers and peeked values of a situation are those the call before left."""
    src, labels = span
    mem, regs = src.situation(200)
    assert mem[labels["cnt"]] == 200 and mem[labels["flag"]] == 200 and len(regs) == 3
    locs = [labels["cnt"], labels["buf"] + 1, REG + 1]
    assert src.situations.peek(200, locs) == [200, mem[labels["buf"] + 1], regs[0]]
    with pytest.raises(IndexError):
        src.situations.memory(CALLS)


def test_a_situation_s_key_is_what_decides_at_each_value_root(span):
    """A root the call stores before it reads it is keyed by the situation and that store,
    another by its needed bits at entry, all of them where the need has no mask."""
    src, labels = span
    roots = [
        ("load", labels["loop"], 0xFFFF, True, False),
        ("cell", labels["buf"] + 1, 0, True, False),
        ("cell", labels["cnt"], 0, True, False),
        ("stack", None, 0, True, False),
        ("cell", labels["flag"], 0, False, True),
    ]
    tab, buf, cnt, store = labels["tab"] + 1, labels["buf"] + 1, labels["cnt"], labels["loop"] + 3
    masked = Need(roots, [], None, [0xFF, 0xFF, 0x0F, 0xFF], {})
    none = (-1, -1, -1)
    assert src.situations.keys(masked, [3, 200]) == [
        ((tab, -1, 0), (buf, store, 3), (cnt, -1, 3), none),
        ((tab, -1, 0), (buf, store, 200), (cnt, -1, 8), none),
    ]
    assert src.situations.keys(Need(roots, [], None, None, {}), [200]) == [
        ((tab, -1, 0), (buf, store, 200), (cnt, -1, 200), none)
    ]
