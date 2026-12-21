# pylint: disable=protected-access
"""The memory a source's situations hold and its searches allocate, bounded by its access
count on a routine with a class per call."""

import tracemalloc
from types import SimpleNamespace

import numpy as np
import progs as W
import pytest

from awhbitahl import synth
from awhbitahl.layout import access_key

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


def _peak(fn):
    """``(result, peak traced bytes)`` of ``fn()``."""
    tracemalloc.start()
    try:
        got = fn()
        return got, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.fixture(scope="module", name="span")
def fixture_span():
    img, labels = W.assemble(SPAN, 0x1000)
    synth._Source("warm", bytes(img), labels["play"], 2)
    src, peak = _peak(lambda: synth._Source("s", bytes(img), labels["play"], CALLS))
    return src, peak, labels


def test_a_class_per_call_each_access_held_in_five_bytes(span):
    src, peak, _ = span
    n = int(src.ends[-1])
    assert src.census.classes == CALLS and n > 64 * CALLS
    assert [a.dtype for a in (src.pcs, src.store, src.addr)] == [np.uint16, bool, np.uint16]
    assert sum(a.nbytes for a in (src.pcs, src.store, src.addr)) == 5 * n
    assert not hasattr(src, "log") and not hasattr(src, "owner")
    assert peak < 20 * n


def test_a_class_s_accesses_are_its_call_s_in_order(span):
    src, _, labels = span
    log = src.accesses(3)
    at = log >> 17
    x = np.arange(4, 0, -1)
    want = np.empty(8, np.int64)
    want[0::2] = access_key(labels["loop"], 0, labels["tab"] + x)
    want[1::2] = access_key(labels["loop"] + 3, 1, labels["buf"] + x)
    assert (log[(at == labels["loop"]) | (at == labels["loop"] + 3)] == want).all()
    assert log[0] == access_key(labels["play"], 0, labels["cnt"])


def test_reaching_by_access_and_by_trace(span):
    src, _, labels = span
    assert src.reaching({labels["high"]}, None) == HIGH
    assert src.reaching(set(), labels["high"]) == HIGH
    assert src.reaching(set(), labels["play"]) == list(range(CALLS))
    ran, ends = src.traced
    assert ran.dtype == np.uint16 and ends.size == CALLS
    assert all(np.unique(r).size == r.size for r in np.split(ran, ends[:-1]))


def test_keys_take_one_class_s_accesses_not_the_log_s(span):
    src, _, labels = span
    roots = [
        SimpleNamespace(kind="load", pc=labels["loop"], at=None),
        SimpleNamespace(kind="cell", pc=None, at=labels["buf"] + 1),
        SimpleNamespace(kind="cell", pc=None, at=labels["cnt"]),
    ]
    src.peek(3, [labels["tab"] + 1, labels["cnt"]])
    src.peek(200, [labels["tab"] + 1, labels["cnt"]])
    got, peak = _peak(lambda: synth._keys(src, [3, 200], roots, [0xFF, 0xFF, 0x0F]))
    tab, buf, cnt, store = labels["tab"] + 1, labels["buf"] + 1, labels["cnt"], labels["loop"] + 3
    assert got == [
        (((tab, -1, 0), (buf, store, 3), (cnt, -1, 3)), 3),
        (((tab, -1, 0), (buf, store, 200), (cnt, -1, 8)), 200),
    ]
    assert synth._keys(src, [200], roots, None) == [
        (((tab, -1, 0), (buf, store, 200), (cnt, -1, 200)), 200)
    ]
    assert peak < int(src.ends[-1])
