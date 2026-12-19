"""awhbitahl.facts and the numpy references of the tests: slots that do not join to the
accesses, and the fetches of batched calls."""

import facts_reference as FR
import numpy as np
import pytest

from awhbitahl import facts as F


def test_slots_leave_split_failures_open():
    """A run of an instruction's accesses no count splits, or of an opcode play may store,
    is left open; a slot that does not join to the certified accesses opens its instruction.
    """
    mem = np.zeros(0x10000, np.uint8)
    mem[0x1000] = 0xAD  # lda abs: one access
    log = np.array([0x1000 << 17 | 0x20, 0x1000 << 17 | 0x21], np.int64)
    keys, pairs, bad = FR.split_log(log[:1], log[:1] & 0xFFFF, mem)
    assert bad == [] and keys.size == 1 and pairs.size == 0
    mem[0x1000] = 0xB1  # lda (zp),y: three accesses
    assert FR.split_log(log, log & 0xFFFF, mem)[2] == [0x1000]
    empty = np.zeros(0, np.int64)
    keys, pairs, bad = FR.split_log(empty, empty, mem)
    assert (keys.size, pairs.size, bad) == (0, 0, [])
    got = {(0x1000, False, 0): frozenset({0x20})}
    assert F.differ(got, {(0x1000, False): frozenset({0x21})}, []) == {0x1000}
    assert not F.differ(got, {(0x1000, False): frozenset({0x21})}, [0x1000])


@pytest.mark.parametrize("seed", range(40))
def test_batched_calls_fetch_the_latest_earlier_write_of_each_cell(seed):
    """Random calls fetching a few addresses, some no cell, under writes at indices before,
    within and past each call's, repeated at one index and address: the numpy reference's
    fetches, in order, and the cells left are the call by call reference's."""
    rng = np.random.default_rng(seed)
    pool = rng.choice(np.arange(3, 0x10000), 6, replace=False)
    mask = np.zeros(0x10000, bool)
    mask[pool[:4]] = True
    held = rng.integers(0, 256, 0x10000).astype(np.uint8)
    step = int(rng.integers(0, 1 << 40))
    traces, starts, writes, per = [], [], [], []
    for _ in range(int(rng.integers(1, 8))):
        pcs = rng.choice(np.r_[pool, pool - 1, pool - 2, rng.integers(0, 0x10000, 2)], 30)
        n = int(rng.integers(0, 12))
        mine = np.stack(
            [
                step + rng.integers(-3, pcs.size + 3, n),
                rng.choice(pool[: 4 + seed % 3], n),
                rng.integers(0, 256, n),
            ],
            axis=1,
        ).tolist()
        if seed % 2:
            mine.sort(key=lambda r: r[0])
        traces.append(pcs.astype(np.int64))
        starts.append((step, len(writes)))
        per.append((step, mine))
        writes += mine
        step += pcs.size + int(rng.integers(0, 3))
    got, want = ([], [], []), ([], [], [])
    left, start = held.copy(), held.copy()
    FR.calls_batched(traces, np.array(starts, np.int64), left, mask, writes, got)
    for pcs, (base, mine) in zip(traces, per):
        FR.call_per_write(pcs, base, held, mask, mine, want)
    assert np.array_equal(left, held)
    for g, w in zip(_joined(got), _joined(want)):
        assert np.array_equal(g, w)
    assert not writes or not np.array_equal(left, start)


def _joined(out):
    """Each of `out`'s three lists of arrays as one array."""
    return [np.concatenate(x) if x else np.zeros(0, np.int64) for x in out]
