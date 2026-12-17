"""tools/orbitfeed.py: the feed locations setting a certified orbit's length."""

import json
import pickle
import sys
from pathlib import Path

import helpers as H
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
# pylint: disable=wrong-import-position,import-error
import orbitfeed  # noqa: E402


def test_feed_periods_and_the_orbit_each_cell_sets():
    """A counter of period 16 and a song byte of period 3: each cell's period and its low
    bits', and the orbit the other leaves without it."""
    calls = np.arange(48)
    counter = (calls % 16).astype(np.uint8)
    song = (calls % 3).astype(np.uint8) * 7
    rows = np.stack([counter, song], axis=1)
    per = orbitfeed.cells(rows, [0x10, 0x20], 0, 48)
    assert [c["period"] for c in per] == [16, 3]
    assert per[0]["low"] == {1: 2, 2: 4, 3: 8} and per[1]["low"] == {}
    orbitfeed.without(per, 48)
    assert per[0]["without"] == 3 and per[0]["low_orbit"] == {1: 6, 2: 12, 3: 24}
    assert per[1]["without"] == 16
    lines = orbitfeed.summary(
        "t", 0, {"kind": "Certificate", "calls": 48, "feed": 2, "seconds": 0.1, "cells": per}
    ).splitlines()
    assert lines[0].startswith("t song 0: Certificate calls=48 feed=2")
    assert "$0010 period 16 (16 values); orbit without it 3" in lines[1]


def test_period_of_an_aperiodic_column():
    """A column repeating with no divisor has no period."""
    assert orbitfeed.period(np.array([1, 2, 3], np.uint8), [1, 2]) is None


def test_a_song_set_s_two_counters_each_lengthen_its_orbit(tmp_path, capsys):
    """Counters of periods 3 and 5: the orbit is 15 calls long, each counter alone 3 or 5."""
    ram, syms = H.image("play:\n" + H.COUNTERS)
    path = tmp_path / "counters.pkl"
    rec = {"play": syms["play"], "volatile": [(0xB000, 0xC000)], "states": [(0, bytes(ram), ())]}
    path.write_bytes(pickle.dumps(rec))
    assert orbitfeed.main([str(path), "--json", str(tmp_path / "out.json")]) == 0
    (rep,) = json.loads((tmp_path / "out.json").read_text(encoding="utf-8")).values()
    assert rep["period"] == 15 and rep["feed"] == 2
    assert sorted(c["period"] for c in rep["cells"]) == [3, 5]
    assert sorted(c["without"] for c in rep["cells"]) == [3, 5]
    assert "counters song 0" in capsys.readouterr().out
