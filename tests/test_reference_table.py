"""tools/reference_table.py: a line per reference of its records' kinds, proofs and counts."""

import pathlib
import pickle
import sys

import fixtures as X
import pytest

from awhbitahl import planned as P

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))

import reference_table as T  # noqa: E402  pylint: disable=wrong-import-position,import-error


@pytest.fixture(scope="module", name="mini")
def mini_fixture():
    ram, _ = X.image(X.MINI)
    return P.certify([bytes(ram)], X.PLAY, X.VOLATILE)


def test_each_reference_prints_its_kinds_and_counts(mini, tmp_path, capsys):
    rec = mini.certificates[0]
    (tmp_path / "a.pkl").write_bytes(pickle.dumps({"facts": mini, "seconds": 1.25}))
    (tmp_path / "b.pkl").write_bytes(pickle.dumps(mini))
    (tmp_path / "c.pkl").write_bytes(
        pickle.dumps({"facts": None, "seconds": 2.0, "unproven": "entry $1000: stuck"})
    )
    assert T.main([str(tmp_path)]) == 0
    a, b, c = capsys.readouterr().out.splitlines()
    assert a.startswith("a: 1.2s songs=1 kinds=['units linked'] forms=['composed'] closed=1 ")
    got = rec["cost"]
    assert f"run={got['calls']} situations={got['situations']} " in a
    assert f"classes={got['classes']} passes={len(got['passes'])} discarded=0 " in a
    assert f"exact=['{rec['exact']['by']}']" in a and a.endswith("refined={}")
    assert b == "b: " + a[len("a: 1.2s ") :]
    assert c == "c: 2.0s unproven entry $1000: stuck"


def test_old_records_and_refinements_are_told(mini):
    rec = mini.certificates[0]
    two = {**rec, "cost": {**rec["cost"], "refined": {"core": 2, "link values": 1}}}
    more = mini.__class__(certificates=(two, {**two, "closed": False}))
    got = T.line("m", more)
    assert "songs=2 " in got and "closed=1 " in got
    assert got.endswith("refined={'core': 4, 'link values': 2}")
    old = mini.__class__(certificates=({"cost": {"attempts": []}},))
    assert T.line("o", {"facts": old}) == "o: records [0] keep no cost counts"
