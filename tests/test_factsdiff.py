"""Fact diffs: what one facts holds and another does not, with its origins."""

import json
import pickle

import progs as W
import pytest
import test_synth as TS

from awhbitahl import facts as F
from awhbitahl import factsdiff as D
from awhbitahl import runfacts


@pytest.fixture(scope="module", name="pair")
def pair_fixture():
    """The two-state facts of TS.COPIES3's song and its synth result."""
    got, lab = TS.synthesized(TS.COPIES3)
    return got, lab


def test_diff_names_each_kind_both_ways():
    a = F.Facts(accesses={(1, False): frozenset({5})}, edges=frozenset({(1, 2)}))
    b = F.Facts(accesses={(1, False): frozenset({5, 6})}, executed=frozenset({1}))
    got = F.diff(a, b)
    assert got == {
        "executed": {"added": [(1,)], "removed": []},
        "edge": {"added": [], "removed": [(1, 2)]},
        "access": {"added": [(1, False, 6)], "removed": []},
    }
    assert not F.diff(a, a)


def test_a_synth_result_against_its_song_names_the_runs(pair):
    got, lab = pair
    out = D.compare(got.song, got)
    added = out["access"]["added"]
    arm = [r for r in added if r["element"]["pc"] == lab["a0"] + 4]
    assert arm and arm[0]["origins"][0]["run"] == 0
    assert not out["access"]["removed"]
    sides = {tuple(s["side"]): (s["from"], s["to"]) for s in out["sides"]}
    assert sides[(lab["b0"], lab["a0"])] == (None, "closed")
    assert not D.compare(got, got)
    only = D.compare(got.song, got, ("edge",))
    assert set(only) == {"edge"}


def test_facts_without_origins_still_diff():
    a, b = F.Facts(executed=frozenset({1})), F.Facts(executed=frozenset({2}))
    out = D.compare(a, b)
    assert out["executed"]["added"] == [{"kind": "executed", "element": {**_none(), "pc": 2}}]
    with pytest.raises(ValueError):
        D.compare(a, 3)


def _none():
    return dict.fromkeys(("pc", "store", "addr", "value", "to", "i", "base", "y"))


def test_the_tool(pair, tmp_path, capsys):
    got, lab = pair
    a, b = tmp_path / "a.pkl", tmp_path / "b.pkl"
    a.write_bytes(pickle.dumps(got.song))
    b.write_bytes(pickle.dumps(got))
    assert D.main([str(a), str(b), "--json"]) == 0
    assert "access" in json.loads(capsys.readouterr().out)
    assert D.main([str(a), str(b), "--check"]) == 1
    text = capsys.readouterr().out
    assert f"+ ${lab['a0'] + 4:04X} access" in text and "run 0" in text and "side $" in text
    assert D.main([str(b), str(a), "--fields", "access"]) == 0
    assert "- $" in capsys.readouterr().out
    assert D.main([str(a), str(a), "--check"]) == 0
    assert capsys.readouterr().out.strip() == "same"
    for bad in (["--fields", "nope"], []):
        assert D.main([str(a), str(tmp_path / "none.pkl"), *bad]) == 2
        assert capsys.readouterr().err.startswith("facts_diff: ")


def test_two_song_sets_differ_by_state(tmp_path):
    img, lab = W.assemble(
        """
play:   LDA f
        BEQ z
        LDA d1
        RTS
z:      LDA d0
        RTS
f:      .byte 0
d0:     .byte 7
d1:     .byte 9
""",
        0x1000,
    )
    one = bytearray(img)
    one[lab["f"]] = 1
    a = runfacts.certify([bytes(img)], lab["play"], [W.IO])
    b = runfacts.certify([bytes(img), bytes(one)], lab["play"], [W.IO])
    out = D.compare(a, b)
    (rec,) = [r for r in out["access"]["added"] if r["element"]["addr"] == lab["d1"]]
    assert [o["state"] for o in rec["origins"]] == ["1"]
