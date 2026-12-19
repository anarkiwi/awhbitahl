"""Cost records: the deterministic counts of the work a certification does."""

import json
import pickle

import fixtures as X
import progs as W
import pytest

from awhbitahl import cost, costreport
from awhbitahl import facts as F
from awhbitahl import native
from awhbitahl import planned as P


@pytest.fixture(scope="module", name="short")
def short_fixture():
    img, labels = W.assemble(X.SHORT, 0x1000)
    return bytes(img), labels


def test_hooks_count_nothing_outside_a_recording():
    m = native.mpu_of(None)
    cost.ran(m, "census", 5)
    cost.composed(3, 2)
    cost.restored(m)
    with cost.attempt("x") as mine, cost.stage("y"):
        assert cost.used(cost.gave(mine, 1)) == 1
    assert mine["order"] == 0 and mine["outcome"] == "proved"


def test_passes_restores_and_compositions_are_counted():
    a, b = native.mpu_of(None), native.mpu_of(None)
    with cost.recording() as got:
        with cost.stage("s"), cost.attempt("r") as mine:
            cost.ran(a, "census", 10)
            cost.ran(a, "census", 5)
            cost.ran(b, "trajectory", 4)
            cost.ran(b, "trajectory", 0)
            cost.composed(7, 5)
            cost.composed(6, 6)
            mine["outcome"] = "proved"
        cost.restored(a)
        cost.ran(a, "census", 3)
    rec = got.record()
    assert rec["passes"] == [{"by": "census", "calls": 15}, {"by": "trajectory", "calls": 4}]
    assert (rec["calls"], rec["repeated"]["calls"], rec["restored"]) == (19, 4, 3)
    assert (rec["compositions"], rec["situations"]) == (2, 13)
    assert rec["repeated"]["situations"] == 6 and rec["discarded"]["situations"] == 2
    assert rec["discarded"]["attempts"] == 1 and rec["stages"]["s"] == {
        "calls": 19,
        "situations": 13,
    }
    assert rec["attempts"][0]["calls"] == 19


def test_certify_records_its_counts_and_is_deterministic(short):
    """A whole state repeating is proven by the one observation: one pass, no situation."""
    img, labels = short
    one = P.certify([img], labels["play"], [W.IO]).certificates[0]
    two = P.certify([img], labels["play"], [W.IO]).certificates[0]
    got = one["cost"]
    assert got == two["cost"] and set(got) == set(costreport.COUNTS)
    assert one["kind"] == "whole state repeats" and not one["closed"]
    assert got["passes"] == [{"by": "observation", "calls": got["calls"]}]
    assert got["calls"] >= one["calls"] and got["classes"] >= 1
    assert (got["situations"], got["discarded"], got["refined"]) == (0, {"situations": 0}, {})


def test_every_proof_states_its_claim_and_check():
    with pytest.raises(ValueError):
        F.exactness("guess", 1)
    got = F.exactness("congruence", 7, closure_laps=[3])
    assert got["claim"] == "exact" and got["by"] in F.EXACT_BY
    assert got["checked"]["prefix_calls"] == 7


def test_the_tool_prints_each_record(short, tmp_path, capsys):
    img, labels = short
    facts = P.certify([img], labels["play"], [W.IO])
    path = tmp_path / "facts.pkl"
    path.write_bytes(pickle.dumps(facts))
    assert costreport.main([str(path), "--json"]) == 0
    (line,) = capsys.readouterr().out.splitlines()
    got = json.loads(line)
    assert (got["entry"], got["kind"]) == (labels["play"], "whole state repeats")
    assert {k: got[k] for k in costreport.COUNTS} == facts.certificates[0]["cost"]
    assert costreport.main([str(path)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("record 0: whole state repeats, exact by ") and "1 passes" in text
    song = tmp_path / "song.pkl"
    song.write_bytes(pickle.dumps({"play": labels["play"], "volatile": [W.IO], "states": [img]}))
    assert costreport.main([str(song)]) == 0
    assert capsys.readouterr().out == text
    old = tmp_path / "old.pkl"
    old.write_bytes(pickle.dumps(facts.__class__(certificates=({"cost": {"calls": 1}},))))
    for bad in (old, tmp_path / "none.pkl"):
        assert costreport.main([str(bad)]) == 2
        assert capsys.readouterr().err.startswith("facts_cost: ")
    other = tmp_path / "other.pkl"
    other.write_bytes(pickle.dumps(3))
    assert costreport.main([str(other)]) == 2
    stuck = tmp_path / "stuck.pkl"
    ram, _ = X.image("    lda $b400\n    rts\n")
    stuck.write_bytes(pickle.dumps({"play": X.PLAY, "volatile": X.VOLATILE, "states": [ram]}))
    assert costreport.main([str(stuck)]) == 2
    assert "loads a volatile" in capsys.readouterr().err


def test_three_linked_voices_count_their_closures_alone(capsys, tmp_path):
    """Three linked voices: units linked, their closures' situations the only ones run, none
    discarded, the calls observed once."""
    ram, _ = X.image(X.MINI)
    facts = P.certify([bytes(ram)], X.PLAY, X.VOLATILE)
    rec = facts.certificates[0]
    assert (rec["kind"], rec["form"], rec["closed"]) == ("units linked", "composed", True)
    got = rec["cost"]
    closures = rec["model"]["closures"]
    assert closures and got["situations"] == sum(c["situations"] for c in closures) > 0
    assert got["passes"] == [{"by": "observation", "calls": got["calls"]}]
    assert got["discarded"] == {"situations": 0} and got["refined"] == {}
    assert rec["exact"]["claim"] == "exact" and rec["exact"]["by"] in ("congruence", "sandwich")
    path = tmp_path / "mini.pkl"
    path.write_bytes(pickle.dumps(facts))
    assert costreport.main([str(path)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("record 0: units linked, a unit closed, exact by ")
    assert f"{got['situations']} situations (0 discarded), refined none" in text
    refined = {**rec, "cost": {**got, "refined": {"link values": 1, "core": 2}}}
    line = costreport._line(0, refined)  # pylint: disable=protected-access
    assert "refined core 2, link values 1," in line
