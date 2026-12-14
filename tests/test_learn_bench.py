"""tools/learn_bench.py: the learners timed on saved states and compared across builds."""

import json
import pickle
import sys
from pathlib import Path

import pytest
from helpers import COUNTERS, image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import learn_bench  # noqa: E402  pylint: disable=wrong-import-position

PLAY = 0x1000


def test_learned_results_are_saved_and_compared_with_another_build(tmp_path, capsys):
    ram, _ = image(COUNTERS)
    states = tmp_path / "t.pkl"
    states.write_bytes(pickle.dumps({"play": PLAY, "states": [bytes(ram)]}))
    dump = tmp_path / "dump"
    args = [str(states), "--calls", "64"]
    assert learn_bench.main([*args, "--dump", str(dump)]) == 0
    assert learn_bench.main([*args, "--against", str(dump)]) == 0
    recs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert recs[1]["equal"] == {"learn": True, "explicit": True} and recs[0]["learn"] >= 0
    saved = dump / "t-64.pkl"
    got = pickle.loads(saved.read_bytes())
    assert got["learn"]["persistent"] and got["learn"] != got["explicit"]
    got["learn"]["deps"] = b""
    saved.write_bytes(pickle.dumps(got))
    assert learn_bench.main([*args, "--against", str(dump)]) == 1


def test_certify_is_timed_on_request(tmp_path, capsys):
    ram, _ = image(COUNTERS)
    states = tmp_path / "t.pkl"
    states.write_bytes(pickle.dumps({"play": PLAY, "states": [bytes(ram)], "volatile": []}))
    assert learn_bench.main([str(states), "--calls", "64", "--certify"]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["certify_s"] >= 0 and rec["accesses"] > 0


def test_the_stages_of_certify_are_timed_on_request(tmp_path, capsys):
    ram, _ = image(COUNTERS)
    states = tmp_path / "t.pkl"
    states.write_bytes(pickle.dumps({"play": PLAY, "states": [bytes(ram)], "volatile": []}))
    assert learn_bench.main([str(states), "--calls", "64", "--stages"]) == 0
    got = json.loads(capsys.readouterr().out)["stages"]
    assert got["route"] == "Certificate" and set(got) == {"route", "certify", "verify", "valued"}
