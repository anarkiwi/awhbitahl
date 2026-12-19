"""Fact provenance: the start states and synthetic runs that give each fact."""

import json
import pickle

import fixtures as X
import progs as W
import pytest
import test_oracle as T
import test_synth as TS

from awhbitahl import factsources as P
from awhbitahl import planned, runfacts, synth
from awhbitahl.provenance import State

#: Each state takes its own way by ``f``: state 0 loads ``d0``, state 1 ``d1``.
TWO = """
play:   LDA f
b:      BEQ z
o:      LDA d1
        RTS
z:      LDA d0
        RTS
f:      .byte 0
d0:     .byte 7
d1:     .byte 9
"""


@pytest.fixture(scope="module", name="two")
def two_fixture():
    img, labels = W.assemble(TWO, 0x1000)
    one = bytearray(img)
    one[labels["f"]] = 1
    facts = runfacts.certify([bytes(img), bytes(one)], labels["play"], [W.IO])
    return P.Sources(facts), labels


def _origins(rec):
    return [o.get("state", o.get("run")) for o in rec["origins"]]


def test_each_state_alone_gives_its_own_access_and_edge(two):
    src, lab = two
    s0 = {
        (r["kind"], tuple(v for v in r["element"].values() if v is not None))
        for r in src.sole("s0")
    }
    s1 = {
        (r["kind"], tuple(v for v in r["element"].values() if v is not None))
        for r in src.sole("s1")
    }
    assert ("access", (lab["z"], False, lab["d0"])) in s0
    assert ("edge", (lab["b"], lab["z"])) in s0
    assert ("access", (lab["o"], False, lab["d1"])) in s1
    assert ("edge", (lab["b"], lab["o"])) in s1
    assert not s0 & s1
    (shared,) = src.where("access", lambda k: k[0] == lab["play"])
    assert _origins(shared) == ["0", "1"] and shared["exact"] == "exact"
    assert shared["origins"][0]["entries"][0]["entry"] == lab["play"]


def test_every_fact_has_an_origin_and_no_origin_gives_one_not_held(two):
    src, _ = two
    for kind in P.KINDS:
        assert set(src.by[kind]) == src.have[kind], kind


def test_cell_values_name_the_states_that_give_them(two):
    src, lab = two
    got = {
        r["element"]["value"]: _origins(r) for r in src.where("cell", lambda k: k[0] == lab["f"])
    }
    assert got in ({}, {0: ["0"], 1: ["1"]})


def test_a_synthetic_read_names_its_run_and_the_byte_it_changed():
    got, lab = TS.synthesized(TS.COPIES3)
    src = P.Sources(got)
    for k in range(3):
        rec = src.where("access", lambda key, k=k: key[0] == lab[f"a{k}"] + 4 and not key[1])
        (origin,) = rec[0]["origins"]
        assert origin["origin"] == "synthetic" and origin["side"] == [lab[f"b{k}"], lab[f"a{k}"]]
        (changed,) = origin["changed"]
        assert (changed["loc"], changed["kind"]) == (lab[f"f{k}"], "song data")
        assert changed["stores"] == [{"pc": None, "origin": "none"}]
    song = src.where("access", lambda key: key[0] == lab["v0"] + 10 and not key[1])
    assert song and all(_origins(r)[0] == "0" for r in song)
    assert song[0]["origins"][0]["entries"][0]["route"]
    side = src.side(lab["b0"], lab["a0"])
    assert side["outcome"] == "closed" and [r["run"] for r in side["runs"]] == [0]
    for kind in P.KINDS:
        assert src.have[kind] <= set(src.by[kind]), kind


def test_a_store_only_a_run_makes_is_left_out_and_its_byte_named():
    img, lab = W.assemble(TS.SELF_COUNT, 0x1000)
    states = [State("song", bytes(img), (), (lab["f2"],))]
    facts = runfacts.certify([bytes(img)], lab["play"], [W.IO])
    src = P.Sources(synth.synth(states, lab["play"], [W.IO], facts, quiet=True))
    (rec,) = src.where("access", lambda k: k == (lab["i1"], True, lab["o1"] + 1))
    assert rec["left_out"] == "unproven store" and not rec["joined"]
    (run,) = rec["origins"]
    assert run["changed"][0]["loc"] == lab["f1"]
    varied = src.varied(lab["o1"] + 1)
    assert varied["stores"] == [{"pc": lab["i1"], "origin": "synthetic", "unproven": True}]
    assert src.varied(lab["f1"])["runs"][0]["run"] == run["run"]


def test_facts_without_what_each_state_gives_are_refused(two):
    src, _ = two
    old = src.song.__class__(**{**src.song.__dict__, "certificates": ({"form": "x"},) * 2})
    with pytest.raises(P.Unsourced):
        P.Sources(old)
    with pytest.raises(P.Unsourced):
        P.Sources(src.song.__class__())
    with pytest.raises(KeyError):
        src.sole("s9")
    with pytest.raises(KeyError):
        src.side(1, 2)


def test_the_tool_answers_each_query(two, tmp_path, capsys):
    src, lab = two
    path = tmp_path / "facts.pkl"
    path.write_bytes(pickle.dumps(src.song))
    p = str(path)
    asks = [
        ["--pc", f"${lab['b']:04X}"],
        ["--access", f"{lab['z']}:{lab['d0']}:load"],
        ["--access", f"{lab['z']}:{lab['d0']}"],
        ["--edge", f"0x{lab['b']:x}:{lab['z']}"],
        ["--cell", f"{lab['f']}"],
        ["--cell", f"{lab['f']}:1"],
        ["--base", "1:2:3"],
        ["--origin", "s0", "--sole"],
        ["--origin", "s1"],
    ]
    for ask in asks:
        assert P.main([p, *ask, "--json"]) == 0
        for line in capsys.readouterr().out.splitlines():
            assert json.loads(line)["kind"] in P.KINDS
        assert P.main([p, *ask]) == 0
        capsys.readouterr()
    assert P.main([p, "--edge", f"{lab['b']}:{lab['z']}"]) == 0
    assert "state 0" in capsys.readouterr().out
    for bad in (["--side", "1:2"], ["--access", "1:2:x"], ["--edge", "1"], ["--origin", "r4"]):
        assert P.main([p, *bad]) == 2
        assert capsys.readouterr().err.startswith("facts_where: ")
    assert P.main([str(tmp_path / "none.pkl"), "--pc", "1"]) == 2


def test_the_tool_reads_a_synth_result(tmp_path, capsys):
    got, lab = TS.synthesized(TS.COPIES3)
    path = tmp_path / "synth.pkl"
    path.write_bytes(pickle.dumps(got))
    assert P.main([str(path), "--side", f"{lab['b0']}:{lab['a0']}", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "closed"
    assert P.main([str(path), "--varied", str(lab["f0"])]) == 0
    assert P.main([str(path), "--pc", str(lab["a0"] + 4)]) == 0
    assert "run 0 side" in capsys.readouterr().out


def test_an_open_byte_is_named_with_why(tmp_path, capsys):
    """A byte forever mode leaves open answers --cell with each state's reason."""
    ram, pc = T.image(*T.CASES["long"][:2])
    facts = planned.certify([ram], pc, X.VOLATILE)
    addr = facts.certificates[0]["open"]["unneeded bits"][0]
    path = tmp_path / "facts.pkl"
    path.write_bytes(pickle.dumps(facts))
    assert P.main([str(path), "--cell", str(addr), "--json"]) == 0
    got = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert got == [{"kind": "open", "addr": addr, "state": 0, "why": ["unneeded bits"]}]
