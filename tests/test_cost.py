"""Cost records: the deterministic counts of the work a certification does."""

import json
import pickle

import progs as W
import pytest
import test_compose as TC
import test_inputs as TI
import test_segments as TS

from awhbitahl import certificate as V
from awhbitahl import compose as K
from awhbitahl import cost, costreport
from awhbitahl import facts as F
from awhbitahl import native
from awhbitahl import runfacts as R

#: A two-voice counter whose state repeats within a few calls.
SHORT = """
play:   INC n
        LDA n
        AND #3
        STA n
        RTS
n:      .byte 0
"""


@pytest.fixture(scope="module", name="short")
def short_fixture():
    img, labels = W.assemble(SHORT, 0x1000)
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


def test_certify_records_the_route_used_and_is_deterministic(short):
    img, labels = short
    one = R.certify([img], labels["play"], [W.IO]).certificates[0]["cost"]
    two = R.certify([img], labels["play"], [W.IO]).certificates[0]["cost"]
    assert one == two
    used = [a for a in one["attempts"] if a["used"]]
    assert [a["route"] for a in used] == ["cover point"] and used[0]["outcome"] == "proved"
    assert [a["order"] for a in one["attempts"]] == list(range(1, len(one["attempts"]) + 1))
    assert set(one["stages"]) == {"certify", "verify", "values"}
    assert one["calls"] == sum(s["calls"] for s in one["stages"].values())
    assert one["discarded"]["attempts"] == 0


def test_every_route_states_its_claim_and_check():
    with pytest.raises(ValueError):
        F.exactness("guess", 1)
    seg = TI.segmented(TI.routine("store"), inputs=TI.NOISE)
    assert isinstance(seg, V.Segmented)
    assert F.exact_of(seg)["checked"]["prefix_calls"] == seg.calls
    assert F.exact_of(seg)["by"] == "verified transitions"


def test_a_composition_is_counted_against_its_route(monkeypatch):
    monkeypatch.setattr(V, "COMPOSED_FIRST", True)
    ram, _ = TC.G.T.image(TC.LONG)
    with cost.recording() as got:
        cert = V.certify(ram, TC.PLAY, 1 << 12)
    assert isinstance(cert, V.Composed)
    rec = got.record()
    (composed,) = [a for a in rec["attempts"] if a["route"] == "composition"]
    assert composed["used"] and composed["situations"] == rec["situations"] > 0
    assert rec["compositions"] >= 1


def test_the_tool_prints_each_record(short, tmp_path, capsys):
    img, labels = short
    facts = R.certify([img], labels["play"], [W.IO])
    path = tmp_path / "facts.pkl"
    path.write_bytes(pickle.dumps(facts))
    assert costreport.main([str(path), "--json"]) == 0
    (line,) = capsys.readouterr().out.splitlines()
    assert json.loads(line)["entry"] == labels["play"]
    assert costreport.main([str(path)]) == 0
    assert "cover point proved" in capsys.readouterr().out
    song = tmp_path / "song.pkl"
    song.write_bytes(pickle.dumps({"play": labels["play"], "volatile": [W.IO], "states": [img]}))
    assert costreport.main([str(song)]) == 0
    capsys.readouterr()
    old = tmp_path / "old.pkl"
    old.write_bytes(pickle.dumps(facts.__class__(certificates=({},))))
    for bad in (old, tmp_path / "none.pkl"):
        assert costreport.main([str(bad)]) == 2
        assert capsys.readouterr().err.startswith("facts_cost: ")
    other = tmp_path / "other.pkl"
    other.write_bytes(pickle.dumps(3))
    assert costreport.main([str(other)]) == 2


#: Skydive's shape with tiny periods: three voices (``a`` period 251, a 16-bit header
#: counter ``b``, ``c`` period 134) and a link from ``b``'s top bit into ``c``'s output, so
#: that voice 3 is closed over its link's values, keyed on ``c``'s phase (congruence), and
#: sandwiched.
MINI = """
    ldx #2
loop cpx #2
    bne vb
    ldy a
    iny
    cpy #251
    bne +
    ldy #0
+   sty a
    jmp next
vb  cpx #1
    bne vc
    inc b
    bne +
    inc b+1
+   jmp next
vc  ldy c
    iny
    cpy #134
    bne +
    ldy #0
+   sty c
    lda b+1
    asl
    lda #0
    rol
    sta t
    tya
    eor t
    and #1
    beq +
    sta $b404
+
next dex
    bpl loop
    rts
a !byte 0
b !byte 0, 0
c !byte 0
t !byte 0
"""


def test_the_skydive_miniature_counts(monkeypatch):
    """The composed route's work on skydive's shape, in counts."""
    monkeypatch.setattr(V, "COMPOSED_FIRST", True)
    ram, _ = TC.G.T.image(MINI)
    facts = R.certify([bytes(ram)], TC.PLAY, [TC.IO])
    rec = facts.certificates[0]
    assert (rec["form"], rec["closed"]) == ("composed", True)
    assert rec["situations"][3] == (268, 134) and rec["sandwich"] == [1 << 20, 1 << 16]
    got = rec["cost"]
    assert [(a["route"], a["used"]) for a in got["attempts"]] == [("composition", True)]
    assert got["compositions"] == 1, "verify and values read certify's composition"
    whole = [p["by"] for p in got["passes"] if p["calls"] >= 1 << 20]
    assert whole == ["census"], "the prefix is played from the start once"
    assert (got["situations"], got["repeated"]["situations"]) == (66324, 0)
    assert got["discarded"]["situations"] == 268, "voice 3 closed again keyed on its phase"
    exact = rec["exact"]
    assert (exact["claim"], exact["by"]) == ("exact", "sandwich")
    assert exact["checked"] == {
        "prefix_calls": 1 << 20,
        "closure_states": 134,
        "values_calls": 1 << 16,
    }
    values = [p for p in got["passes"] if p["by"] == "value_calls"]
    assert values == [
        {
            "by": "value_calls",
            "calls": 1 << 16,
            "parts": [["value_calls", 4096], ["stored_calls", 61440]],
        }
    ], "every field but the stored cells agrees by the first 4096 calls, the cells by 65280"
    assert not any(exact["only_claimed"].values())


def test_the_linked_miniature_s_unforced_route_counts():
    """Two voices, each reading the other's position, with a joint period past the limit: the
    unforced route meets skydive's refusals before composition proves it, in counts."""
    ram, _ = TS.image(TS.PEER, 151, 157)
    facts = R.certify([bytes(ram)], TS.PLAY, [TC.IO], 20000)
    rec = facts.certificates[0]
    assert (rec["form"], rec["closed"], rec["calls"]) == ("composed", False, 151 * 157)
    got = rec["cost"]
    tried = [(a["route"], a["outcome"], a["calls"], a["situations"]) for a in got["attempts"]]
    assert tried == [
        ("segments", "refused: links", 7713, 0),
        ("cover point", "refused: no cover point", 0, 0),
        ("composition", "proved", 4096, 151 * 157 + 1),
    ], "the feed's probe runs to the limit inside segments' budget"
    assert (got["compositions"], got["repeated"]["situations"]) == (1, 0)
    assert got["discarded"]["situations"] == 0


def test_a_sandwich_whose_stored_cells_do_not_agree_within_its_bound_is_refused(monkeypatch):
    """The miniature's counter reaches every value of its top byte only by call 65280: with
    fewer calls allowed, the stored-values half names the cells it did not reach."""
    monkeypatch.setattr(V, "COMPOSED_FIRST", True)
    monkeypatch.setattr(K, "SANDWICH", 1 << 15)
    ram, _ = TC.G.T.image(MINI)
    with pytest.raises(R.Unproven, match="cells, cells_open are not those of 32768 calls"):
        R.certify([bytes(ram)], TC.PLAY, [TC.IO])
