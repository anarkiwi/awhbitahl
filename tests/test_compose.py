"""awhbitahl.compose: calls cut into segments, followed as units of the state they read."""

import dataclasses
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import test_segments as G

from awhbitahl import certificate as V
from awhbitahl import components as C
from awhbitahl import compose as K
from awhbitahl import runfacts as R

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import compose_compare  # noqa: E402  pylint: disable=wrong-import-position

PLAY = G.PLAY
IO = (0xB000, 0xC000)

#: As :data:`~test_segments.VOICES`, each voice putting out the other's position.
OUTS = G.HEAD + """
    ldy peer,x
    lda pos,y
    sta $b402,x
""" + G.TAIL

#: The voice run second turns ``skew`` over where the first's position is odd, and puts out
#: a byte where it is set: it reads a unit before it.
FOLLOWS = G.HEAD + """
    cpx #0
    bne +
    lda pos+1
    and #1
    beq +
    lda skew
    eor #1
    sta skew
    and #1
    beq +
    sta $b404
+
""" + G.TAIL

#: As :data:`FOLLOWS`, but the voice run first reading the position of the one run after it.
LEADS = FOLLOWS.replace("cpx #0", "cpx #1").replace("pos+1", "pos").replace("skew\n", "skew+1\n")

#: As :data:`~test_segments.VOICES`, the header stepping the operand of an immediate load.
PATCHES = """
    lda imm+1
    clc
    adc #1
    and #3
    sta imm+1
imm lda #0
    sta $b406
""" + G.HEAD + G.TAIL


def orbit_of(rows):
    """``(mu, lam)`` of the first repeat of ``rows``, the least ``mu`` with it."""
    seen = {}
    for t, row in enumerate(map(bytes, rows)):
        if row in seen:
            lam = t - seen[row]
            mu = 0
            while (rows[mu] != rows[mu + lam]).any():
                mu += 1
            return mu, lam
        seen[row] = t
    raise AssertionError("no repeat in the calls run")


def direct(ram, got, calls):
    """Each call's entry values of ``got``'s unit cells, under their masks, run call by call."""
    cells = [c for cs in got.cells for c in cs]
    _stop, rows = C.machine(ram).trajectory(PLAY, 0, C.MAX_CYCLES, calls, cells)
    masks = np.array([got.masks[c] for c in cells], np.uint8)
    return rows & masks


def composed(src, a, b, **kw):
    ram, s = G.image(src, a, b)
    probes = (0, 1, a * b - 1, a * b, 2 * a * b + 3)
    got = K.compose(ram, PLAY, probes=probes, **kw)
    return ram, s, got, probes


def check(ram, got, probes):
    rows = direct(ram, got, max(probes) + got.lead + 1)
    mu, lam = orbit_of(rows[got.lead :])
    assert (got.preperiod, got.period) == (got.lead + mu, lam)
    probed = np.concatenate(
        [np.frombuffer(b, np.uint8).reshape(len(probes), -1) for b in got.stats["probed"]], axis=1
    )
    assert (probed == rows[[got.lead + t for t in probes]]).all()


@pytest.mark.parametrize("src", [G.VOICES, OUTS])
def test_voices_putting_out_each_other_s_state_are_units_of_their_own(src):
    ram, s, got, probes = composed(src, 67, 71)
    assert got.cuts == (s["loop"],) and got.groups == ((0,), (1,), (2,))
    assert got.cells == ((), (s["pos"] + 1,), (s["pos"],))
    assert got.links == ((), (), ()), "a read only put out is not a link"
    assert got.orbits == ((0, 1), (0, 71), (0, 67))
    check(ram, got, probes)


def test_voices_reading_each_other_s_state_as_an_address_are_one_unit():
    ram, _, got, probes = composed(G.PEER, 7, 11)
    assert got.groups == ((0,), (1, 2)), "every access made is claimed, so its address is state"
    check(ram, got, probes)


def test_a_unit_reading_one_followed_before_it_links_to_it():
    ram, s, got, probes = composed(FOLLOWS, 7, 11)
    assert got.groups == ((0,), (1,), (2,))
    assert s["skew"] in got.cells[2] and got.masks[s["skew"]] == 1
    (link,) = got.links[2]
    assert link[1] == s["pos"] + 1 and link[2] == 1 and link[3] == 1, "only the low bit is read"
    assert got.orbits[1] == (0, 11) and got.period == 2 * 7 * 11
    check(ram, got, probes)


def test_units_are_ordered_by_what_they_read_not_by_where_a_call_runs_them():
    ram, s, got, probes = composed(LEADS, 7, 11)
    assert got.groups == ((0,), (2,), (1,)), "the voice run first reads the other's position"
    assert got.cells == ((), (s["pos"],), (s["pos"] + 1, s["skew"] + 1))
    (link,) = got.links[2]
    assert link[1] == s["pos"] and link[2] == 1 and link[3] == 1
    check(ram, got, probes)


def test_voices_reading_each_other_s_state_are_merged_into_one_unit():
    ram, s, got, probes = composed(G.LEANS, 7, 11)
    assert got.groups == ((0,), (1, 2)), "neither is followed before the other reads it"
    assert got.links == ((), ()) and got.cells[1] == (s["pos"], s["pos"] + 1)
    check(ram, got, probes)


def test_calls_left_whole_before_the_cut_are_the_lead():
    ram, s = G.image(G.ONCE, 7, 11)
    got = K.compose(ram, PLAY, probes=(0, 5, 80))
    assert got.lead > 0 and got.starts == (PLAY, s["loop"], s["loop"])
    assert got.orbits == ((0, 1), (0, 11), (0, 7)) and got.preperiod == got.lead
    check(ram, got, (0, 5, 80))


def test_a_volatile_read_before_a_write_is_refused():
    ram, _ = G.image(G.READS_IO, 7, 11)
    with pytest.raises(K.Refused) as e:
        K.compose(ram, PLAY, volatile=(range(*IO),))
    assert e.value.failed == "volatile"
    assert K.compose(ram, PLAY).period == 77, "nothing is volatile unless given"


def test_segments_whose_longest_runs_pass_the_cycle_limit_are_refused():
    ram, _ = G.image(G.VOICES, 67, 71)
    with pytest.raises(K.Refused, match="take 87 cycles together") as e:
        K.compose(ram, PLAY, max_cycles=86)
    assert e.value.failed == "cycles", "both voices wrap only after the calls traced"
    assert K.compose(ram, PLAY, max_cycles=87).period == 67 * 71
    with pytest.raises(K.Refused) as e:
        K.compose(ram, PLAY, max_cycles=74)
    assert e.value.failed == "calls"


def test_calls_no_pc_cuts_alike_are_refused():
    ram, _ = G.image(G.WAVERS, 1, 1)
    with pytest.raises(K.Refused) as e:
        K.compose(ram, PLAY)
    assert e.value.failed == "segments"


def facts(ram, monkeypatch, composed_first):
    monkeypatch.setattr(V, "COMPOSED_FIRST", composed_first)
    return R.certify([bytes(ram)], PLAY, ())


def superset(mine, theirs):
    """The fields of run facts ``mine`` that are a strict superset of ``theirs``'; raises
    where one is neither equal nor a superset."""
    wider = []
    for name in ("accesses", "slots", "bases", "cells", "fetches"):
        a, b = getattr(mine, name), getattr(theirs, name)
        if a == b:
            continue
        assert set(b) <= set(a) and all(set(b[k]) <= set(a[k]) for k in b), name
        wider.append(name)
    assert set(mine.scratch) <= set(theirs.scratch), "scratch is never wider"
    assert (mine.executed, mine.edges) == (theirs.executed, theirs.edges)
    return wider


@pytest.mark.parametrize(
    "src,a,b",
    [
        (G.VOICES, 67, 71),
        (FOLLOWS, 7, 11),
        (LEADS, 7, 11),
        (G.LEANS, 7, 11),
        (G.ONCE, 7, 11),
        (PATCHES, 7, 11),
    ],
)
def test_the_composed_route_claims_what_the_joint_route_certifies(src, a, b, monkeypatch):
    ram, _ = G.image(src, a, b)
    joint = facts(ram, monkeypatch, False)
    mine = facts(ram, monkeypatch, True)
    monkeypatch.setattr(V, "COMPOSED_FIRST", True)
    cert = V.certify(ram, PLAY, 1 << 20)
    monkeypatch.setattr(V, "COMPOSED_FIRST", False)
    plain = V.certify(ram, PLAY, 1 << 20)
    assert isinstance(cert, V.Composed) and not isinstance(plain, V.Composed)
    assert (cert.preperiod, cert.period) == (plain.preperiod, plain.period)
    assert (cert.accesses, cert.edges) == (plain.accesses, plain.edges)
    assert V.verify(ram, cert) == V.Verdict(True, calls=cert.calls)
    assert V.from_dict(json.loads(json.dumps(cert.to_dict()))) == cert
    assert not superset(mine, joint), "the same facts"


def test_a_composed_certificate_not_what_the_calls_do_fails_where_it_breaks(monkeypatch):
    ram, s = G.image(FOLLOWS, 7, 11)
    monkeypatch.setattr(V, "COMPOSED_FIRST", True)
    cert = V.certify(ram, PLAY, 1 << 20)
    orbits = (cert.orbits[0], (0, 7), *cert.orbits[2:])
    assert V.verify(ram, dataclasses.replace(cert, orbits=orbits)).failed == "orbit"
    masks = tuple((c, 0xFF) for c, _ in cert.masks)
    assert V.verify(ram, dataclasses.replace(cert, masks=masks)).failed == "masks"
    wide = tuple(lk[:2] + (0xFF,) + lk[3:] for lk in cert.units[2][2])
    units = (*cert.units[:2], cert.units[2][:2] + (wide,) + cert.units[2][3:])
    got = V.verify(ram, dataclasses.replace(cert, units=units))
    assert got.failed == "units", "a link reading more bits than the runs need is no fixed point"
    writable = tuple(w for w in cert.writable if not w[0] <= s["skew"] < w[1])
    assert V.verify(ram, dataclasses.replace(cert, writable=writable)).failed == "store"
    other = bytearray(ram)
    other[s["len"]] = 9
    assert V.verify(bytes(other), cert).failed == "input"


def test_the_tool_sets_the_routes_side_by_side(tmp_path, capsys):
    ram, _ = G.image(FOLLOWS, 7, 11)
    path = tmp_path / "in.pkl"
    path.write_bytes(pickle.dumps({"states": [bytes(ram)], "play": PLAY, "volatile": []}))
    out = tmp_path / "out.json"
    assert compose_compare.main([str(path), "--json", str(out)]) == 0
    rec = json.loads(out.read_text())["0"]
    assert rec["route"] == "Composed" and rec["joint"]["route"] == "Certificate"
    assert rec["orbit"] == rec["joint"]["orbit"] == [0, 154]
    assert rec["same"] == {"accesses": True, "edges": True}
    assert set(rec["facts"].values()) == {"equal"}
    assert capsys.readouterr().out.startswith("0 {")
    assert compose_compare.main([str(path), "--states", "0", "--no-joint"]) == 0
    assert "joint" not in json.loads(capsys.readouterr().out.split(" ", 1)[1])


#: :data:`~test_segments.VOICES` as a subroutine of play: the cut falls inside it, and the
#: last segment returns through the address the first pushed.
CALLED = """
    jsr voices
    sta $b408
    rts
voices
""" + G.VOICES


def test_a_segment_returning_from_a_subroutine_entered_before_its_cut_takes_its_stack():
    """Segments after the first start with the return address the first pushed, whatever
    the image's stack page held, and each run hands it on unchanged."""
    ram, s = G.image(CALLED, 7, 11)
    ram = bytearray(ram)
    ram[0x100:0x200] = bytes(range(0x100))
    got = K.compose(bytes(ram), PLAY, probes=(0, 1, 76, 77, 157))
    assert got.starts == (PLAY, s["loop"], s["loop"]) and got.orbits[1:] == ((0, 11), (0, 7))
    ret = (PLAY + 2).to_bytes(2, "little")
    sp = C.machine(bytes(ram)).sp
    want = {(0x100 + sp - 3, ret[0]), (0x100 + sp - 2, ret[1])}
    assert got.stack[0] == () and got.stack[1] == got.stack[2]
    assert want <= set(got.stack[2]), "the second segment hands on what it never reads"
    check(bytes(ram), got, (0, 1, 76, 77, 157))
    assert V.verify(bytes(ram), V.certify(bytes(ram), PLAY, 1 << 20)).ok


def _transitions(src, a, b):
    ram, _ = G.image(src, a, b)
    comp = K.compose(ram, PLAY)
    run, *_ = K._rerun(ram, comp, PLAY, 0, C.MAX_CYCLES)
    units = [tuple(u) for u in comp.units]
    got = K._core().compose_units(
        *run.args(units), K.CHAIN, K._probes(comp), K.tables(), every=True
    )
    return ram, comp, run, units, got


def test_every_transition_a_composition_follows_is_run_again_alike():
    """Each situation run, run again on memory changed outside the units' state, steps to the
    node it stepped to; one recorded as stepping elsewhere is refused."""
    _ram, _comp, run, units, got = _transitions(G.PEER, 7, 11)
    core = K._core()
    assert got["every"] and core.verify_transitions(*run.args(units), got["every"]) is None
    k, u, node, links, nxt = got["every"][-1]
    other = bytes(v ^ 1 for v in nxt)
    wrong = core.verify_transitions(*run.args(units), [(k, u, node, links, other)])
    assert wrong["failed"] == "transition"


def test_a_composition_s_nodes_are_compared_with_the_calls_run_whole():
    """The units' cells of the calls run whole, at sampled calls, are the composed nodes."""
    ram, comp, _run, _units, got = _transitions(G.PEER, 7, 11)
    probes = K._probes(comp)
    how = (PLAY, 0, C.MAX_CYCLES, None)
    assert K._probed_alike(ram, comp, how, probes, got["probed"])
    bad = [bytes(v ^ 0xFF for v in b) for b in got["probed"]]
    assert not K._probed_alike(ram, comp, how, probes, bad)
    cells = [c for cs in comp.cells for c in cs]
    census = (PLAY, 0, C.MAX_CYCLES, C.Calls(ram, PLAY, cells))
    assert K._probed_alike(ram, comp, census, probes, got["probed"])
    assert not K._probed_alike(ram, comp, census, probes, bad)
    assert K._probed_alike(
        ram, dataclasses.replace(comp, cells=((),) * len(comp.cells)), how, [0], []
    )


#: Voice 1 steps a three-byte counter; voice 0 turns ``skew`` over where the counter's top
#: byte is odd and puts out a byte where ``skew`` is set. Folding the counter's orbit into
#: voice 0's state costs more than :data:`FOLD_FIRST` situations; its link takes two values.
LONG = """
    ldx #1
loop cpx #1
    bne v0
    inc cnt
    bne next
    inc cnt+1
    bne next
    inc cnt+2
    jmp next
v0  lda cnt+2
    and #1
    beq next
    lda skew
    eor #1
    sta skew
    beq next
    sta $b404
next dex
    bpl loop
    rts
cnt !byte 0, 0, 0
skew !byte 0
"""
FOLD_FIRST = 1 << 16


@pytest.fixture(scope="module")
def long_composed():
    ram, s = G.T.image(LONG)
    return ram, s, K.compose(ram, PLAY, probes=(0, 1, 5))


def test_a_unit_reading_a_long_orbit_on_few_values_is_closed_over_them(long_composed):
    ram, s, got = long_composed
    assert got.groups == ((0,), (1,), (2,)) and got.cells[1] == (
        s["cnt"],
        s["cnt"] + 1,
        s["cnt"] + 2,
    )
    (link,) = got.links[2]
    assert link[1] == s["cnt"] + 2 and link[2] == 1, "only the top byte's low bit is read"
    assert got.orbits == ((0, 1), (0, 1 << 17), (0, 0)) and (got.preperiod, got.period) == (0, 0)
    assert K.closed(got) == [False, False, True]
    assert got.folds == ((), (), ()), "the counter is keyed on its link's two values"
    assert got.stats["closed"] == [False, False, True]
    assert got.stats["nodes"][2] == 2 and got.stats["runs"][2] <= 4
    assert K.check(ram, got, PLAY) is None


def test_folds_given_are_followed_and_a_hint_that_does_not_fit_is_raced(long_composed):
    ram, _s, got = long_composed
    again = K.compose(ram, PLAY, probes=(0, 1, 5), folds=got.folds)
    assert (again.orbits, again.folds) == (got.orbits, got.folds)
    wrong = K.compose(ram, PLAY, probes=(0, 1, 5), folds=((), (), (7,)))
    assert (wrong.orbits, wrong.folds) == (got.orbits, got.folds)


def test_a_cheap_exact_orbit_is_followed_rather_than_closed():
    """Folding is taken where it closes within FOLD_FIRST situations: the joint orbit."""
    ram, _s, got, probes = composed(FOLLOWS, 7, 11)
    assert got.folds[2] == (1,) and not any(K.closed(got))
    check(ram, got, probes)


def test_a_closed_composition_certifies_its_situations_and_entries(long_composed):
    ram, s, _got = long_composed
    cert = V.by_composition(ram, PLAY)
    assert cert.closed and cert.period == 0 and cert.folds == ((), (), ())
    assert cert.situations[1] == (1 << 17, 1 << 17) and cert.situations[2][1] == 2
    assert V.verify(ram, cert).ok
    record = R._form(cert)  # pylint: disable=protected-access
    assert record == {
        "form": "composed",
        "situations": list(cert.situations),
        "closed": True,
        "folds": [[], [], []],
    }
    comp = cert.composition()
    mem, regs, sits = K.situations(ram, comp, PLAY)
    assert len(regs) == 5 and {u for u, _, _ in sits} == {0, 1, 2}
    mine = [(node, links) for u, node, links in sits if u == 2]
    assert sorted(mine) == [(b"\x00", b"\x00"), (b"\x00", b"\x01"), (b"\x01", b"\x01")]
    for node, links in mine:
        entry = K.situation_entry(mem, comp.units[2], node, links)
        assert (entry[s["skew"]], entry[s["cnt"] + 2] & 1) == (node[0], links[0])


#: Voice 1 steps a three-byte counter; voice 0 turns ``tog`` over every call and turns
#: ``seen`` over where ``tog``'s low bit and the counter's differ, which no call meets: voice 1
#: steps the counter first, so after voice 0's turn the two bits are equal. Voice 0's exact
#: nodes ``(tog, seen)`` are ``(0, 0)`` and ``(1, 0)``.
PHASED = """
    ldx #1
loop cpx #1
    bne v0
    inc cnt
    bne next
    inc cnt+1
    bne next
    inc cnt+2
    jmp next
v0  lda cnt+2
    and #1
    beq +
    sta $b404
+   lda seen
    beq +
    sta $b405
+   lda tog
    eor #1
    sta tog
    eor cnt
    and #1
    tay
    lda seen
    cpy #0
    beq +
    eor #1
+   sta seen
next dex
    bpl loop
    rts
cnt !byte 0, 0, 0
tog !byte 0
seen !byte 0
"""
PHASED_NODES = {b"\x00\x00", b"\x01\x00"}


@pytest.fixture(scope="module")
def phased():
    """``(ram, composition)`` of :data:`PHASED` with voice 0 closed over its links."""
    ram, _s = G.T.image(PHASED)
    got = K.compose(ram, PLAY, probes=(0,), folds=((), (), ()), volatile=(range(*IO),))
    return ram, got


def _closed_nodes(got, u):
    n, b = len(got.cells[u]), got.stats["probed"][u]
    return {b[k : k + n] for k in range(0, len(b), n)}


def test_a_closed_unit_reaches_every_node_a_call_meets(phased):
    ram, got = phased
    assert K.closed(got) == [False, False, True] and got.folds == ((), (), ())
    _, lam = got.orbits[1]
    rows = direct(ram, got, got.lead + 2 * lam)
    cols = sum(len(cs) for cs in got.cells[:2])
    met = {bytes(r[cols:]) for r in rows[got.lead :]}
    assert met == PHASED_NODES
    assert _closed_nodes(got, 2) >= met


def test_a_closed_unit_reaches_only_the_nodes_some_call_meets(phased):
    """Voice 0 keys the counter's low bit on its own phase (``tog``'s period 2, the
    counter's 1 << 17): each phase meets one value, and the closure is exact."""
    _ram, got = phased
    assert got.stats["moduli"][2] == [2, 2]
    assert _closed_nodes(got, 2) == PHASED_NODES


#: Voice 1 steps ``cnt`` and ``twin`` alike; voice 0, closed over both with its own phase
#: ``tog``, stores to ``$b406`` only where they differ. Keyed on its phase each link takes
#: every value of its class, so the closure meets ``cnt != twin``, a node no call meets.
TWINS = """
    ldx #1
loop cpx #1
    bne v0
    inc cnt
    inc twin
    jmp next
v0  lda tog
    eor #1
    sta tog
    eor cnt
    and #1
    beq +
    nop
+   lda cnt
    sec
    sbc twin
    sta imm+1
imm lda #0
    sta $b407
    beq next
    sta $b406
next dex
    bpl loop
    rts
cnt !byte 0
twin !byte 0
tog !byte 0
"""
#: :data:`TWINS` without the store: the difference reaches only an operand fetched.
TWINS_FETCH = TWINS.replace("    beq next\n    sta $b406\n", "")


def _closed_cert(src):
    ram, _s = G.T.image(src)
    cert = R.composed(ram, PLAY, [IO], folds=((), (), ()))
    assert cert.closed
    return ram, cert


def _valued(ram, cert, verdict):
    mine = {(q, kind == C.STORE): frozenset(at) for (q, kind), at in cert.accesses.items()}
    return R.valued(ram, PLAY, cert, mine, [IO], sandwich=verdict.sandwich)


def test_the_sandwich_refuses_a_closure_that_claims_an_access_no_call_makes():
    """The whole state repeats after 256 calls, none of which store to ``$b406``: the
    closure's accesses are not theirs, and no more calls can make them so."""
    ram, cert = _closed_cert(TWINS)
    got = V.verify(ram, cert)
    assert not got.ok and got.failed == "inexact"
    assert got.sandwich == 257
    assert "1 accesses" in got.detail


def test_the_sandwich_refuses_a_closure_that_claims_a_value_no_call_fetches():
    """Accesses and edges agree, but the closure fetches ``imm``'s operand with a value no
    call does: the value facts are refused, naming them."""
    ram, cert = _closed_cert(TWINS_FETCH)
    verdict = V.verify(ram, cert)
    assert verdict.ok and verdict.sandwich == 257
    with pytest.raises(R.Unproven, match="fetches"):
        _valued(ram, cert, verdict)


def test_an_exact_closure_is_sandwiched_and_says_so():
    """:data:`PHASED`'s closure is exact: its first :data:`~awhbitahl.compose.PREFIX` calls
    make every access it claims, the first calls its value half doubles to every value fact,
    and the record says so."""
    ram, cert = _closed_cert(PHASED)
    verdict = V.verify(ram, cert)
    assert verdict.ok and verdict.sandwich == K.PREFIX
    got = _valued(ram, cert, verdict).record()
    assert got["claim"] == "sandwich" and got["sandwich"][0] == K.PREFIX
    assert got["sandwich"][1] == 1 << 16


@pytest.mark.parametrize(
    "n, played",
    [(K.PREFIX, True), (4 * K.PREFIX, True), (3 * K.PREFIX, False), (257, False)],
)
def test_played_tells_a_doubled_prefix_from_a_repeat(n, played):
    assert R._played(n) is played  # pylint: disable=protected-access
