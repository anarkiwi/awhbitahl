"""What synth's passes share (:mod:`awhbitahl.synthmemo`): a side's step is reused in a later
pass only where every domain answer and taint it read is unchanged."""

import numpy as np
import progs as W
import pytest
from cloudchaymber.kept import Kept

from awhbitahl import planned, synth, synthdomain
from awhbitahl import synthmemo as M
from awhbitahl.native import REG, Engine, Learner, Situations

#: Two song-data arms, each on its own table's bit.
TWO = """
play:   LDX cur
        LDA tab,X
        AND #$80
br:     BEQ one
        STA $C000
one:    LDA tab2,X
        AND #$40
br2:    BEQ two
        STA $C001
two:    INX
        CPX #$03
        BNE keep
        LDX #$00
keep:   STX cur
        RTS
cur:    .byte 0
tab:    .byte 1,2,3
tab2:   .byte 1,2,3
"""


def passes(src, *played, alike=()):
    """``(memo, labels, done per pass)``: :func:`awhbitahl.synth._rounds` of ``src`` at
    $1000 once per played set of ``played``, one memo across them; ``alike`` ``{label:
    value}`` a second state's bytes, its source searched from the second pass on."""
    img, labels = W.assemble(src, 0x1000)
    states, pc = [bytes(img)], labels["play"]
    if alike:
        other = bytearray(img)
        for k, v in alike.items():
            other[labels[k]] = v
        states.append(bytes(other))
    facts = planned.certify(states, pc, [W.IO])
    memo, clock, out = M.Memo(), synth._Clock(), []
    engine = Engine(pc, synth.MAX_CYCLES)
    every = [
        synth._source(i, s, pc, c, [W.IO])
        for i, (s, c) in enumerate(zip(states, facts.certificates))
    ]
    for n, bytes_ in enumerate(played):
        sources = every[: 1 if n == 0 else None]
        dom = synthdomain.domain(states, facts, [W.IO], pc, played=bytes_)
        memo.begin(dom)
        engine.vary(memo.variable.tobytes())
        ctx = synth._Context(
            states[0],
            pc,
            (W.IO,),
            dom,
            {},
            dom.native(),
            dom.bounds(states[0], {}),
            engine,
            {},
            (),
            memo.runs,
        )
        done = synth._rounds(ctx, facts, states, list(sources), clock, True, memo)[0]
        out.append({k: (v.outcome, v.why) for k, v in done.items()})
    return memo, labels, out


def test_a_byte_one_side_reads_changed_re_searches_that_side_only():
    """A table byte the second arm's search asks about turns played between passes: that arm
    is searched again, from the next situation, and the first arm's step reused. A byte of a
    situation the search never came to re-searches nothing."""
    tab2 = lab_of(TWO, "tab2")
    memo, lab, done = passes(TWO, (), (tab2,), (tab2, tab2 + 2))
    first, second = (lab["br"], lab["br"] + 2), (lab["br2"], lab["br2"] + 2)
    assert memo.searched == [{first, second}, {second}, set()]
    assert memo.reused == [set(), {first}, {first, second}]
    assert memo.misses[1] == {f"holds ${tab2:04X}": 1}
    assert [d[first] for d in done] == [done[0][first]] * 3
    assert [d[second] for d in done] == [
        ("closed", f"0#{k}: ${tab2 + k:04X}&40=4{k + 1}") for k in (0, 1, 1)
    ]


def lab_of(src, name):
    return W.assemble(src, 0x1000)[1][name]


def test_an_unchanged_domain_reuses_every_step():
    memo, _, done = passes(TWO, (), ())
    assert memo.searched[1] == set() and len(memo.reused[1]) == 2
    assert done[0] == done[1]


def test_a_byte_no_side_reads_changed_reuses_every_step():
    """$C0 is no table byte: its variability changes, no answer or taint does."""
    memo, _, _ = passes(TWO, (), (0x00C0,))
    assert memo.searched[1] == set()


def test_a_step_is_stale_where_its_side_s_taint_or_values_changed():
    """What a step noted is stale where a byte its situations read turning still changes its
    branch's taint, or a byte it asked about holds other values; not for a byte neither meets."""
    memo, lab, _ = passes(SCRATCH, ())
    side = (lab["br"], lab["side"])
    image = bytes(W.assemble(SCRATCH, 0x1000)[0])
    step = memo.next[side][0]
    engine = Engine(lab["play"], synth.MAX_CYCLES)

    def stale(still=(), dom=memo.dom):
        mask = memo.variable.copy()
        mask[list(still)] = False
        engine.vary(mask.tobytes())
        return step.noted.stale(engine, dom.native(), dom.bounds(image, {}), side[0])

    pad = range(lab["pad"], lab["pad"] + 8)
    assert not stale() and memo.variable[pad].all() and not stale(pad)
    assert stale([lab["st"]])
    held = memo.dom.held
    assert stale(dom=memo.dom._replace(held={**held, lab["st"]: 1 << 1}))
    assert not stale(dom=memo.dom._replace(held={**held, lab["cnt"]: 1 << 1}))
    asked = step._replace(asked={}, noted=1)
    assert memo._asked(asked, lambda n: n == 1) == ["search"]
    assert memo._asked(asked, lambda n: False) == []


def test_a_changed_fixed_field_drops_every_step():
    memo, _, _ = passes(TWO, ())
    dom = memo.dom._replace(code=~memo.dom.code)
    assert M.changed(memo.dom, dom) is None
    memo.begin(dom)
    assert memo.steps == {}


def test_changed_names_each_played_dependent_difference():
    _, _, _ = passes(TWO, ())
    img, lab = W.assemble(TWO, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    a = synthdomain.domain([bytes(img)], facts, [W.IO], lab["play"])
    b = synthdomain.domain([bytes(img)], facts, [W.IO], lab["play"], played=(lab["tab"],))
    assert np.flatnonzero(M.changed(a, b)).tolist() == [lab["tab"]]
    assert not M.changed(a, a).any()


def test_a_watched_domain_notes_answers_and_refuses_unwatched_reads():
    img, lab = W.assemble(TWO, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    dom = synthdomain.domain([bytes(img)], facts, [W.IO], lab["play"])
    asked = {}
    w = M.Watched(dom, asked)
    t = lab["tab"]
    assert w.song[t] and not w.song[lab["cur"]] and (t in w.init) is False
    assert w.holds(t, 0x81) and w.values(t, 1, 0x80) == [0x81] and w.kind(t) == "song data"
    assert w.written is dom.written
    assert asked[t] == {
        ("song",): True,
        ("init",): False,
        ("holds", 0x81): True,
        ("values", 1, 0x80): (0x81,),
        ("kind",): "song data",
    }
    for name in ("held", "stored", "variable"):
        with pytest.raises(AttributeError):
            getattr(w, name)
    with pytest.raises(TypeError):
        w.init[t]  # pylint: disable=pointless-statement


def test_synth_closes_alike_with_its_memo():
    """synth's result does not depend on the memo: each side's outcome and reason match a
    pass run with none."""
    img, lab = W.assemble(TWO, 0x1000)
    states = [bytes(img)]
    facts = planned.certify(states, lab["play"], [W.IO])
    got = synth.synth(states, lab["play"], [W.IO], facts, quiet=True)
    _, _, done = passes(TWO, ())
    assert {(s.branch, s.target): (s.outcome, s.why) for s in got.sides} == done[0]


INIT_ONLY = """
play:   LDA sel
        AND #$04
br:     BNE arm
        LDA cur
        EOR #$01
        STA cur
        RTS
arm:    STA $C000
        RTS
cur:    .byte 0
sel:    .byte 1
"""


def test_a_side_left_open_is_searched_on_over_the_sources_it_has_not_seen():
    """An arm no change of the first state takes, left open, is searched on from the step
    kept, over the second state's source only; it ends as a search of both would."""
    memo, lab, done = passes(INIT_ONLY, (), (), alike={"sel": 2})
    key = (lab["br"], lab["arm"])
    assert done[0][key][0] == done[1][key][0] == "open"
    assert memo.misses[1]["more sources"] == 1 and memo.searched[1] == {key}
    step = memo.next[key][0]
    assert step.start == 0 and [w[0] for w in step.window] == [0, 1] and step.noted
    img = W.assemble(INIT_ONLY, 0x1000)[0]
    other = bytearray(img)
    other[lab["sel"]] = 2
    states = [bytes(img), bytes(other)]
    facts = planned.certify(states, lab["play"], [W.IO])
    got = synth.synth(states, lab["play"], [W.IO], facts, quiet=True)
    assert next(s for s in got.sides if (s.branch, s.target) == key).why == done[1][key][1]


@pytest.mark.parametrize(
    "every, window, sources, why",
    [
        (None, ("a",), ("b",), "sources"),
        (("a",), (), ("a", "b"), "carried sources"),
        (None, ("a",), ("a",), None),
    ],
)
def test_a_step_is_reused_only_over_the_sources_it_searched(every, window, sources, why):
    memo, _, _ = passes(TWO, ())
    memo.begin(memo.dom)
    memo.steps = {"s": [M.Step((), 0, window, True, every, {}, None, (1, 2, 3), "after", {})]}
    step, more = memo.reuse("s", (), sources, None)
    assert not more and memo.misses[-1] == ({why: 1} if why else {})
    assert (step is None) == (why is not None)


def test_runs_keep_results_read_only_dropping_the_least_recently_used():
    runs = M.Runs(limit=3 * 16)
    made = []

    def run(n):
        def compute():
            made.append(n)
            return np.full(1, n, np.int64), np.full(1, n, np.int64), True

        return compute

    for n in (1, 2, 3, 1, 4, 1, 2):
        got = runs.get(n, run(n))
        assert got[0][0] == n and not got[0].flags.writeable
    assert made == [1, 2, 3, 4, 2] and (runs.hits, runs.misses) == (2, 5)
    assert list(runs.kept) == [4, 1, 2] and runs.size == 48


def context(src):
    """``(context, source, labels)`` of ``src``'s one state, for a side's search."""
    img, lab = W.assemble(src, 0x1000)
    states, pc = [bytes(img)], lab["play"]
    facts = planned.certify(states, pc, [W.IO])
    dom = synthdomain.domain(states, facts, [W.IO], pc)
    engine = Engine(pc, synth.MAX_CYCLES)
    engine.vary(M.variable(dom).tobytes())
    ctx = synth._Context(
        states[0],
        pc,
        (W.IO,),
        dom,
        {},
        dom.native(),
        dom.bounds(states[0], {}),
        engine,
        {},
        (),
        M.Runs(),
    )
    return ctx, synth._source(0, states[0], pc, facts.certificates[0], [W.IO]), lab


def test_a_search_runs_a_situation_s_changes_once():
    """:meth:`awhbitahl.synth._Search.ran` keeps a run per situation and changes."""
    ctx, src, lab = context(TWO)
    search, runs = synth._Search((lab["br"], lab["br"] + 2), None, ctx), ctx.runs
    change = ((lab["tab"], 0x80, 0x81),)
    first = search.ran(src, 0, change)
    assert search.ran(src, 0, change) is first and (runs.hits, runs.misses) == (1, 1)
    assert synth._takes(first[0], *search.side)
    assert search.ran(src, 0, ()) is not first and runs.misses == 2


def test_a_handler_s_stores_are_kept_per_pc_and_dropped_with_the_domain():
    img, lab = W.assemble(TWO, 0x1000)
    written = np.zeros(0x10000, bool)
    kept = {}
    got = synth._stores_of(kept, bytes(img), written, lab["br2"] + 2)
    assert got == {0xC001} and synth._stores_of(kept, bytes(img), written, lab["br2"] + 2) is got
    memo, _, _ = passes(TWO, ())
    memo.handlers[1] = got
    memo.begin(memo.dom._replace(written=~memo.dom.written))
    assert memo.handlers == {}


def test_stored_bits_are_solved_once_per_their_inputs(monkeypatch):
    """A domain of the same stored and fixed bytes takes its stored bits from ``solved``,
    each one a copy; other stored bytes are solved again."""
    img, lab = W.assemble(TWO, 0x1000)
    states, pc = [bytes(img)], lab["play"]
    facts = planned.certify(states, pc, [W.IO])
    calls = []
    real = synthdomain.FR.stored_bits

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(synthdomain.FR, "stored_bits", counted)
    solved = {}
    a = synthdomain.domain(states, facts, [W.IO], pc, solved=solved)
    b = synthdomain.domain(states, facts, [W.IO], pc, solved=solved)
    assert len(calls) == 1 and a.held == b.held and a.held is not b.held
    synthdomain.domain(states, facts, [W.IO], pc, played=(lab["tab"],), solved=solved)
    assert len(calls) == 2
    memo = M.Memo()
    got = memo.solve("k", lambda: {1: 2})
    got[1] = 3
    assert memo.solve("k", lambda: {}) == {1: 2}


def test_the_proofs_of_one_synth_share_what_they_solve(monkeypatch):
    """Every proof of a synth is given one ``Kept``, another synth's its own, and the
    outcome is that of proofs given none."""
    img, lab = W.assemble(TWO, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    given, share = [], True

    def watched(real):
        def call(*a, kept, **k):
            given.append(kept)
            return real(*a, kept=kept if share else None, **k)

        return call

    for name in ("stored_bits", "unreachable"):
        monkeypatch.setattr(synthdomain.FR, name, watched(getattr(synthdomain.FR, name)))
    args = [bytes(img)], lab["play"], [W.IO], facts
    got = synth.synth(*args, quiet=True)
    count = len(given)
    assert count > 2 and isinstance(given[0], Kept) and all(k is given[0] for k in given)
    share = False
    alone = synth.synth(*args, quiet=True)
    assert given[count] is not given[0]
    assert [s[:4] for s in got.sides] == [s[:4] for s in alone.sides]
    assert [r.changed for r in got.runs] == [r.changed for r in alone.runs]


#: An arm that never returns: the table's entries never set bit 7, which the arm needs.
HANGS = """
play:   LDX cur
        LDA tab,X
        AND #$80
br:     BEQ skip
hang:   INC count
        DEC count
        JMP hang
skip:   LDA tab,X
        AND #$40
br2:    BEQ out
        INC count
out:    RTS
cur:    .byte 0
count:  .byte 0
tab:    .byte 1,2,3
"""


REGS = """
play:   LDX cur
        LDA tab,X
        PHP
        PLA
        AND #$01
br:     BEQ out
        STY cur
out:    RTS
cur:    .byte 0
tab:    .byte 1,2,3
"""


@pytest.mark.parametrize(
    "src",
    [
        TWO,
        REGS,
        HANGS.replace(".byte 1,2,3", ".byte $81,2,3"),
        "play: INC n\n BNE play\n INC m\n LDA m\n CMP #$03\n BNE play\n RTS\nn: .byte 0\nm: .byte 0",
        "play: INC n\n JMP play\nn: .byte 0",
        "play: PLA\n PLA\n RTS",
        "play: LDA #$00\n PHA\n LDA #$01\n PHA\n RTS",
    ],
)
def test_a_call_s_way_is_its_traced_run_s(src):
    """An engine's ways are those of :func:`awhbitahl.synth._run`, whether the call returns,
    repeats its state, counts through memory or leaves its frame, and each call leaves the
    situation as it was for the next."""
    img, lab = W.assemble(src, 0x1000)
    pc, entry = lab["play"], (bytes(img), (1, 2, 0x30))
    engine = Engine(pc, synth.MAX_CYCLES)
    held = Situations.of_entries([(bytes(0x10000), (0, 0, 0x30)), entry], pc, 100)
    for changes in ((), ((REG + 8, 1, 1),), ((pc + 0x40, 0xFF, 7), (REG + 2, 0xFF, 9)), ()):
        pcs, _, returned = synth._run(*synth._apply(*entry, changes), pc)
        edges = set(zip(pcs[:-1].tolist(), pcs[1:].tolist()))
        for a, b in sorted(edges)[:40] + [(pc, pc + 0x99)]:
            assert engine.way(held, 1, changes, (a, b)) == ((a, b) in edges, returned)
        engine.way(held, 0, (), (pc, pc))


#: Bits masked, shifted, carried, pushed, stored over, read through pointers and jumped by.
MIXED = """
play:   LDA a
        PHA
        AND #$0F
        ORA b
        STA c
        ASL c
        ROL a
        PLA
        LSR
        BCC carry
        PHP
        INC b
        PLP
carry:  BVS over
        LDA ($20),Y
        ADC b
        BMI over
        TAX
        EOR a
        BIT c
over:   BEQ zero
        JSR sub
        CMP b
        BNE zero
        JMP (vec)
zero:   RTS
sub:    LDA #$00
        AND b
        ORA c
        STA b
        RTS
a:      .byte $5B
b:      .byte $C4
c:      .byte 0
vec:    .word zero
"""


@pytest.mark.parametrize("src", [TWO, REGS, MIXED])
def test_an_engine_finds_the_bits_a_learner_does(src):
    """The bits an engine finds for an instruction's way, whatever the entry, are those a
    learner of that call alone has for its control site."""
    img, lab = W.assemble(src, 0x1000)
    pc, rng = lab["play"], np.random.default_rng(3)
    entries = []
    for _ in range(12):
        mem = np.frombuffer(bytes(img), np.uint8).copy()
        data = [a for name, a in lab.items() if name in ("a", "b", "c", "cur", "tab", "tab2")]
        mem[data] = rng.integers(0, 3 if "cur" in lab else 256, len(data))
        mem[0x20:0x22] = lab.get("a", 0x2000) & 0xFF, lab.get("a", 0x2000) >> 8
        entries.append((mem.tobytes(), (int(rng.integers(256)), int(rng.integers(3)), 0x30)))
    held, engine, found = Situations.of_entries(entries, pc, synth.MAX_CYCLES), Engine(pc, 20000), 0
    varied = np.zeros(0x10000, bool)
    varied[data + [0x20]] = True
    engine.vary(varied.tobytes())
    vary = [range(a, a + 1) for a in np.flatnonzero(varied).tolist()] + [synth.C.STACK]
    for k, entry in enumerate(entries):
        learner = Learner({}, vary, bits=True)
        synth._machine(*entry).learn(learner, pc, 0, synth.MAX_CYCLES, 1)
        sites = np.frombuffer(learner.learned()["bit_sites"], np.uint64).astype(np.int64)
        want = {}
        for s in sites[sites >> 26 & 3 == 2].tolist():
            at = want.setdefault(s >> 28, {})
            at[s >> 8 & 0x3FFFF] = at.get(s >> 8 & 0x3FFFF, 0) | s & 0xFF
        for q in range(pc, max(lab.values())):
            assert engine.bits(held, k, q) == want.get(q, {}), hex(q)
        found += len(want)
    assert found > len(entries)


def test_a_candidate_that_never_returns_is_refused_without_its_trace(monkeypatch):
    """A candidate whose call takes the side and then repeats its state is refused as not
    returning, and one that misses the side as missing it, neither run to the cycle budget."""
    img, lab = W.assemble(HANGS, 0x1000)
    states, pc = [bytes(img)], lab["play"]
    facts = planned.certify(states, pc, [W.IO])
    real, traced = synth._run, []

    def run(*args):
        traced.append(real(*args))
        return traced[-1]

    monkeypatch.setattr(synth, "_run", run)
    got = synth.synth(states, pc, [W.IO], facts, quiet=True)
    sides = {(s.branch, s.target): s for s in got.sides}
    hung = sides[lab["br"], lab["hang"]]
    assert hung.outcome == "open" and "does not return within the cycle budget" in hung.why
    assert sides[lab["br2"], lab["br2"] + 2].outcome == "closed"
    assert traced and all(returned for _, _, returned in traced)


def test_a_refusal_names_a_side_missed_and_a_call_that_hangs():
    ctx, src, lab = context(HANGS)
    hang, arm = ((lab["tab"], 0x80, 0x81),), ((lab["tab"], 0x40, 0x41),)
    why = {}
    for side in ((lab["br"], lab["hang"]), (lab["br2"], lab["br2"] + 2), (lab["br"], lab["skip"])):
        search = synth._Search(side, None, ctx)
        why[side[1]] = [search.refusal(src, 0, c) for c in (hang, arm, ())]
    cycles, misses = "does not return within the cycle budget", "does not take the side"
    assert why[lab["hang"]] == [cycles, misses, misses]
    assert why[lab["br2"] + 2] == [misses, None, misses]
    assert why[lab["skip"]] == [misses, None, None]


#: A branch on a scratch byte play stores before a join it reads it after: eight calls apart in the entry of
#: ``pad`` they read, two values of ``st`` among them. Its side reads at a base no song uses.
SCRATCH = """
play:   LDX cnt
        LDA pad,X
        INX
        TXA
        AND #7
        STA cnt
        LDX st
        LDA next,X
        STA st
        STA scr
        LDA cnt
        AND #1
        BEQ on
        NOP
on:     LDA scr
        CMP #3
br:     BEQ side
        RTS
side:   LDA $3000,X
        STA $C001
        RTS
cnt:    .byte 0
st:     .byte 1
scr:    .byte 0
next:   .byte 0,2,1
pad:    .byte 0,0,0,0,0,0,0,0
"""


def test_a_change_is_tried_once_per_value_of_the_bits_deciding_the_branch():
    """The calls that hold one value in the bytes the branch depends on try each change
    once between them, though its scratch byte keys every call apart: two of the eight try."""
    img, lab = W.assemble(SCRATCH, 0x1000)
    facts = planned.certify([bytes(img)], lab["play"], [W.IO])
    got = synth.synth([bytes(img)], lab["play"], [W.IO], facts, quiet=True)
    once = next(s for s in got.sides if s.branch == lab["br"])
    assert once.outcome != "closed" and once.tried["keys"] == 8
    assert once.tried["repeats"] == 3 * once.tried["candidates"] > 0
