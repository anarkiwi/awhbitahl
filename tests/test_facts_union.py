"""The one certified facts type (:class:`awhbitahl.facts.Facts`): its queries, the song-set
union (:func:`awhbitahl.facts.union`) and the synthetic join (:func:`awhbitahl.synth.join`)."""

import dataclasses
import types

from awhbitahl import facts as F
from awhbitahl import synth

#: Play at $1000 loads $20 and $21 at $1003, stores $22 at $1006; $1006 patched code.
SONG = F.Facts(
    accesses={(0x1003, False): frozenset({0x20, 0x21}), (0x1006, True): frozenset({0x22})},
    executed=frozenset({0x1000, 0x1003, 0x1006}),
    edges=frozenset({(0x1000, 0x1003), (0x1003, 0x1006)}),
    proven={0x1000: "certificate"},
    certificates=({"how": "certificate"},),
    states=({(0x1003, False): frozenset({0x20, 0x21})},),
    assumed=("a",),
    slots={(0x1003, False, 0): frozenset({0x20, 0x21})},
    bases={(0x1003, False, 0): frozenset({(0x20, 0), (0x20, 1)})},
    state_slots=({(0x1003, False, 0): frozenset({0x20, 0x21})},),
    state_bases=({(0x1003, False, 0): frozenset({(0x20, 0), (0x20, 1)})},),
    cells={0x22: (0, 1)},
    scratch=frozenset({0x22}),
    fetches={0x1007: (0x10,)},
)

#: A second song: it loads $22 (no longer scratch) and $30, bounds $22 to 2 and $40 to 7,
#: which no access of the first takes, and fetches $1007 as $11.
OTHER = F.Facts(
    accesses={(0x1003, False): frozenset({0x22, 0x30}), (0x1009, True): frozenset({0x40})},
    executed=frozenset({0x1000, 0x1003, 0x1009}),
    edges=frozenset({(0x1000, 0x1003), (0x1003, 0x1009)}),
    proven={0x1000: "closure"},
    certificates=({"how": "closure"},),
    states=({(0x1003, False): frozenset({0x22, 0x30})},),
    assumed=("a", "b"),
    slots={(0x1003, False, 0): frozenset({0x22, 0x30})},
    bases={},
    state_slots=({(0x1003, False, 0): frozenset({0x22, 0x30})},),
    state_bases=({},),
    cells={0x22: (2,), 0x40: (7,)},
    scratch=frozenset(),
    fetches={0x1007: (0x11,)},
)


def test_queries():
    assert SONG.addresses([0x1003, 0x1006]) == {0x20, 0x21, 0x22}
    assert SONG.touches(0x21) and not SONG.touches(0x30)
    assert SONG.reads(0x1004, fetched=True) and not SONG.reads(0x1004)
    assert SONG.ran(0x1006) and not SONG.ran(0x1009)
    assert SONG.summary()["entries"] == {"1000": "certificate"}
    assert SONG.summary()["sites"] == 2


def test_union_joins_the_song_set():
    got = F.union(SONG, OTHER)
    assert got == SONG | OTHER
    assert got.accesses[(0x1003, False)] == frozenset({0x20, 0x21, 0x22, 0x30})
    assert got.proven == {0x1000: "closure"}
    assert got.certificates == ({"how": "certificate"}, {"how": "closure"})
    assert got.assumed == ("a", "b")
    assert got.states[0][(0x1003, False)] == frozenset({0x20, 0x21, 0x22, 0x30})
    assert got.slots[(0x1003, False, 0)] == frozenset({0x20, 0x21, 0x22, 0x30})
    assert got.cells == {0x22: (0, 1, 2), 0x40: (7,)}
    assert got.fetches == {0x1007: (0x10, 0x11)}
    assert got.scratch == frozenset()


def test_union_drops_a_bound_the_other_side_reads_unbounded():
    """``$30`` is bound by one side and read, unbounded, by the other: no bound is left."""
    bound = F.Facts(accesses={(0x1003, False): frozenset({0x30})}, cells={0x30: (1,)})
    reads = F.Facts(accesses={(0x1003, False): frozenset({0x30})}, cells={})
    assert F.union(bound, reads).cells == {}
    assert F.union(bound, F.Facts(cells={})).cells == {0x30: (1,)}


def test_union_of_an_unproven_value_field_is_unproven():
    bare = F.Facts(SONG.accesses, SONG.executed)
    got = F.union(SONG, bare)
    assert got.cells is None and got.slots is None and got.scratch is None
    assert got.fetches is None and got.entry is None
    assert got.accesses == SONG.accesses


def test_union_of_entry_registers_and_driver():
    a = F.Facts(entry={"x": (0,), "y": (1,)}, driver=frozenset({(0xD400, True)}))
    b = F.Facts(entry={"x": (2,)}, driver=frozenset({(0xDC0D, False)}))
    got = F.union(a, b)
    assert got.entry == {"x": (0, 2), "y": (1,)}
    assert got.driver == frozenset({(0xD400, True), (0xDC0D, False)})


def test_per_state_of_different_song_sets_keeps_the_side_that_has_them():
    assert F.per_state((), ({1: frozenset()},)) == ({1: frozenset()},)
    two = ({1: frozenset({1})}, {1: frozenset({2})})
    assert F.per_state(two, ({1: frozenset({3})},)) == two


#: A synthetic call: it runs $1009, stores $40, bounds $22 to 5, $41 to 9 and $21, which the
#: song loads unbounded, to 3; it fetches $1007 as $12 and $100A, which no instruction the song
#: runs holds, as 1.
SYNTH = F.Facts(
    accesses={(0x1009, True): frozenset({0x40, 0x41}), (0x1003, False): frozenset({0x21})},
    executed=frozenset({0x1000, 0x1003, 0x1009}),
    edges=frozenset({(0x1003, 0x1009)}),
    proven={0x1000: "synthetic"},
    certificates=({"how": "synthetic"},),
    assumed=("s",),
    slots={(0x1009, True, 0): frozenset({0x40, 0x41})},
    bases={},
    state_slots=(),
    state_bases=(),
    cells={0x22: (5,), 0x41: (9,), 0x21: (3,)},
    scratch=frozenset({0x40}),
    fetches={0x1007: (0x12,), 0x100A: (1,)},
)


def _synthesized(facts):
    return synth.Synthesized(facts, (), (), 0, SONG, {})


def test_join_keeps_the_song_proof_and_cells():
    got = synth.join(SONG, _synthesized(SYNTH))
    assert got.proven == {0x1000: "certificate"}
    assert got.certificates == SONG.certificates and got.states == SONG.states
    assert got.state_slots == SONG.state_slots and got.assumed == SONG.assumed
    assert got.executed == SONG.executed | {0x1009}
    assert got.edges == SONG.edges | {(0x1003, 0x1009)}
    assert synth.unproven(SONG, _synthesized(SYNTH)) == {0x1009: frozenset({0x40, 0x41})}
    assert (0x1009, True) not in got.accesses and (0x1009, True, 0) not in got.slots
    assert got.cells == {0x22: (0, 1)}
    assert got.fetches == {0x1007: (0x10,), 0x100A: (1,)}
    assert got.scratch == frozenset({0x22, 0x40})


def test_join_of_song_facts_without_values():
    bare = F.Facts(SONG.accesses, SONG.executed)
    got = synth.join(bare, SYNTH)
    assert got.cells is None and got.slots is None and got.scratch is None
    assert got.executed == bare.executed | {0x1009}


def test_scratch_stays_beside_calls_that_only_store_it():
    """A byte one side holds scratch stays scratch beside a side that only stores it, and
    not beside one that loads it before any store."""
    stores = dataclasses.replace(SYNTH, accesses={(0x1009, True): frozenset({0x22})})
    loads = dataclasses.replace(SYNTH, accesses={(0x1003, False): frozenset({0x22})})
    assert F.kept_scratch(SONG, stores) == frozenset({0x22})
    assert F.kept_scratch(SONG, loads) == frozenset()


def test_synthetic_scratch_is_kept_where_another_run_never_loads_it():
    """The synthetic facts' scratch: a byte one run holds scratch, that another run never
    takes or only stores, stays scratch; a byte another run loads first does not."""
    run = types.SimpleNamespace(side=(0x1003, 0x1009), source=0, call=0, changed=())
    cert = ({"ok": True, "calls": 1},)
    one = dataclasses.replace(
        SYNTH,
        accesses={(0x1009, True): frozenset({0x40, 0x41}), (0x100C, False): frozenset({0x41})},
        scratch=frozenset({0x40, 0x41}),
        certificates=cert,
    )
    other = dataclasses.replace(
        SYNTH,
        accesses={(0x1009, True): frozenset({0x40}), (0x1003, False): frozenset({0x41})},
        scratch=frozenset(),
        certificates=cert,
    )
    assert synth._facts(0x1000, [run, run], [one, other]).scratch == frozenset({0x40})
