"""The parts of awhbitahl.components that need no native core."""

import random

import networkx as nx
import numpy as np
import pytest
from helpers import IO

from awhbitahl import components as C
from awhbitahl.native import CONST, REG, Digraph


def nx_condensed(deps, cells):
    """``(graph, condensation)`` of ``deps`` (``src -> loc``) over ``cells`` by networkx."""
    g = nx.DiGraph()
    g.add_nodes_from(cells)
    g.add_edges_from((s, c) for c in cells for s in deps.get(c, ()) if s in g and s != c)
    return g, nx.condensation(g)


def by_networkx(deps, cells, tainted):
    """``(closures, feed)`` by networkx's condensation and one search per tainted cell."""
    g, cond = nx_condensed(deps, cells)
    members = {n: frozenset(cond.nodes[n]["members"]) for n in cond}
    sinks = [n for n in cond if cond.out_degree(n) == 0]
    closed = [members[n].union(*(members[a] for a in nx.ancestors(cond, n))) for n in sinks]
    feed = set(tainted)
    for c in tainted:
        feed |= nx.ancestors(g, c)
    return tuple(sorted(closed, key=C.closure_order)), frozenset(feed)


def learner_result(persistent, deps, edges, sites):
    """A Learner result's bytes: ``deps`` ``{loc: srcs}``, ``sites`` ``{(pc, kind): locs}``."""
    pairs = [loc << 32 | src for loc, srcs in deps.items() for src in srcs]
    keys = [
        (pc << 2 | C._KINDS.index(kind)) << C.SITE_BITS | loc
        for (pc, kind), locs in sites.items()
        for loc in locs
    ]
    as_bytes = lambda v, t: np.asarray(v, t).tobytes()
    return {
        "persistent": as_bytes(persistent, np.uint32),
        "deps": as_bytes(pairs, np.uint64),
        "edges": as_bytes([a << 16 | b for a, b in edges], np.uint64),
        "sites": as_bytes(keys, np.uint64),
    }


def test_locations_are_named_as_addresses_registers_and_constants():
    assert C.location(0x00FB) == "$00FB" and C.location(CONST + 0x1003) == "#$1003"
    assert C.location(REG + 99) == "r99" and C.location(REG + 1) == C.REGISTERS[1]


def test_spans_sort_ranges_and_pairs_and_split_stepped_ranges():
    got = C.spans([range(0xB000, 0xC000), (0x10, 0x20), range(4, 9, 2)])
    assert got == ((4, 5), (6, 7), (8, 9), (0x10, 0x20), (0xB000, 0xC000))
    locs = [3, 4, 0x1F, 0x20, 0xB400, REG + 4]
    assert C.excluded(locs, got).tolist() == [False, True, True, False, True, False]


def test_closures_are_sink_components_with_their_ancestors_smallest_first():
    deps = {2: {1}, 3: {2, 4}, 4: {3}, 6: {5}, 7: {7}}
    g = C.Graph(deps, range(1, 8))
    assert len(g) == 6 and len(g.edges) == 5
    assert max(g.closed(range(len(g))), key=len) == {1, 2, 3, 4}
    cls, _ = C.closures(deps, range(1, 8))
    assert cls == (frozenset({7}), frozenset({5, 6}), frozenset({1, 2, 3, 4}))


def random_deps(rng):
    """A random dependence map over up to 40 cells, some sources outside them."""
    cells = rng.sample(range(0, 300, 3), rng.randrange(1, 40))
    deps = {c: set(rng.sample(range(0, 303, 3), rng.randrange(0, 5))) for c in cells}
    return deps, cells


@pytest.mark.parametrize("seed", range(60))
def test_the_graph_core_condenses_as_networkx_does(seed):
    rng = random.Random(seed)
    deps, cells = random_deps(rng)
    ref, cond = nx_condensed(deps, set(cells))
    g = C.Graph(deps, reversed(cells))
    assert set(g.edges) == set(ref.edges)
    members = {n: frozenset(cond.nodes[n]["members"]) for n in cond}
    assert sorted(map(frozenset, g.members), key=C.closure_order) == sorted(
        members.values(), key=C.closure_order
    )
    of = {frozenset(m): n for n, m in enumerate(g.members)}
    for n, m in members.items():
        mine = of[m]
        up = {of[members[p]] for p in cond.predecessors(n)}
        assert set(g.predecessors(mine)) == up
        ancestors = m.union(*(members[a] for a in nx.ancestors(cond, n)))
        assert g.closed([mine]) == [ancestors]
    assert {of[members[n]] for n in cond if cond.out_degree(n) == 0} == set(g.sinks())
    assert g.depth() == nx.dag_longest_path_length(cond)
    seeds = rng.sample(cells, rng.randrange(0, len(cells) + 1))
    closures, feed = by_networkx(deps, set(cells), seeds)
    assert g.ancestors(seeds) == feed
    assert C.closures(deps, cells)[0] == closures


def test_the_native_graph_refuses_edges_and_components_it_does_not_hold():
    with pytest.raises(ValueError, match="length"):
        Digraph(3, [0, 1], [1])
    with pytest.raises(ValueError, match="range"):
        Digraph(2, [0], [2])
    g = Digraph(2, [0], [1])
    with pytest.raises(ValueError, match="component"):
        g.predecessors(2)
    with pytest.raises(ValueError, match="component"):
        g.closed([[5]])
    assert len(Digraph(0, [], [])) == 0 and Digraph(0, [], []).longest() == 0


def test_learner_results_become_components_feeding_from_the_sites_they_taint():
    got = learner_result(
        persistent=[1, 2, 3, 0x0150, 0xB012],
        deps={2: {1, 2}, 3: {3}, 0x0150: {2}},
        edges=[(0x1000, 0x1002), (0x1002, 0x1005)],
        sites={(0x1002, "r"): {2}, (0x1005, "b"): {0xB012}, (0x1007, "v"): {3}},
    )
    comps = C._components(got, 10, (C.STACK, IO))
    assert comps.persistent == (1, 2, 3) and comps.calls == 10
    assert comps.deps == {2: frozenset({1}), 0x0150: frozenset({2})}
    assert comps.edges == {(0x1000, 0x1002), (0x1002, 0x1005)}
    assert comps.sites[(0x1005, "b")] == {0xB012} and comps.sites[(0x1007, "v")] == {3}
    assert comps.closures == (frozenset({3}), frozenset({1, 2})) and comps.feed == {1, 2}
    assert comps.feeding == (1,)


#: Three closures tied on size and smallest cell, each a sink with the ancestor 0.
TIED = {13: {0}, 35: {0}, 36: {0}}


def tied_comps(order):
    """Components over :data:`TIED`, the learner's arrays in the given cell `order`."""
    deps = {c: TIED[c] for c in order if c in TIED}
    return C._components(learner_result(order, deps, [], {(0x10, "r"): {13}}), 4, ())


def test_closures_tied_on_size_and_smallest_cell_are_ordered_by_their_members():
    want = (frozenset({0, 13}), frozenset({0, 35}), frozenset({0, 36}))
    for order in ([0, 13, 35, 36], [36, 35, 13, 0], [35, 0, 36, 13]):
        deps = {c: TIED[c] for c in reversed(order) if c in TIED}
        assert C.closures(deps, order)[0] == want
        assert tied_comps(order).closures == want
    assert sorted(want, key=C.closure_order) == list(want)
    assert C.closure_order({3, 1}) < C.closure_order({0, 1, 2})


def test_calls_are_driven_in_chunks_and_a_call_not_ending_at_its_rts_raises():
    asked, done = [], []
    C.drive(lambda n: asked.append(n) or "sp", 2 * C.CHUNK + 5, "t", done.append)
    assert asked == done == [C.CHUNK, C.CHUNK, 5]
    C.drive(lambda n: asked.append(n) or "sp", 3, "t")
    assert asked[-1] == 3
    stops = iter(["sp", "brk"])
    with pytest.raises(RuntimeError, match="after 4096"):
        C.drive(lambda n: next(stops), 3 * C.CHUNK, "t", done.append)


def ram_at(code, at=0x1000):
    """64 KiB with ``code`` at ``at``."""
    ram = bytearray(0x10000)
    ram[at : at + len(code)] = code
    return ram
