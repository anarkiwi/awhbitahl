# Segmentation by dependence graph, and orbit composition (design)

Status: a design. Nothing in this note is implemented in awhbitahl yet; the patch it builds on
(`segment-links`) is kept outside the tree until it is carried over.

## Problem

A routine called again and again, for example a music player's play routine, can have a
joint orbit far longer than any of its parts. Three voices that each repeat within a few
thousand calls can still have a combined first repeat hundreds of thousands of calls away.
[segments.md](coverage.md#segments) cuts calls at chosen PCs and certifies each part on the
state it reads. This only works when the parts share no state, or share only state that one
part carries alone.

The design below replaces "the parts share nothing" with an explicit graph of what they share:

1. Segment the routine by the strongly connected components (SCCs) of a cell dependence graph.
2. Classify each edge between segments by taint as data or control.
3. Compose the segments' orbits along the control edges with a trellis instead of the full
   product state.

## Segments from the dependence graph

The nodes are the state cells (memory bytes and registers) a call reads before writing. There
is an edge from `a` to `b` when a call's value of `b` depends on the entry value of `a`
(`taint.rs`, `Learn`). The graph is condensed to its SCCs (`graph.rs`). Each SCC is a set of
cells that must be followed together. The condensation is a DAG, and a segment is an SCC with
the code that writes its cells.

Learned control dependence over-approximates. `Learn` labels conditions per PC across loop
iterations, so a loop shared by several voices makes every voice's position control-dependent
on every other's. On commando this merges all three voices' `posoff`/`patoff`/`notec` into a
single SCC of nine cells. Segmenting by the graph needs control dependence per iteration (per
dynamic instance of the condition), not per PC.

## Per-edge taint classification

A cross-segment edge is classified by single-pass data taint. Each (segment, cell) source is
one bit, and a source is active only in runs of its own segment. The taint follows the
semantics table's value flow through registers, memory and the stack. It records which bits
reach:

- control: branch conditions and computed transfers;
- address: the effective addresses of loads and stores;
- data: stored values only.

An edge whose bits reach only stored data is a **data** edge. A data edge does not order the
segments: the downstream segment's control is independent of it. The cells it feeds are
**loose**: their values stay open in the facts, and nothing treats a loose cell as a constant.
An edge whose bits reach a condition or an address is a **control** edge, and becomes a link.

The rules a certificate keeps:

- verify re-derives the classification, and a break check covers a misclassified edge;
- every control link corresponds to an overrun or a mirror in the run facts, otherwise it is a
  facts bug;
- the control links form a DAG, and a cycle is an error to report, not to break.

On Skydive (cut at $1051; segment 0 the header, 1 to 3 the voices) the classification gives:

- data-only edges: vibrato and arpeggio table reads across voices, and two loose bytes;
- control edges: frequency-table overruns at the frequency lookup (`LDA freqsh,y` with
  `y = note * 2`), which carry one voice's note into the next voice's frequency state;
- the header's tempo counter and frame counter feed every voice by control;
- the control links form the DAG v2 to v1 to v0, with no cycle.

The edge set grows with the observation window, so it is learned until it stops growing, then
certified. A header cell whose storers have no dependences of their own (it is written from
constants only) is not linked: linking a cell with many values multiplies the search for no
gain.

## Orbit composition by trellis

With segments ordered by their control DAG, each segment is a deterministic machine. Its input
is the control values its upstream links deliver each call, and its output is its own state
and the control values it emits downstream. The joint orbit is the product of these machines.
Enumerating the product state is what makes the joint first repeat expensive.

A trellis composes them instead. Its stages are calls, and its nodes at a stage are the
reachable `(segment state, upstream link values)` pairs of one segment. The segments are
processed in topological order: a segment's trellis is built from the link values its
upstream segments' trellises emit. Each segment keeps only the distinct nodes per stage
(Viterbi-style merging of paths that reach the same node), so its cost is the number of
distinct nodes, not the product of the upstream periods.

A segment's period follows from the first stage at which its node set repeats together with
the upstream link sequence that drives it. The joint period is the least common multiple of
the segments' periods along each chain, and the preperiod is the largest preperiod along it.
The joint facts are the union of the segments' facts over their nodes, because a segment's
accesses depend only on its node.

What the certificate records and verify replays:

- the segments, their links and the classification of every cross edge;
- per segment, its node set per stage up to its repeat, and the link sequence it was driven by;
- the composed period and preperiod.

Verify checks that each segment's runs from its recorded nodes reproduce its successors and
emitted link values, and that the composition reproduces the joint repeat. This needs no run
of the whole product.

## Reference cases

- emomyst `tempo_fx`: the tempo effect sets 82 or 83 frames per row. The joint first repeat
  is at call 669,527 (preperiod 517,759, period 151,768); the unmodified song repeats at call
  8,084. The 44-cell SCC core (tempo, countdowns, positions, flags) is a genuine cycle from
  position to tempo to countdown to position, so this is one segment, and the cost is the
  song's real length, not a wrong fact.
- Skydive: three voice segments under a header, linked v2 to v1 to v0 by frequency-table
  overruns. This is the first target for the trellis.
- commando: needs per-iteration control dependence before its voices separate.
