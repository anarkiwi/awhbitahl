# Composed orbits

> The composition below is unused by any certify or synth route since 0.8.0 and removed in
> 0.8.1 ([removed-0.8.md](removed-0.8.md)); its successor is [planned.md](planned.md).

`awhbitahl.compose` certifies a routine called again and again whose joint orbit is far
longer than any of its parts: three voices that each repeat within a few thousand calls can
repeat together only millions of calls away. [Segments](coverage.md#segments) cut calls at a
PC and certify each part on state no other part reads. Composition drops that condition: the
parts may read each other's state, and their orbits are composed along what they read.

`certificate.certify` takes this route where neither a cover point nor segments certify; the
result is a `Composed` certificate, and `runfacts.certify` proves its run facts from the same
runs. `certificate.COMPOSED_FIRST` takes it first, which tests use to hold it to the others.

## Segments and units

A call is cut at the first PC that every call reaches alike (`compose.cut_of`); the calls
before the cuts settle are left whole, as the lead. Each run of a segment starts from the
registers every run of it found (`regs`), and a run's registers are checked against the next
segment's at the end.

A segment that starts inside a subroutine reads the return address its caller pushed. Each
segment's stack bytes read before written are recorded from the traced calls (`stack`) and set
at its start, and every run of a segment must leave the next segment's stack bytes as that
segment starts with them; any other stack read before a write is refused (`stack`).

A unit is a set of segments followed together. Its node is the values, under their masks, of
the state cells it owns: a cell's owner is the unit that stores it last in the call. A unit
that stores a cell a later unit owns exports it: its node carries whether it stored the cell
and the value it left, and the owner takes that value as its own.

A unit's link is a cell it reads of another unit's node. Units are ordered so that each reads
only units before it; units that read each other, or store one cell in turns, are merged into
one. The order comes from what the runs read, never from where a call runs the segments.

## Masks

The masks are the bits of each state cell that some address or control transfer of a later
segment or call depends on. Every situation run is tainted bit by bit (`learn_units`, one
learner per segment, each run held to its starting registers), and the bits a segment's end
values need are those any later segment or call needs, to a fixed point (`compose.needs`).
A cross-read is a link only where some needed bit flows from it, and a link reads only those
bits.

Masks, units and the writable memory settle together in rounds: each round composes, taints
its situations, and lays the units out again from the facts, until nothing changes. The first
round starts from the facts of whole calls cut at the PC.

## Following a unit

A situation is a unit's node and the values of its links. Each distinct situation is run once,
as the unit's segments alone on a template of the memory with an undo log; every later call
that meets it is a lookup. A run is refused where it ends anywhere but its cut or the return,
reads a volatile address before writing it, or stores outside the writable memory.

An upstream unit is *exact* for a unit that reads it where every cell read of it is followed:
the unit is followed, or it is closed and the cells read are among its projection (below).
Exact upstream units of short orbit beside the others read, or whose period is no more than
the combinations of masked values the links read of them, are folded into the unit's state.
For each other exact upstream unit, folding it and keying its links on their values are both
sound; every combination of these choices is closed a situation at a time together, the one
that has run the fewest situations stepping next, and the first to close is kept. Folding
every one of them, the exact orbit, is kept over another that closed first where it closes
within `FOLD_FIRST` situations. Each run's accesses, edges and taint are checked once per
class of run. The kept folds are recorded, and a composition replayed from its record takes
them as given; a composition given folds that do not fit its units races instead.

A unit whose links all come from folded units is followed: it steps from its start, each
situation run once, and its orbit is the first repeat of its state.

A unit with any other link is closed. Such a link is keyed on the read-value classes of its
cell: the values, under the link's mask, that the cell takes over the source unit's nodes (and
those the units that may store it first leave). Where the unit has a projection (below) of
period `lam_p` and the link's source unit has a cycle of its own of period `lam_w` (its orbit,
or its projection where it is closed), the link is instead keyed on the unit's own phase
(*congruence*): at a node met at phase `i` of the projection, the link holds the values its
source holds at the calls `t` with `t ≡ i + next (mod g)`, `g = gcd(lam_p, lam_w)` (the call
`i` itself within the preperiods). A closed source contributes the nodes its closure reaches
at those calls of its own projection. The projection is found by closing the unit once over
the read-value classes; the unit is then closed again with congruence, and only that closure
is kept. Each link's `g` is recorded in the composition's `moduli` (0 where the link is
folded or keyed on its classes). From the unit's
start, every state reachable with each such link holding any of its values is stepped, and
each situation is run once: at a state, the situation is run with the links read so far at
every combination of their values, and a run that reads another link widens them. The
situations of a closed unit are its claim; its orbit is recorded as `(0, 0)` and the joint
period as 0. The joint period is never needed for the proof: every call's node of the unit is
one the closure reaches, since each call's link values are among those it steps with.

What a closed unit claims: the nodes reachable with each link at the values its source can
hold at the node's phase. That is the set of nodes its calls meet where the correlation
between the unit and its links runs through their periods: a link whose values at a phase
class are correlated with each other or with the unit's columns other than through the phase
(two links that always hold equal values, say) still lets the closure reach nodes no call
meets. Whether the facts are exact is not left to that: the sandwich (below) proves them
exact or refuses the certificate.

A closed unit's *projection* is the most columns of its node whose next values are, in every
situation run, a function of their own values and the folded phase. They have an orbit of
their own, followed from the start, and a later unit that reads only them may fold it.

The joint orbit, where no unit is closed, is the largest preperiod and the least common
multiple of the periods, made least over the owned cells. The segments' longest runs together
must stay within the cycle limit.

## The certificate and its check

A `Composed` certificate records the cut, lead, segments and their registers, the units with
their cells, links and exports, the masks, the writable memory, each unit's orbit and the
joint one, and every access and edge the runs make. `verify` composes again from the recorded
layout and checks that:

- every run ends where its segment ends and holds to the run rules above;
- the units' orbits (and, for a closed unit, its situations) and the joint orbit are those
  recorded;
- the accesses and edges are those recorded;
- the taint of the runs gives exactly the recorded masks and, laid out again, the recorded
  units;
- every situation run, run again alone on a memory whose writable and stack bytes outside the
  units' cells, exports, links and segment stack bytes are changed, steps to the node it
  stepped to through the same class of run (`verify_transitions`);
- at `SAMPLES` calls spread over the first `PREFIX` calls of the orbit, a followed unit's cells
  of the calls run whole are the composed nodes, and at every call of the first `PREFIX`, a
  closed unit's cells are among the nodes its closure reaches;
- the first `PREFIX` calls, run whole, make no access and take no edge the claim lacks, and
  each returns;
- where a unit is closed, the sandwich holds (below).

The transition reruns carry the proof. The composition follows only its tabulated transitions
(a situation to its next node, with its accesses and edges), so checking each transition once,
independently of the others and of the memory outside the claimed state, covers every step of
the claimed orbit at a cost in distinct situations rather than calls. The runs whole are a
bounded check of how the composition chains the transitions: they stop at `PREFIX` calls
whatever the orbit's length, so a claim is never verified by running its whole orbit.

They do not compare the whole memory's orbit. The composed orbit is that of the units' masked
cells, which repeat no later than the whole memory and often sooner: a byte no later run reads
(an output, or a counter that steers nothing) can keep the whole memory from repeating while
every access already has, so requiring the two orbits to be equal would refuse a correct claim.

## The sandwich

A closed unit's closure over-approximates: what its situation runs show is an upper bound `U`
on its calls' facts, and what its first `N` calls played show is a lower bound `L`. Where they
are equal the facts are exact, whatever the node sets.

- Accesses and edges (`certificate.verify`): the first `N = PREFIX` calls are run whole; while
  the closure claims an access or edge they do not make, `N` doubles. The certificate fails
  `"inexact"` where `SANDWICH` calls still do not make them, or where the whole state repeats
  first (no more calls can).
- Value facts (`runfacts.valued`): slots, base and index pairs, fetches, cells, their open
  sets and scratch are each built twice by the same steps, from the runs and lead (`U`) and
  from `N` calls played (`L`), starting at `FIRST` calls and doubling. Equal at any `N`,
  `L` is no more than the facts and `U` no less. Each part of `L` only grows with `N` and
  stays within `U`, so a part equal at one `N` is equal at every later one: once only the
  cells (`HELD`) differ, the calls after are played on the same machine recording only the
  values stored to the data bytes, a pass several times faster. The certificate is
  `Unproven` where they still differ at `SANDWICH` calls or after the whole state repeats,
  naming the facts that differ.

A call played that makes an access, edge or value the closure lacks is refused at once. The
record of a sandwiched certificate says `"claim": "sandwich"` and the `"sandwich"` calls
played, `[accesses, values]`; the lift never receives facts of a closure that the played calls did not reach.

## Run facts

The run facts of a `Composed` certificate come from its situation runs and its lead calls:
each data access placed in its instruction, the values each writable byte held when fetched
and as stored, and the bytes a run loads before storing. A unit's cell holds the masked value
of its node in a run, so its values are widened to every byte that agrees with one of them on
the mask; a byte no run stores holds what the lead left it. A code byte a run fetches other
than as an operand, stores, and no unit owns is bound by composing again with it held whole,
and left open where that is refused. A data cell that may hold every value bounds nothing and
is open, in this route as in the others. A byte is scratch only where no run of any segment loads
it before storing it.

## Reference cases

- commando: the header and the three voices are each a unit of their own.
- commando `skydive_vibrato_pwl`: the header (followed), then voice 2 (followed, the header
  folded), voice 1 reading voice 2's note through a frequency-table overrun (closed over its
  value classes, the header folded), and voice 0 reading voice 2's note the same way and
  voice 1's (closed, the header and voice 1's projection, its sequencer, folded).
- emomyst `tempo_fx`: certified by its cover point at preperiod 517,759, period 151,768.
- ghouls song 20: no PC cuts its calls alike; its cover point certifies it.
