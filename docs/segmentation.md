# Composed orbits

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

A unit is followed through the phases of the units it reads. Upstream units of short orbit are
folded into its state; reads of the others are events. Between events the unit steps through
situations that read no unfolded link, and each such stretch is followed once and jumped over
after. Its orbit is the first repeat of its state at an event with the phase of its unfolded
upstream units; the least preperiod is found by bisection. The joint orbit is the largest
preperiod and the least common multiple of the periods, made least over the owned cells.

The segments' longest runs together must stay within the cycle limit.

## The certificate and its check

A `Composed` certificate records the cut, lead, segments and their registers, the units with
their cells, links and exports, the masks, the writable memory, each unit's orbit and the
joint one, and every access and edge the runs make. `verify` composes again from the recorded
layout and checks that:

- every run ends where its segment ends and holds to the run rules above;
- the units' orbits and the joint orbit are those recorded;
- the accesses and edges are those recorded;
- the taint of the runs gives exactly the recorded masks and, laid out again, the recorded
  units;
- every situation run, run again alone on a memory whose writable and stack bytes outside the
  units' cells, exports, links and segment stack bytes are changed, steps to the node it
  stepped to through the same class of run (`verify_transitions`);
- at `SAMPLES` calls spread over the first `PREFIX` calls of the orbit, the units' cells of the
  calls run whole are the composed nodes;
- the first `PREFIX` calls, run whole, make no access and take no edge the claim lacks, and
  each returns.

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
- commando `skydive_vibrato_pwl`: the header, then voice 2, voice 1 reading voice 2's note
  through a frequency-table overrun and the header, and voice 0 reading voices 2 and 1 and
  the header.
- emomyst `tempo_fx`: certified by its cover point at preperiod 517,759, period 151,768.
- ghouls song 20: no PC cuts its calls alike; its cover point certifies it.
