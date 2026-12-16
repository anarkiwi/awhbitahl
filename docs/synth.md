# Synthetic facts

`awhbitahl.synth` reaches the code a song set leaves unrun. It changes only the bits a
frontier side needs in the entry state of a certified call, runs that one call, and certifies
it. Synthetic facts shape code (paths, copies, folding). They never give table extents, song
data or header sizes, so the proof of a synthetic path is the one call that takes it: the song
facts already cover the rest of every orbit.

```python
from awhbitahl import runfacts, synth

facts = runfacts.certify([s.memory for s in states], play, volatile)
got = synth.synth(states, play, volatile, facts)
got.facts                      # runfacts.Certified: what the accepted calls give
got.sides                      # Side(branch, target, outcome, why, tried, time) per frontier side
got.runs                       # Run(side, source, call, regs, changed, state) per accepted run
got.time                       # seconds per phase (synth.PHASES)
got.provenance("executed", pc) # "song", "synthetic" or None
synth.report(got)              # JSON-ready counts, phases and sides
```

`states` are the song set's start states (`provenance.State` or whole address-space images),
the first the image. `facts` are their certified facts.

## What a synthetic state may change

`synth.domain` sorts each byte by its kind:

| Kind | Bytes | Values |
|---|---|---|
| stored | bytes play stores, outside the stack page and the volatile ranges, patched operand bytes among them | `cloudchaymber.frontier.stored_bits` |
| init-only | bytes init writes, or the states disagree on, that play never stores and does not execute | the values the states hold |
| song data | bytes play reads, never stores, never executes and init leaves alone | any |
| fixed | everything else: code, and init-only bytes every state holds alike | none |

The unreachability proof and `stored_bits` take as `fixed` only the init-only bytes every state
holds alike: `fixed` claims a byte invariant. An init-only byte the states disagree on is
variable to the proof.

Registers `X`, `Y` and the flags of `P` take the values play's certified calls are entered
with. `A` is never changed. An index or pointer may take any value of its kind, but the run is
refused unless its loads stay within the song set's reach (see *Accepting a run*).

## Situations

A situation is a stored state: the entry of the first call of a census class of a start
state's certified calls (`components.Calls` over as many calls as its certificate covers,
each class's entry held by the census and restored, never replayed to). One native pass
(`class_accesses`) gives every class's data accesses.

- A class is a situation of a side where its call makes a data access at an instruction of
  the side's chain (`need`'s `path`). Where the chain makes none, the classes whose call
  executes the branch are used.
- Situations are keyed on the needed bits at the side's value roots. Two are one where each
  value root is the same location (a load root's last address read), last stored in the call
  by the same instruction, or not stored and holding the same bits of `need`'s mask.
- A state accepted in an earlier round is a source of one situation: its one call.

## Candidates

In each situation, the needed bits come from two sources:

- `cloudchaymber.frontier.need`: the value and address roots of the branch's chain, and the
  cubes of the values that take the side. A `cell` or `operand` root is its address, a `load`
  root the address the call reads there, a `register` root the register at entry. A root the
  call stores before it reads is not changed at entry.
- The data and address taint of the branch's way at call entry (`native.Learner`, with no
  control dependences, by bits), over the variable bytes and the registers.

Candidates are tried in this order, fewest bits first:

1. The first value root with the bits of each cube of its cover set. With several roots (a
   relation), the cover is the one the others' values give, the others as they are.
2. A load root's index and entry together: for each `(base, index)` the song set's
   certified accesses at the load hold with the base it reads now, an address root set to
   that index, and the entry it reaches set to a cube of the cover where it is not in it
   already.
3. Each tainted location with each tainted bit flipped alone, then with all of them flipped,
   where its kind allows the value.
4. In a relation, each other root over the values of its kind, where the first root's value
   is in the cover they give.

Each set is bounded by the roots, the cubes and the song set's accesses. Nothing is
enumerated past these sets.

## Accepting a run

The candidate's call is run once and checked in this order:

1. It takes the side.
2. It returns within `facts.MAX_CYCLES`.
3. It loads no volatile address.
4. It loads only where the song set does. An indexed or indirect load is checked against the
   song set's loads that share its mode and base operand. Any other load at an instruction
   the songs execute is checked against that instruction's song loads. A load at new code is
   checked against the song set's whole footprint.
5. It stores only to bytes the song set stores, the stack page or the volatile ranges.

Only then is the call certified (`runfacts.certify_call`): run again from the stored state and
seen alike, event for event. A refused candidate is never certified.

## Outcomes

| Outcome | Meaning | `why` |
|---|---|---|
| `closed` | a run took it, or an accepted call took it on the way | the source state, its call class and the changed `(loc, mask, value)` |
| `unreachable` | the code alone makes it so, whatever any variable byte holds: `cloudchaymber.frontier.infeasible` proves it with the fixed bytes fixed and the stored bytes held to their stored bits | the flag and its value |
| `unread` | every candidate that took the side read a byte the song set does not read there | those addresses |
| `open` | otherwise | situations, distinct keys, candidates, and refusals by reason; or that no certified call executes the branch |

A side is `unreachable` only where code makes it so: a flag a constant sets, a repeated test
of a byte nothing changes in between, a guard on every path, or a bit every store clears. A
side that depends on any data value (song data, an init-only byte the states disagree on, a
stored byte some store may set) is never unreachable: synth closes it, or it stays `unread`
or `open`.

## Fixpoint

After each round, the frontier, `stored_bits` and the unreachability proof are recomputed over
the song facts joined with the synthetic executed code, edges and fetches. Accepted states
become situations. Sides still `unread` or `open` are tried again from the new situations
only. The rounds end when one accepts nothing.

## The facts

`runfacts.certify_call(state, pc, volatile, regs)` gives one call's `Certified`: its accesses,
edges, slots and bases, the values its patched code held when fetched, the values the data
bytes it stores hold, the bytes it stores before loading, and one record (`how` `call`, the
state's digest, the registers). `Synthesized.facts` is their union:

- `proven` is `{pc: "synthetic"}`.
- `certificates` holds one record per run: `how`, `side`, `from`, `changed`, `ok` and
  `calls`.
- `states`, `state_slots` and `state_bases` are empty, so synthetic facts never reach a
  song's own facts.
- `cells` and `fetches` are the union of the calls' values; `scratch` the bytes every call
  holds scratch.

An element is synthetic where these facts hold it and the song facts do not
(`Synthesized.provenance`).

## Time

`Synthesized.time` and each `Side.time` hold the seconds spent per phase: `need`,
`situations`, `candidates` (taint and candidate sets), `runs`, `certification` and
`frontier` (the domain, frontier, `stored_bits` and unreachability recomputed per round).
`tools/synth_report.py` runs `synth` on saved song sets and prints each tune's frontier before
and after, its outcome counts, its phases, and each side's reason and time.
