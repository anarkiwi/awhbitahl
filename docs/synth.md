# Synthetic facts

`awhbitahl.synth` reaches the code a song set leaves unrun. It changes only the bits a
frontier side needs in the entry state of a certified call, runs the call, and certifies the
orbit of every state it accepts. Synthetic facts shape code (paths, copies, folding). They
never give table extents, song data or header sizes.

```python
from awhbitahl import runfacts, synth

facts = runfacts.certify([s.memory for s in states], play, volatile)
got = synth.synth(states, play, volatile, facts)
got.facts                      # runfacts.Certified: what the synthetic orbits give
got.sides                      # Side(branch, target, outcome, why, tried) per frontier side
got.runs                       # Run(side, source, call, regs, changed, state) per accepted run
got.provenance("executed", pc) # "song", "synthetic" or None
synth.report(got)              # JSON-ready counts and sides
```

`states` are the song set's start states (`provenance.State` or 64 KiB images), the first
the image. `facts` are their certified facts.

## What a synthetic state may change

`synth.domain` sorts each byte by its kind:

| Kind | Bytes | Values |
|---|---|---|
| stored | bytes play stores, outside the stack page and the volatile ranges | `cloudchaymber.frontier.stored_bits` |
| init-only | bytes init writes, or the states disagree on, that play never stores and does not execute | the values the states hold |
| song data | bytes play reads, never stores, never executes and init leaves alone | any |
| fixed | everything else: code, and init-only bytes every state holds alike | none |

The infeasibility proof and `stored_bits` take every init-only byte as `fixed`: each holds only the values the states hold.

Registers `X`, `Y` and the flags of `P` take the values play's certified calls are entered
with. `A` is never changed. An index or pointer may take any value of its kind, but the run is
refused unless its loads stay within the song set's reach (see *Accepting a run*).

## Situations and candidates

Each start state's certified calls are run as a census (`components.Calls`), with as many
calls as its certificate covers. A situation is the entry of the first call of a census
class whose call executes the branch. Situations are keyed on the needed bits. Two
situations are one where each value root of the side's chain is the same location, last
stored in the call by the same instruction, or not stored and holding the same needed bits.

In each situation, the side's needed bits come from two sources:

- `cloudchaymber.frontier.need`: the value roots of the branch's chain, and the cubes of the
  values that take the side. A `cell` or `operand` root is its address. A `load` root is the
  address the situation's call reads at that instruction. A `register` root is the register
  at entry.
- The data and address taint of the branch's way at call entry (`native.Learner`, with no
  control dependences, by bits), over the variable bytes and the registers.

Candidates are tried in this order:

1. With one value root, the root with the bits of each cube of its cover set.
2. With several (a relation), the first root with each cube of the cover the others' values
   give, the others as they are. Then each other root over the values of its kind, where the
   first root's value is in the cover they give.
3. Each tainted location with each tainted bit flipped alone, then with all of them flipped,
   where its kind allows the value.

Nothing is enumerated past these sets.

## Accepting a run

A candidate is accepted only if all of these hold:

1. Its call takes the side.
2. Its call returns within `facts.MAX_CYCLES`.
3. Its call loads no volatile address.
4. Its call loads only where the song set does. An indexed or indirect load is checked
   against the song set's loads that share its mode and base operand. Any other load at an
   instruction the songs execute is checked against that instruction's song loads. A load at
   new code is checked against the song set's whole footprint.
5. Its call stores only to bytes the song set stores, the stack page or the volatile ranges.
6. `runfacts.certify` certifies the orbit from the changed state, and the certified orbit
   takes the side.
7. The certified orbit's accesses meet rules 3 to 5.

## Outcomes

| Outcome | Meaning | `why` |
|---|---|---|
| `closed` | a run took it, or an accepted orbit took it on the way | the source state, its call class and the changed `(loc, mask, value)` |
| `infeasible` | `cloudchaymber.frontier.infeasible` proves it, holding the fixed bytes fixed and the stored bytes to their stored bits | the flag and its value |
| `unread` | every candidate that took the side read a byte the song set does not read there | those addresses |
| `open` | otherwise | situations, distinct keys, candidates, and refusals by reason; or that no certified call executes the branch |

## Fixpoint

After each round, the frontier is recomputed over the song facts joined with the synthetic
executed code, edges and fetches. The `stored_bits` and the infeasibility proof are
recomputed over the same join. Situations then also come from the accepted states' certified
orbits. Sides still `unread` or `open` are tried again. The rounds end when one accepts
nothing.

## The facts

`Synthesized.facts` is a `runfacts.Certified` holding only what the synthetic orbits give:

- `proven` is `{pc: "synthetic"}`.
- `certificates` holds one record per run: `how`, `side`, `from`, `changed`, `ok` and
  `calls`.
- `states`, `state_slots` and `state_bases` are empty, so synthetic facts never reach a
  song's own facts.
- `cells` and `fetches` are the union of the synthetic orbits' values.
- `scratch` is the bytes every synthetic orbit holds scratch.

An element is synthetic where these facts hold it and the song facts do not
(`Synthesized.provenance`).

`tools/synth_report.py` runs `synth` on saved song sets. It prints each tune's frontier
before and after, its outcome counts and each side's reason.
