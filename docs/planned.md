# Planned certification: one observation, a model, one proof

How `runfacts.certify` and `facts.certify` prove every call of a play routine (forever mode,
[facts.md](facts.md#forever-mode)): `awhbitahl/planned.py`, `awhbitahl/observe.py` and the
native `Observation` of `crates/awhbitahl-core/src/planned.rs`. `planned.certify(states, pc,
volatile)` gives the one `Facts` type; the records are those of
[facts.md](facts.md#records).

## Principle

The calls are run once. Everything the proof needs is read off that run: what the calls access,
where they are cut, which memory each piece reads and writes, and how those values move from
call to call. The run's facts say what kind of routine this is, and the kind fixes the proof.
Nothing is tried and discarded.

## Observation

`Observation` (native) runs the calls from the start state and can be run on for more calls at
any time; it is never restarted. It emits:

- accesses, edges, exits, the values every store leaves and every fetch of a written
  instruction byte meets, placed slots and (base, index) pairs, bytes loaded before stored;
- the cut: after the first 64 calls, the first PC that calls 32..63 all arrive at the same
  number of times, more than once, by a backward branch or a JSR. The calls are segments
  between arrivals at it. No such PC: the calls stay whole;
- per segment (by position in the call): the locations it reads before writing, those it
  writes, those every run writes, and a column per read location of its value at each start;
- a column per location read before written by some segment, at each call's entry;
- a class per segment run: a hash of its instructions (bytes included), its data accesses and
  the index of each `(zp),Y`. A run of a known class adds no access, edge, slot or pair, so
  only its stores, fetch values and columns are recorded. A run of a new class is undone and
  run again with everything noted.

### Where it stops

The observation runs in chunks to the calls the model asks for. With a hint it stops early at
the first call whose entry state hashes as an earlier entry's did; the model then confirms the
repeat on the columns (`native.repeat_of`, `native.least_period`) before taking it, and a
repeat it does not take is a rejected hint (`cost.hints`), the observation running on.

### Cost

Per call the observation does, beyond playing: one hash step per instruction and per data
access; an undo-log entry and a bitset update per store; per segment a copy of the registers,
a push per tracked column, and a pass over the class's first-access list for the
loaded-before-stored bytes; per new class a second, fully noted run. The observation's length
is a property of the tune: some need many calls before a repeat can be seen.

## Needed bits

A needed bit is a bit of a location that some branch or some address depends on, directly or
through a value carried to a later call. The masks are used for three things: a repeat of the
needed bits alone proves the calls repeat (commando's whole state repeats at 86,534 calls on
needed bits and not on every byte within 131,072); a unit's state and links are keyed on
needed bits only; and a cell's certified values are widened to every byte that agrees on its
needed bits, as `runfacts` does.

They come from `Observation.learn`: a bit-level taint run of one segment run per class. It
is not emitted during the observation because its two inputs are known only at the end: the
set of written locations (the taint sources) and control dependence over the complete edge
set. It is therefore a pass over classes, not over calls. Two things made it cheap:

- classes that run the same instructions and access the same written memory taint alike, so
  one of each is learned;
- each segment's learner runs on its own thread.

One round is used (`ROUNDS`). This is the one place a second native pass exists.

## Model

Computed by `planned.model` from the observation alone.

- **Whole state**: the first repeat of every tracked byte at the calls' entries
  (determinism), else of the needed bits of the feed (taint), found natively over the columns
  (`repeat_of`, `least_period`).
- **Boundary constants**: a location with one value at every start of a segment in the
  window.
- **Keys** of a segment: locations it reads before writing that vary and have needed bits.
- **Units**: strongly connected components of "segment j writes a key of segment s". A
  component whose joint state does not repeat in the window is split into its segments.
- **State** of a unit: keys only its own segments write. **Links**: every other key.
- **Behaviour** of a unit:
  - `run`: its state together with that of every unit above it repeats within the window.
    Proven by determinism of that closed set; nothing further to do.
  - `close`: otherwise. Its **core** is the state whose columns are each periodic in the
    second half of the window (period `lam`); the **rest** is the remaining state.
- **Link periods**: a link whose every writer is a `run` unit or a core cell of a closed unit
  has a period, read from its column. Any other link is **free**: it may hold any value seen
  at any segment start.

## Decision table

`planned.decide`, a function of the model:

| what the model shows | kind | proof | situations |
|---|---|---|---|
| every byte repeats within the calls observed | whole state repeats | determinism: the calls observed are all the calls | 0 |
| the needed bits repeat | needed state repeats | taint | 0 |
| every unit is `run` | units apart, each repeating | each unit by the calls observed | 0 |
| every unit is `run` or `close`, and the least call a whole repeat could show at (the lcm of the known periods) is further off than closing costs | units linked | close each `close` unit once | at least `lam` x link values per unit |
| none of these | undecided | run the same observation on to twice the calls and model again, up to the limit (2,000,000) | |

One further rule: stored code bytes fetched other than as an address, outside the feed, are
bounded only by every byte repeating. Where the model shows such bytes and a whole repeat is
not known to lie past the limit, the observation runs on to that repeat.

A routine whose whole state repeats within the calls observed runs no situation, whatever its
units: the observation already contains its repeat.

## Proof of a closed unit

`Observation.close` explores from the state the observation stopped at. A node is (core phase
`i`, needed bits of the rest). At each node the unit's segments are run with each link holding
each value it may hold: for a periodic link, the values at calls congruent to `i` modulo
gcd(`lam`, link period); for a free link, every value seen. Only links a run reads are varied.
Each situation is run once. In the same run it is checked that:

- the run reads only its state, links, boundary constants and declared unneeded locations;
- it writes only what the calls wrote, and every location every call wrote;
- every boundary constant it writes holds its value at the end;
- the segment ends at its cut or return;
- the core's next row is the observed one;
- a free link cell it writes is left with a known value. One that is not is a **stray**: it
  is added and the units reading that cell are closed again ("link values" refinement).

A refused core cell is moved to the rest and that unit closed again ("core" refinement). Any
other failure is `Unproven`, by name.

### Soundness

Claim: from the call the closure starts at, at every segment start the unit is at one of its
nodes, constants hold, and links hold candidate values. Induction over segment runs in time
order: the run that starts so is one of the situations explored, so its writes passed the
checks, which re-establish the claim for the next start. Periodic links are sound because
their writers are proven periodic first (units are closed in dependency order, and a closed
unit's core is proven by its own closure). Free links are sound by the stray check: every
value any unit can leave is in the set every reader was closed over.

Under congruence the induction runs over the situations the walk of the calls reaches: a
situation a check refuses steps to no node, and the closure is refused only if the walk
reaches one. The walk is the system's own because the links' periods are proven from their
writers before the unit is closed. Without a walk, every situation is held to the checks.

Each limit is a proof or a named refusal, with a test in `tests/test_planned.py`:

- A run that breaks a write set, a read set or a boundary constant in a situation the calls
  reach is refused by the check's name (`read`, `write`, `must`, `held`, `segments`).
- Where the links' joint period over `lam` exceeds `WITNESSES` phases there is no walk, and
  every situation is held to the checks.
- A closure past `SITUATIONS` situations is refused as `ceiling`: a guard, not a budget.
- A stored code byte fetched other than as an address is needed in every bit, so the unit
  that writes or reads it is keyed on all of it.

### Exactness

The closure is an upper bound U. The observation is a lower bound L. Three arguments make a
result exact:

1. **Determinism / taint**: the calls observed include a full period; nothing else exists.
2. **Congruence** (skydive). The links of a closed unit are periodic, so the unit's
   environment at call `t` is exactly `t` modulo M = lcm(`lam`, link periods). The real
   system is therefore (node, `q`) with `q` = (call - phase) / `lam` modulo m = M / `lam`, and
   it is deterministic. What is followed: the real state at the call the closure starts at,
   (start node, q = 0), a period of the core at a time. For each node at phase 0 one sweep
   through the unit's situations as bit sets over `q` gives where each `q` comes back to;
   walking that map from the start until a state recurs gives every phase-0 state the calls
   meet; one more sweep from those gives every (node, `q`) and so every situation the calls
   run. That set is exactly the calls' from that call on: both tail and cycle are real,
   because the walk starts at a real state and each step is the system's own. Situations
   outside it are U's alone: the facts are those noted before the closure, with the values
   the situations reached store and fetch and what each class they run first noted.
   The walk's steps are the record's `closure_laps`; times the core's period they give each
   unit's true orbit in calls without playing it.
3. **Sandwich**. Where the calls cannot be followed (free links, a refinement), the facts of
   every run made are compared with the facts of the calls alone; while they differ the same
   observation runs on, to the limit. Equal: exact. A call that makes a fact the closures
   lack is `Unproven`, and so is a difference still there at the limit.

Calls before the closure's start are covered by L.

## What the earlier routes became

The earlier routes are removed in 0.8.1 ([removed-0.8.md](removed-0.8.md)).

| earlier | here |
|---|---|
| route order in `certificate._joint` | the decision table |
| learn over 4,096 calls, probe, budgets | none; the observation runs on until the model decides |
| cover-point certificate | needed state repeats, by taint |
| `passes.closed()` for open fetches | whole state repeats, by determinism (same observation run on) |
| `Segmented` | units apart; or units linked with free links where voices share a cell |
| `Composed`, folds, races, rounds | units linked: each unit closed once, keyed from the model |
| structure found inside composition | the model, before any proof |
| `verify` (replay of the certificate) | the checks inside each situation's one run |
| `values` passes | the observation's own stores, fetches, slots and pairs |
| composed sandwich (2^20 prefix + value calls) | congruence; else the sandwich on the observation run on |
| second closure of a unit keyed on its phase | none; the core's phase is the key from the start |

## Results

Measured once at the prototype's end, against `runfacts.certify`'s earlier routes, and not kept
up to date: every curated tune and variant gave the same facts but in `cell` and `fetch`, where
the values follow the
[one feed definition](facts.md#one-feed-definition). The tests compare with
`tests/planned_oracle.py`, which only plays calls.

### The diffs

Every diff is in `cell` or `fetch`; executed, edges, accesses, slots, bases and scratch are
the same on every tune.

- **Cells.** Values follow the [one feed definition](facts.md#one-feed-definition). A whole
  state repeating by determinism gives every stored byte's values; play over the calls to
  the repeat gives the same facts in every field (`tools/planned_facts.py --modes`:
  emomyst-tables, big_fx). Under taint or a closure a byte holds values only where every bit
  is needed, and the record's `open` names why each other byte is open.
- **Every difference against play.** `tools/planned_facts.py --ref DIR --explain CALLS`
  plays the calls and sorts each difference: on tables, big_fx, note_fx,
  high_pitch_note_fx and track_tempo_fx every value given is made by play within 2,000,000
  calls, every value the references give and these leave open is under a reason in `open`,
  and no reference value play does not make is kept.

## Limits

- Loads of a volatile byte (inputs), remapped addresses and segments driven by a host between
  calls are refused, not modelled: `facts.certify`'s `inputs` and `machine` keywords are removed.
- A closure past `SITUATIONS` situations is refused (`ceiling`); an observation past `LIMIT`
  calls with no proof chosen is refused.

## After 0.8.0

- **Incremental model.** The model is computed afresh over whole columns at every doubling of
  the calls; incremental periods would make each model cost the new calls alone.
- **A cheaper new-class path (closed without a redesign).** A run of a new class is run
  twice, the second time fully noted. On a routine where nearly every call is a new class
  (automatas, whose sequencer reads a new address of song data each call) the observation
  runs about 39,000 calls/s, against 64,000 for the orbit (which logs accesses and digests
  RAM every call), 115,000 for a run with a full access log (`run_to_rts_accesses`) and
  373,000 for plain play (`run_to_rts`). Measured on Automatas song 0, 200,000 calls, two runs
  agreeing to within 3%.

  Of the observation's time, the fresh runs of new classes take 66% (139,237 of 799,808
  segment runs): the noted re-run 24%, `Placed::add` 4%, and the bookkeeping after it (class,
  feed, access and edge firsts, sorts, `wrote` and column tracking) 38%. First runs take 19%,
  the state hash 5% and the rest (columns, firsts, shapes) 10%: about 24 µs per new class
  against 1.3 µs per first segment run. The logged run bounds a logged observation at about
  three times today's rate; feeding the new class's noting from the plain run's log saves the
  re-run only, and the bookkeeping would need a redesign of the observation's core. With
  every tune within its time bar that is not taken; reopen it from these numbers if a tune
  with many classes becomes slow.

  `python tools/observe_cost.py SID [--calls N] [--song K] [--only MODES]` prints calls/s per
  mode; `--spy PY_SPY --profile OUT` profiles the observation natively, and `--share
  --profile OUT` reads a profile into its parts.
- **Link values are closed over their needed bits.** A free link a closure leaves another
  value at is widened, once, to a value of every pattern of the bits its readers need, and the
  units reading it are closed again: each link is widened at most once, so the closures end, or
  refuse at the situation ceiling. Taking each stray as one more value instead let a unit that
  counts through an operand byte it also writes (emomyst-orderlists' unit 3, links $1202, $15D6,
  $15DD, $1211) gain one value per round, each round closing over more situations than the
  last. The decide rule for code bytes fetched as data stays: without it emomyst-orderlist_end
  is proven as units apart by taint with fewer cells than by determinism, and orderlists
  reaches the ceiling (`tools/planned_closes.py emomyst-orderlists.sid --no-moving`).
  That refusal comes only after about six minutes: a refusal that slow is a wrong fact to
  find before the decide rule's removal is considered again, starting from why widening
  there yields so many situations.
