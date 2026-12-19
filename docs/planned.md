# Planned certification: one observation, a model, one proof

A prototype (`awhbitahl/planned.py`, `crates/awhbitahl-core/src/planned.rs`) of certifying a
play routine's run facts without routes, budgets or re-checks. `planned.certify(states, pc,
volatile)` returns the same `Facts` type as `runfacts.certify`.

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

### Speed

Measured on fogbank under load (load average 8 to 30), 262,144 calls:

| tune | observation | stored-values pass alone |
|---|---|---|
| skydive | 131,000 calls/s | 364,000 calls/s |
| automatas | 47,000 calls/s | 436,000 calls/s |

Per call the observation does, beyond playing: one hash step per instruction and per data
access; an undo-log entry and a bitset update per store; per segment a copy of the registers,
a push per tracked column, and a pass over the class's first-access list for the
loaded-before-stored bytes; per new class a second, fully noted run. The split between these
was not measured. Automatas is slow because 137,434 of its first 129,000 calls are a new
class of its first segment (the sequencer reads a new address of song data), and each is run
twice.

"Facts in under a second" holds for a tune's playing length (4,096 to 65,536 calls). It does
not hold for the calls some tunes need before a repeat can be seen: the observation's length
is a property of the tune.

Tiering the recording within the one run (full emission while facts are new, columns and
stores only once they stop changing, back to full on a new class) is not implemented. The
class hash is what detects "something new", so it cannot be dropped; the first-access pass
and the per-segment column pushes can be. Whether that recovers most of the factor of three
on skydive is not measured.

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
  one of each is learned (automatas: 6.5 s to 0.85 s, the needs identical);
- each segment's learner runs on its own thread.

One round is used; a second gave identical needs on automatas and skydive. Its cost is inside
"model" in the tables. This is the one place a second native pass exists.

## Model

Computed by `planned.model` from the observation alone.

- **Whole state**: the first repeat of every tracked byte at the calls' entries
  (determinism), else of the needed bits of the feed (taint).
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
| the needed bits repeat | whole state repeats | taint | 0 |
| every unit is `run` | units apart, each repeating | each unit by the calls observed | 0 |
| every unit is `run` or `close`, and the least call a whole repeat could show at (the lcm of the known periods) is further off than closing costs | units linked | close each `close` unit once | at least `lam` x link values per unit |
| none of these | undecided | run the same observation on to twice the calls and model again, up to the limit (2,000,000) | |

One further rule: stored code bytes fetched other than as an address, outside the feed, are
bounded only by every byte repeating. Where the model shows such bytes and a whole repeat is
not known to lie past the limit, the observation runs on to that repeat (emomyst-orderlist_end).

Kinds seen: all five curated tunes and 14 variants are whole-state repeats (ghouls has no cut
at all; automatas is one unit that holds a stack byte, `$01FC`; both are simply repeats within
the calls observed, which is why they need no composition). Skydive and three variants are
units linked. `VOICES` is units apart.

Composition costs two to five times more than the certificate on a tune whose whole state
repeats soon because it runs every unit's situations, restoring and keying each, to prove a
repeat the observation already contains. Here such a tune runs no situation.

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
   Cost on skydive: two units, 8 and about 4 sweeps of 112,582 and 397,222 situations over
   657 phases, and walks of 657 and 4,599 steps: inside the 2.0 s of "close". The walks give
   each unit's true orbit, 657 x 11,808 = 7,757,856 and 4,599 x 11,808 = 54,304,992 calls, the
   known whole-state orbit, without playing it.
3. **Sandwich**. Where the calls cannot be followed (free links, a refinement), the facts of
   every run made are compared with the facts of the calls alone; while they differ the same
   observation runs on, to the limit. Equal: exact. A call that makes a fact the closures
   lack is `Unproven`, and so is a difference still there at the limit.

Calls before the closure's start are covered by L.

## What each existing route, check and pass becomes

| existing | here |
|---|---|
| route order in `certificate._joint` | the decision table |
| learn over 4,096 calls, probe, budgets | none; the observation runs on until the model decides |
| cover-point certificate | whole state repeats, by taint |
| `passes.closed()` for open fetches | whole state repeats, by determinism (same observation run on) |
| `Segmented` | units apart; or units linked with free links where voices share a cell |
| `Composed`, folds, races, rounds | units linked: each unit closed once, keyed from the model |
| structure found inside composition | the model, before any proof |
| `verify` (replay of the certificate) | the checks inside each situation's one run |
| `values` passes | the observation's own stores, fetches, slots and pairs |
| composed sandwich (2^20 prefix + value calls) | congruence; else the sandwich on the observation run on |
| second closure of a unit keyed on its phase | none; the core's phase is the key from the start |

## Results

Fogbank, 8 CPUs, load average 5 to 17 during the run; one process, tunes in turn. "Old" is
`runfacts.certify` at 5f617b1, measured once with six tunes in parallel, so its seconds are
inflated; the figures quoted in the brief for a quiet machine are commando 5.3, emomyst 3.4,
incoherent 2.9, skydive 80 to 99.

| tune | kind | calls observed | situations | exact by | seconds | old | facts |
|---|---|---|---|---|---|---|---|
| skydive | units linked | 65,536 | 509,804 | congruence | 3.2 | 59.0 | same |
| commando | whole state repeats | 131,072 | 0 | taint | 1.7 | 5.3 | same |
| emomyst | whole state repeats | 8,192 | 0 | determinism | 0.5 | 3.3 | same |
| ghouls (32 songs) | whole state repeats | 339,968 | 0 | determinism | 5.3 | 9.2 | same |
| automatas | whole state repeats | 262,144 | 0 | determinism | 9.8 | 20.0 | same |
| incoherent | whole state repeats | 16,384 | 0 | determinism | 0.5 | 2.9 | same |
| 10 emomyst variants (fast_slides, filter_switch, gate_off_pointers, high_pitch, hr_gate_off, keep_tables, moved_table, small_fx, vibrato_types, orderlist_end) | whole state repeats | 8,192 to 16,384 | 0 | determinism | 0.5 to 0.7 | 3.2 to 4.7 | same |
| emomyst-tables | whole state repeats | 8,192 | 0 | determinism | 0.5 | 3.5 | cell: 9 values fewer |
| emomyst-orderlists | whole state repeats | 1,048,576 | 0 | determinism | 24.5 | 120.4 | same |
| emomyst-tempo_fx | whole state repeats | 1,048,576 | 0 | determinism | 65.7 | 203.1 | same |
| emomyst-big_fx | whole state repeats | 2,000,000 | 0 | determinism | 48.2 | 127.6 | cell: 2 values more |
| emomyst-note_fx | units linked (free link `$1202`) | 16,384 | 15,054 | sandwich | 1.4 | 16.3 | cell +49 -168, fetch +6 -24 |
| emomyst-high_pitch_note_fx | units linked | 16,384 | 9,621 | sandwich | 1.2 | 20.3 | cell +64 -79, fetch +6 -21 |
| emomyst-track_tempo_fx | units linked | 32,768 | 22,632 | sandwich | 2.4 | 21.6 | cell +64 -408, fetch +5 -20 |

Skydive by stage: observe 0.62 s, model 0.54, close 2.00, facts 0.02. Repeated calls 0,
repeated situations 0, discarded 0, refinements 0. Earlier runs under heavier load: 3.9 to
7.7 s.

Small routines (`tools/planned_fixtures.py`): short, voices, peer, peer-long, leans, once,
outs, follows, leads, patches, long, phased, twins, twins-fetch, mini: all "same". Mini
(skydive's shape) takes 0.15 s against 60 s; peer-long is closed and exact by sandwich.

### The diffs

Every diff is in `cell` or `fetch`; executed, edges, accesses, slots, bases and scratch are
the same on every tune.

- **Which cells are in the feed.** A cell's values are certified only where the cell is in
  the feed. Here the feed is the written locations with a needed bit in some segment. The old
  certificate's feed is cell-level components of a whole-call learner; the segmented route's
  is per-segment feeds. emomyst-tables: `$107C` and `$107D` are in the old feed and no segment
  needs any bit of them. The three segmented variants and big_fx differ the same way in both
  directions. Not resolved: the two definitions should be made one.
- **Fetched code bytes under a closure.** In the three segmented variants `$1204`, `$120B`
  and others are fetched as data outside the feed; the closure leaves them open, the old
  route gave values. `$1202`, the free link, holds more values here.

## What remains for production

- One feed definition, so cells agree with the old routes or the old tests change.
- Fetched code bytes under a closure: key them in their unit's state.
- The model is numpy over whole columns at every doubling: 11 to 50 s of the three
  million-call variants. Incremental periods would remove it.
- Observation speed: the tiered recording above; a cheaper second run of a new class.
- The record: this prototype keeps the existing keys (`form` certificate / segmented /
  composed, `closed` a bool, `calls`, `cost` as counts, `exact`) and adds `planned` (kind,
  strategy, units, per-closure counts, predicted cost). `exact.by` gains `congruence`;
  `exact.claim` can be `bound` only when asked for. Seconds are in `planned.TIMINGS`, not the
  record. `cost` holds one attempt, one pass ("observation"), `refined` for named
  refinements.
- `planned.certify`'s join of states is a copy of `runfacts.certify`'s.
- `synth` reads compositions; `Observation.classes()` exposes each class's start (segment,
  pc, registers, feed), calls' and situations', but synth is not ported and was not run.
- Tests compare with `runfacts.certify` and with `tests/planned_oracle.py`, which only plays
  calls (it cannot play skydive's 54 million; for mini and peer-long it plays 2^17 and 47,414
  calls). The fixtures are imported from test files of the old routes.
- Inputs (`inputs.py`), remaps and driven segments are not handled.
