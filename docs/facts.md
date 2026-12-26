# Run facts

`awhbitahl.facts` gives the facts a lifter takes about a routine called again and again
(a periodic driver's play) from each of its start states: every instruction's data accesses,
the instructions run and the edges between them; the values its self-modified instruction
bytes and stored data bytes hold, the bytes dead at entry, and each access by its place in its
instruction with the base and index of indexed and indirect ones. Each start state is observed
once and proven by the one proof its model chooses ([planned.md](planned.md)). The result is
plain data: a frozen `Facts` of dicts, frozensets and tuples, which a consumer copies field by
field into its own type.

```python
from awhbitahl import facts as F
from awhbitahl import runfacts

io = ((0xB000, 0xC000),)   # the machine's I/O block
facts = runfacts.certify([state0, state1], play, io)          # every call
first = runfacts.certify([state0], play, io, calls=4096)       # the first 4,096 calls
facts.accesses             # {(pc, store): frozenset of addresses}, over every state
facts.states               # per state, in order, its own accesses
facts.cells                # {addr: tuple of values} of the stored data bytes it bounds
facts.fetches              # {addr: tuple of values} of the stored code bytes it bounds
facts.scratch              # frozenset of the bytes dead at entry
facts.slots, facts.bases   # {(pc, store, i): frozenset}, and per state state_slots, state_bases
masks.runs(F.song_data(facts, state0))  # [(lo, n)] of the bytes read, never written or run
```

`runfacts.certify(states, pc, volatile, limit=LIMIT, *, calls=None)` and `facts.certify(states,
pc, volatile, ..., calls=None)` take the same route. Calls enter `pc` with `A = 0` and the X, Y
and flags the call before left (the first with the core's reset values); the stack page and
`volatile` carry no state. One exception class is raised for every refusal, `facts.Unproven`
(`runfacts.Unproven` and `planned.Unproven` are the same class), and one cycle limit bounds every
call, `facts.MAX_CYCLES`: a call that does not return within it is refused. `limit`
(`facts.LIMIT`) is the most calls an observation runs.

## Length mode

`runfacts.certify(states, pc, volatile, calls=N)` and `facts.certify(states, pc, volatile,
calls=N)` give the facts of the first `N` calls from each start state and make no claim past
them: one observation plays the calls (`awhbitahl.observe.played`), and the facts are what
those calls do. Without `calls`, or with `calls=None`, every call is claimed, as the rest of
this page describes.

`calls` is one count for every state or a list of one per state, and an entry of the list may
be None: that state's facts claim every call. One call joins all its states as in
[one facts type](#one-facts-type), so `calls=[N, None]` gives the facts `facts.joined` gives of
the two states certified alone. Each certificate keeps its own state's `scope`: `{"calls": N}`
for a state played `N` calls, `{"calls": None}` for one claimed for every call. Per state played:

| field | length mode |
|---|---|
| `accesses`, `executed`, `edges` | those the calls make |
| `slots`, `bases` | each access by its place in its instruction, an instruction whose opcode byte some call stores, or whose accesses no fixed count splits, left out |
| `cells` | each byte some call stores, the stack page, the volatile spans and code bytes not also loaded as data aside: the value the state holds there and every value a call stores |
| `fetches` | each code byte some call stores: the value the state holds there and every value an instruction fetch meets |
| `scratch` | the bytes loaded and stored, code and the volatile spans aside, that no call loads before storing |
| `heights` | per instruction the values of `SP` it runs at, less `SP` at its call's entry (None without `calls`) |

No value set is widened past what the calls store or fetch, but for a byte an input reaches
([inputs](#inputs)). A call that does not return is refused (`Unproven`). States join as in [one facts type](#one-facts-type).
Each record has `form` and `kind` `"played"`, `calls` and `scope` `{"calls": N}`, and `exact`
`{"claim": "exact", "by": "play", "checked": {"calls": N}}`; `proven` is unchanged.

### Inputs

A volatile byte a call loads is an *input*: any byte at each load. The facts hold for every
answer or the entry is refused (`Unproven`, naming the input and the instruction it decides):

- The calls are run once more with each bit an input answers labelled, and the labels carried
  through registers, flags, the stack and memory, from one call into the next, by the bit
  rules forever mode's taint uses (`awhbitahl_core::taint::of_inputs`). A bit an instruction
  does not take from its operand gets no label: `AND #$01` keeps the label of bit 0 alone.
- The entry is refused where a labelled bit reaches the address of a load or store, the way a
  branch, `JMP`, `RTS` or `RTI` takes, the opcode or operand address of an instruction, or `SP`.
- A byte a labelled value is stored to may hold every value: its `cells` or `fetches` entry is
  all 256. A labelled value may be stored to a volatile byte: the facts give no value there.

Why the facts then hold for every answer: take two runs of the calls that differ in answers
only, and the first instruction at which they differ in address, access or successor. Up to it
both ran the same instructions on the same addresses, so by the bit rules every bit without a
label is equal in both. What decides that instruction's addresses and successor has no label,
so they do not differ there. The branches the calls run take labels too, so no value differs
unlabelled because of the way taken. The answers a load of an input gives, the device state it
changes and the order of the accesses are the consumer's to keep: `accesses` has every such load.

Forever mode refuses any load of a volatile byte.

## Forever mode

Without `calls` every call is claimed (`planned.certify`). Each distinct start state is
observed once by the native `Observation` (`awhbitahl.observe.Watched`), which runs on for more
calls as the model asks and is never restarted. `planned.model` reads what kind of routine the
calls show and `planned.decide` chooses the one proof that kind takes
([planned.md](planned.md#decision-table)):

| `kind` | `form` | proof | `exact.by` |
|---|---|---|---|
| `whole state repeats` | `certificate` | the calls to the first repeat of every tracked byte | `determinism` |
| `needed state repeats` | `certificate` | the calls to the first repeat of the needed bits | `taint` |
| `units apart, each repeating` | `segmented` | each unit repeats within the calls observed | `taint` |
| `units linked` | `composed` | each unit to close closed once over its links' values, the calls followed through it | `congruence` |
| `units linked` | `composed` | as above, the calls not followed: the observation run on until both sides agree | `sandwich` |

Where no kind is shown the observation runs on to twice the calls and the model is read again,
up to `limit` calls; past it the state is `Unproven`. A call that loads a volatile byte or does
not return is `Unproven`, and so is a closure that meets what the model lacks.

## One feed definition

Forever mode (`planned`) gives values by one rule. The *feed* of a start state is the stored
locations with a needed bit: a bit some branch or address depends on, directly or through a
value carried to a later call (`compose.needs` over one taint of each class of run), with
every bit of a byte fetched as an opcode, since it decides which instruction runs.

- Where every tracked byte repeats (determinism), every stored byte, data or code, holds its
  start value and every value a call stores, unwidened: the facts equal length mode's at the
  calls to the repeat, cells included.
- Otherwise (taint, units apart, closed units) a stored byte holds values only where every
  bit of it is needed; the others are open, and the record's `open` names each reason:
  `unneeded bits` (some bits needed, others not), `no bit needed` (a data byte outside the
  feed), `fetched as data` (a code byte fetched other than as an address, outside the feed),
  `every value` (a data byte that may hold every value).

Every value given is made by some call. `facts_where IN.pkl --cell ADDR` prints an open
byte's reason.

## Records

`proven` is `{pc: "certificate"}` on every route, and `assumed` is `runfacts.ASSUMED`. Each start
state's record in `certificates` is a JSON-ready dict:

| key | |
|---|---|
| `entry` | the entry certified |
| `form` | `certificate`, `segmented` or `composed` by the model's kind (above); `played` in length mode |
| `kind` | the model's kind; `played` in length mode |
| `closed` | whether some unit was closed over its links' values |
| `calls` | the calls the proof rests on: to the whole state's repeat, or the calls observed |
| `scope` | `{"calls": None}` for every call, `{"calls": N}` for the first `N` |
| `ok` | true: a refused state raises instead |
| `assumed` | `[]`: nothing beyond `runfacts.ASSUMED` |
| `feed` | the size of the feed ([one feed definition](#one-feed-definition)); forever mode only |
| `model` | forever mode only: `strategy`, `cut` (the PC calls are cut at, None for whole calls), `units` (per unit `[segments, kind, orbit or period]`), `closures` (per closed unit its counts) and `predicted` (the calls and situations the proof was predicted to take) |
| `cost` | counts of the work done ([cost records](cost.md)): `calls` observed, `situations` run, `classes`, `passes` (one, `observation` or `observe`), `discarded` situations, rejected `hints`, `refined` refinements by name |
| `exact` | the claim and the check that makes it hold ([exactness](#exactness)) |
| `slots`, `cells`, `fetches`, `scratch` | counts of what the state gives; in forever mode also `slots_open` and `fetches_open`, the instructions and code bytes left open, and `cells_open`, a count |
| `open` | forever mode: `{reason: [addresses]}` of each byte left open ([one feed definition](#one-feed-definition)) |
| `own` | what the join over the states takes from this one: `edges` (`[[pc, next], ...]`), `cells` and `fetches` (`{addr: [values]}` it gives the joined values, the byte it holds where it binds none), `dead` and `live`, and in forever mode `cells_open` and `fetches_open`, each ascending |

Accesses, slots and pairs are already per state (`states`, `state_slots`, `state_bases`). A
union's records follow its states in order, record `k` of state `k % len(states)`. [Fact
sources](factsources.md) reads them. Seconds per stage are in `planned.TIMINGS`, not the
record.

## Exactness

Every record holds `exact`: the claim its facts make and the check that makes it hold
(`facts.exactness`):

```json
{"claim": "exact", "by": "congruence",
 "checked": {"prefix_calls": 65536, "closure_laps": [657, 4599]},
 "only_claimed": {"accesses": 0, "edges": 0, "cells": 0, "fetches": 0}}
```

| `by` | the check | `checked` |
|---|---|---|
| `determinism` | every tracked byte repeats within the calls observed: every call is one of them again | `prefix_calls`, the calls observed |
| `taint` | the needed bits repeat, or every unit repeats apart, within the calls observed | `prefix_calls`, the calls observed |
| `congruence` | the calls are followed through each closed unit: exactly the situations they reach ([planned.md](planned.md#exactness)) | `prefix_calls` and `closure_laps`, per closed unit the core periods the calls take from the closure's start to a state met before |
| `sandwich` | the facts of every run made equal those of the calls alone, the observation run on until they do | `prefix_calls`, the calls observed |
| `play` | length mode: the calls asked for, played | `calls` |

The claim is `exact` on every record: each check refuses facts it does not prove (`Unproven`),
so no record claims an upper bound, and `only_claimed`, the elements the claim holds that the
calls do not make, is none. [Fact sources](factsources.md) gives each element its origins'
claims.

`footprint(facts, image)` gives the bool [65536] masks `(loaded, stored, code)` of any facts
with `accesses` and `executed`. `code` holds every byte of each executed instruction in each
form its opcode takes: the opcode `image` holds there and, for facts with `fetches`, every
opcode fetched there, so a self-modified opcode's longer form counts its operand bytes as
code. `song_data` is `loaded & ~stored & ~code`, and `runs(mask)` its inclusive `[lo, hi]`
runs.

## Fields

| field | |
|---|---|
| `accesses` | `{(pc, store): frozenset}` of each instruction's data accesses, joined over every state |
| `executed` | the instructions named by `pc` and the edges |
| `edges` | `(pc, next)` of consecutive instructions within a call |
| `proven` | `{pc: "certificate"}` |
| `certificates` | per state, in order, its record ([records](#records)) |
| `states` | per state, in order, its own `accesses` |
| `assumed` | what the facts rest on beside the check, `runfacts.ASSUMED` |
| `slots`, `bases` | `{(pc, store, i): frozenset}` of addresses and of `(base, index)` over every state ([slots](#slots)) |
| `state_slots`, `state_bases` | per state, its own `slots` and `bases` |
| `cells` | `{addr: tuple of values}` of the stored data bytes the facts bound, joined over the states ([`joined`](#one-facts-type)) |
| `fetches` | `{addr: tuple of values}` of each stored code byte the facts bound: its start value and every value an instruction fetch meets |
| `scratch` | the bytes loaded and stored, the stack page and `volatile` aside, that no call loads before storing |
| `entry`, `driver` | None: no route takes a machine or entry registers |

## Stored values

The observation keeps, per byte, a 256-bit set of every value a write stores there: a store, a
read-modify-write's store, a push, the return address a call pushes; and per code byte a
stored instruction may write, every value an instruction fetch meets. A byte holds no value
but these and its start value, so they are every value it held over the calls. Which of them a
record gives is the [one feed definition](#one-feed-definition)'s.

## Slots

A slot places each access in its instruction: `i` counts the accesses the core logs for one
execution, a `(zp),Y` or `(zp,X)` pointer's two bytes, then its data access; a
read-modify-write's load, then its store. `bases` gives `(base, index)` of the indexed and
indirect data accesses: `abs,X/Y` and `zp,X/Y` the operand and the index register (zero page
wrapping), `(zp),Y` the pointer word and Y, `(zp,X)` the pointer's address and the pointer. An
instruction whose run of accesses its per-execution count does not split, whose opcode a store
may write, or whose slots do not join to its accesses (`differ`), is open and left out. `i` is
stable per `(pc, store)` across states.

## Entry registers

Every call enters with `A = 0`. To certify calls entered with other registers, put
`entry.stub(pc, (A, X, Y, P))` into each state with `entry.entered(state, at, code)` and
certify entry `at`: the stub loads the registers and jumps to `pc`, so a call of `at` is a call
of `pc` entered with them; its own instructions are among the facts. `facts.certify`'s `entry`
and `machine` keywords are removed ([removed-0.8.md](removed-0.8.md)).

## One facts type

`Facts` is the one certified facts type: `facts.certify` and `runfacts.certify` give it, and
so do `runfacts.certify_call` (one call, `how` `call`) and `synth` (`Synthesized.facts`). A value
field a proof does not give is None. `trace.Facts` holds observed facts, for diagnostics only.

Its queries: `addresses(pcs)` (the data addresses of instructions `pcs`), `touches(a)` (a data
access takes `a`), `reads(a, fetched=False)` (also, with `fetched`, an executed instruction may
hold `a`), `ran(pc)` and `summary()` (JSON-ready counts and records).

`joined(parts, images=None, apart=False)` is the one join of facts: the facts of a song set
from those of its parts. `certify` gives it each start state's own facts and images; `union(a, b)` (also `a | b`) is `joined((a, b), apart=True)`, for songs
or entries proven apart.

- `accesses`, `executed`, `edges`, `slots` and `bases` are joined (`merge` on the dicts). An
  instruction with a data access and no slot in some part is open there, and has no slot in
  the join, joined or per state.
- `proven` is updated part by part; `certificates` and `assumed` are in order.
- `states`, `state_slots` and `state_bases` follow part by part: each part's states are the
  song set's. With `apart` they are joined state by state where both give as many states,
  else the side that gives any (`per_state`).
- `cells` and `fetches`: a byte some part bounds holds the values of every part that bounds
  it. Of a part that does not:
  - with `images` (one per part, each part a run of its own from its image), the byte has
    no bound where the part may change it (`cells`: it stores it, a byte only run aside;
    `fetches`: it stores it and an instruction it runs holds it); else the byte holds the
    image's value for the whole run, and that value is added;
  - without `images` the parts may share a run: the byte stays where the part never reads
    it (no data access takes it and, for `fetches`, no executed instruction may hold it),
    else it has no bound.
- `scratch` (`kept_scratch`): a byte stays scratch where every other part holds it scratch
  too or never loads it.
- `entry` and `driver`, where a part gives them, are joined register by register.
- A field None in any part is None.

Synthetic facts join the song facts by `synth.join`, not `union` ([synth.md](synth.md#the-join)).

## Unused modules

The routes before the planned pipeline, unused by any certify or synth route in 0.8.0, are
removed in 0.8.1 ([removed-0.8.md](removed-0.8.md)).

## Parallel states

Pass `workers=N` to `facts.certify`, `runfacts.certify`, `runfacts.played` or `planned.certify` to run
up to N distinct jobs concurrently in threads. The default is one. Each worker
holds its own observation and proof state, so choose N to fit available memory.
Results retain input order and duplicate states share work for equal call counts.
Inside `cost.recording()` execution stays serial to preserve accounting.

## Port-selected memory

Pass an [awhbitahl.banked.Map](bankmap.md) as `machine=` to
`runfacts.certify` for an exact joint orbit or a finite prefix. ROM and output
windows are keyed by effective port bits and start address. Stores under ROM
reach RAM. Output writes leave RAM unchanged. Reads of outputs or volatile RAM
refuse certification. The port data latch and direction register are part of
RAM. The orbit compares changed RAM, including the stack, and the
registers carried between calls. The port contributes its low three bits per
register until the first direct port read, which restores full register
values to all earlier keys. Lifter traces always preserve both bytes. Reaching the call limit without a repeat
raises `Unproven`.

`banks[pc]` holds the configurations observed at instruction entry.
`bank_accesses[pc, store, bank]` gives addresses at data access time and
`bank_fetches[address, bank]` gives instruction bytes. The ordinary
`accesses` field projects across configurations. Flat-address value bounds,
slots and scratch are unavailable on this route.

### Mapped operand values

A mapped certificate's `bank_values` maps
`(pc, store, bank, slot, address)` to the bytes the CPU read or wrote.
The slot is the data access number within one execution. A zero-page
pointer uses slots 0 and 1, followed by the data access. Read-modify-write
uses separate read and write slots. The bank is the effective CPU mapping
before the access, including stores to the port itself.

`bank_bases` uses the same key and holds `(base, index)` pairs for indexed
operands, with the pointer address and effective address for `(zp,X)`.
The instruction and address both stay in the key so a changed base or
mapping cannot attribute one address's values to another. These bus facts
do not imply a flat memory cell domain, especially for RAM under ROM.
`factsources` reports the originating state or synthetic run of each
`bank_value` and `bank_base`. The join omits both facts of a synthetic
store lacking a certified destination or a mapped output.

`bank_jumps[(pc, bank, pointer)]` contains the destinations reached by
an indirect JMP under that mapping using that pointer. The pointer is
the instruction's fetched operand word, including modifications made at
runtime. The banked proof takes the destination at the next instruction
boundary. Pairing both bytes at execution keeps vector updates and ROM
windows distinct. The processor reads the high byte within the same page.
