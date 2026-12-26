# Synthetic facts

`awhbitahl.synth` reaches the code a song set leaves unrun. It changes only the bits a
frontier side needs in the entry state of a certified call, runs that one call, and certifies
it. Synthetic facts shape code (paths, copies, folding). They never give table extents, song
data or header sizes, so the proof of a synthetic path is the one call that takes it: the song
facts already cover the rest of every orbit.

```python
from awhbitahl import planned, synth

facts = planned.certify([s.memory for s in states], play, volatile)
got = synth.synth(states, play, volatile, facts, **cells.synth_bounds(layout))
got.facts                      # facts.Facts: what the accepted calls give
got.sides                      # Side(branch, target, outcome, why, tried, time) per frontier side
got.runs                       # Run(side, source, call, regs, changed, state, facts, round, kinds)
got.time                       # seconds per phase (synth.PHASES)
got.provenance("executed", pc) # "song", "synthetic" or None
synth.report(got)              # JSON-ready counts, phases and sides
paths = synth.join(facts, got) # the song facts with the synthetic paths
```

`states` are the song set's start states (`provenance.State` or whole address-space images),
the first the image. `facts` are their certified facts. `objects`, `dispatch` and `tables` come
from the memory model of the song facts (darc-cyty's `cells.synth_bounds` of a `Layout` of
them; see *Objects and dispatch tables*); without them synth stays within the bytes the song set
itself stores and reads.

## What a synthetic state may change

`synthdomain.domain` sorts each byte by its kind:

| Kind | Bytes | Values |
|---|---|---|
| stored | bytes play stores, outside the stack page and the volatile ranges, patched operand bytes among them; and the other bytes of an object play stores into that are not song data | `cloudchaymber.frontier.stored_bits`; an object's other bytes the union of its stored bytes' values too |
| init-only | bytes init writes, or the states disagree on, that play never stores and does not execute | the values the states hold; any, for a dispatch's selector byte in the selector tier (*Selector bytes*) |
| song data | bytes play reads, never stores, never executes and init leaves alone, but a dispatch's handler tables | any |
| fixed | everything else: code, a dispatch's handler tables, init-only bytes every state holds alike, and bytes only a synthetic run's store names | none |

A byte play's own code stores is play state, not song data, even where only a synthetic run
reaches that store: no certified call stores it, so it holds the states' value. `synth` finds
these bytes as a fixed point. It synthesizes, takes every song-data byte a store of an
accepted run names, and every byte of an object (*Objects and dispatch tables*) it names that
no certified call stores, takes them out of song data and out of the objects' varied bytes
(`domain(..., played=)`), and synthesizes again until no new byte is found. The set only
grows, so this ends.

The unreachability proof and `stored_bits` take as `fixed` only the init-only bytes every state
holds alike: `fixed` claims a byte invariant. An init-only byte the states disagree on is
variable to the proof.

Registers `X`, `Y` and the flags of `P` take the values play's certified calls are entered
with. `A` is never changed. An index or pointer may take any value of its kind, but the run is
refused unless its loads stay within the song set's reach (see *Accepting a run*).

## Situations

A situation is a stored state: the entry of the first call of a census class of a start
state's certified calls (`components.Calls` over as many calls as its certificate covers,
each class's entry held by the census and restored, never replayed to). Each class's first
call is run once from its restored entry, its data accesses kept as a 16-bit instruction, a
store flag and a 16-bit address per access, paged by class, beside the distinct instructions
it executes. A search works on the slices of the classes it reaches, never the whole log.

- A class is a situation of a side where its call makes a data access at an instruction of
  the side's chain (`need`'s `path`) after the chain's last branch or patched transfer (an
  indirect `JMP`, or a `JMP` or `JSR` whose operand does not name the chain's next
  instruction) whose way the side does not need. Where the chain makes none there, the
  classes whose call executes the branch are used.
- Situations are keyed on the needed bits at the side's value roots. Two are one where each
  value root is the same location (a load root's last address read), not stored in the call
  and holding the same bits of `need`'s mask. For multiple roots, the search evaluates
  one row of the relation at a time with the remaining inputs fixed. No global mask is
  available, so the key retains the full entry values. A root the call stores before it reads keys
  each class apart: its entry value decides nothing, and the store's own inputs (the path to
  it, the bytes it reads) differ from call to call.
- A state accepted in an earlier round is a source of one situation: its one call.
- A start state whose record is `closed` (a unit closed over its links' values,
  [planned](planned.md#proof-of-a-closed-unit)) is not replayed: its calls may be far more
  than were observed. Its situations come from the one observation instead: per class of
  segment run the observation and its closures met (`Observation.classes()`), the start state
  with the bytes that run read before writing (its feed, off the stack page) laid on, entered
  with that run's registers where it starts a call and the start state's otherwise; one per
  distinct entry, each run as a whole call.

## Candidates

In each situation, the needed bits come from two sources:

- `cloudchaymber.frontier.need`: the value and address roots of the branch's chain, and the
  cubes of the values that take the side. A `cell` or `operand` root is its address, a `load`
  root the address the call reads there, a `register` root the register at entry. A root the
  call stores before it reads is not changed at entry.
- The data and address taint of the branch's way at call entry (`native.Engine.bits`,
  with no control dependences, by bits), over the variable bytes and the registers. Where the side's
  roots are all cells that the call stores before it reads, each only by instructions storing a
  constant or a value made from the cell itself (a mask set, then shifted once per voice), the
  taint is empty and is not looked for (`synthconstant`). The code shows which stores those are: a
  stored register is followed back over the one instruction run before each to where constants
  set it, and a join, a varying or patched byte or any other input leaves the taint to the
  engine.

Candidates are tried in this order, fewest bits first, after the changes carried from a closed
side the side's chain is a copy of (*Copies*):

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
5. For a single value root, each tainted location set to each cube of its cover where its
   tainted bits hold the cube's mask: a value the call carries to the root unchanged, such as
   a table entry play stores to an operand before a join ends the chain (never a dispatch's
   handler table, which is fixed).
6. Selector bytes of a resolved dispatch (*Selector bytes*), only where the tiers above give
   no accepted run.
7. Arguments: a candidate of the tiers above refused for an indexed or indirect load outside
   the song set's, its call run again giving each access's base (an indexed mode's operand,
   `(zp),Y`'s pointer word), so its index is the address less the base. The index is moved
   to those the song set reads at that base (at most `INDEXES`): the byte the call last
   loaded holding the index set to it, or a byte the candidate changed shifted as far, its
   changed bits kept; where none of those reads there, each value of a byte the call loaded
   before the misread (at most `NEAR` of them), then of a byte the candidate changed, is
   searched, an index a command derives (shifted, masked) among them. A proposal is kept
   where its call takes the side and every load at the misread instructions reads where the
   song set does; at most `SEARCHES` calls per side. A handler's command is then set with the
   argument it indexes by. At most `ARGUMENTS` refused candidates per side are kept for
   it, none once those calls are run.

Of a source's situations holding the same values in the bits the branch's way depends on (the
taint above), a candidate of 3 to 5 is tried at the first only: elsewhere, by data and
address, it sends the call the same way at the branch, and what else differs there is taken not
to decide whether it is accepted. A side can only stay open for it, never close wrongly. `Side.tried["repeats"]` counts
the candidates left out.

Each set is bounded by the roots, the cubes and the song set's accesses. Nothing is
enumerated past these sets.

Candidates 1 to 5 are the native search's (`native.Search`, [native.md](native.md#search)):
each situation's first is tried before any's second, and a situation's candidates and taint are
made when its first is due, so a side that closes at an early situation costs nothing for the
later ones. It refuses a candidate whose call loads a volatile address no certified call loads or, once `ARGUMENTS` misreads
are kept for candidate 7, outside the song set's reads, and gives Python each other one whose
call takes the side and returns; the rest of *Accepting a run* is decided there. Candidates 6 and 7 are Python's (`synth.LATE`),
their calls' loads held to the same bounds natively (`Search.screened`).

### Selector bytes

A byte play alone stores (not song data) that the side's chain reads, as a value root or by an
instruction's immediate or direct operand, may be stored only by a command handler a song byte
selects through a dispatch table (`dispatch`, *Objects and dispatch tables*). For each table,
the handlers are the targets whose straight-line code (up to the first branch, transfer or
patched instruction) stores that byte by a direct operand; inverting the table's split bytes,
as the situation holds them, gives the entries that reach them. The selector is the latest load
before a table load of the call whose byte, unstored in the call, holds the index the table
load takes. Besides the situations of the side's chain, the tier takes the song calls that read
a selector byte before such a dispatch: the selector loads are those the first call dispatching
there in a start state shows, and each selector load and byte it reads gives one situation, the
first call reading it. A side whose chain only a handler's store reaches is then tried from the
songs' own commands, with the stock tables. A dispatch's own side (its `JMP` or `JSR` to a
target) is tried the same way, the handlers being the entries giving that target. Each candidate sets that byte to an entry, reruns
the call, and sets the next byte the same load reads (its data, not an indirect load's pointer)
to it too, up to `SELECTS` bytes in a row: commands chained in one call, each run's handler
storing the byte again. Each change is one the domain allows, except that a byte the selector
reads that only init varies (`init-only`, play never stores it) may take any command: a song's
command stream differs from song to song, so the states' values bound it no better than any
other value. Only this tier widens it; elsewhere it holds the states' values. The run is
accepted or refused as any other. `Side.tried["selectors"]` counts the candidates this tier
proposed.

### Not yet tried: control-dependent changes

A value root the call stores before reading it cannot be set at entry, and no tier changes
the branch that decides its store. emomyst `$14A8`/`$14B4` stay `open` for this reason: within
the call, `STY $1464` at `$1400` re-stores the `AND` mask operand, `$FF` only where `$1051,X`
is 0 or at least `$2F` (signed), else `$3F`. Closing them needs that branch's byte changed
together with the song byte's bit 6 or 7.

The same holds where a side needs a store repeated in one call. A byte only synthetic runs
store holds the states' value at entry. Where a command byte steps it, and a later `INC`
counts it back, only two commands in one call take the other way. Where a dispatch table
selects the command, the selector tier sets a song call's command bytes (*Selector bytes*,
`test_two_commands_a_dispatch_table_selects_in_one_call_reach_the_arm`). Where a branch
selects it, nothing roots or taints the second command byte, so the side stays `open`; it is
not `unreachable` (`test_an_arm_two_commands_in_one_call_reach_is_closed`).

## Accepting a run

The candidate's call is run once and checked in this order:

1. It takes the side.
2. It returns within `facts.MAX_CYCLES`.
3. It loads only volatile addresses the certified calls load, whose answers decide no address
   or transfer of it ([inputs](facts.md#inputs)).
4. It loads only where the song set does, a byte of an object play stores into, a byte it
   stored itself earlier in the call, or, by a load whose operand names it (`zp` or `abs`),
   a constant byte the candidate leaves alone: one play never stores, outside the stack
   page and the volatile ranges and the objects play stores into, that every state holds
   alike (`Domain.constant`; code and fixed init-only bytes among them). An indexed or
   indirect load computes its address, so a constant byte is not free to it: a pointer or
   index no song takes could otherwise read anywhere the image is unchanged. Any other load
   is checked against the song set's: an indexed or
   indirect load against the song set's loads that share its mode and base operand, a
   dispatch table's load against its entries too, and a table's load against the song data
   of its table's extent too; any other load at an instruction the songs execute against
   that instruction's song loads, and a load at new code against the song set's whole
   footprint. A load past those reads is accepted where every such load goes through a base
   (jennings' `bases`: an indexed load's operand, `(zp),Y`'s pointer word) the song set reads
   through at that load and reads a byte the domain leaves alone (`fixed`, no code, volatile,
   stack, dispatch table or object byte, none a song loads or play stores), which the
   candidate does not set and the state holds at its image value, no store of the call
   writing it first: a pattern read on past its end by an order the songs never give reads
   the gap bytes the original player reads. These are named (`Run.overreads` as `(pc, base,
   address)`, and the closing's `why`). A read through a base no song uses stays refused.
5. It stores only to bytes of an object play stores into, the stack page, the volatile
   ranges, or the byte a direct (`zp` or `abs`) store names by its operand, where play never
   patches that instruction's bytes: play's own store of a byte its code names. Or it
   stores at an instruction no certified call runs and play never patches, to a byte that is
   no code, song data, dispatch table, object or table byte, and no song loads: a handler only
   the run reaches, its address bounded by the run itself. Such stores are admitted and named
   (`Run.admitted`, and the closing's `why`); the certified call's facts carry them into the
   join. Bytes play
   stores are variable state; a store through an index or a pointer that no song makes
   stays refused.

Checks 1 and 2 are made first, from the way the call goes alone (`native.Engine.way`): no trace or access log is built for a call they refuse, and a call
whose registers and memory repeat, which can never return, is not run on to `MAX_CYCLES`. The
answers are those of the traced call: the repeat's remaining periods are counted, so the call
ends at the instruction the cycle budget ends it at. Only a call that takes the side and
returns is traced for checks 3 to 5.

Only then is the call certified (`synth.certify_call`): run again from the stored state and
seen alike, event for event. A refused candidate is never certified.

## Copies

Copies of one routine (per-voice code, unrolled loops) repeat a chain of instructions at
other addresses. Where a run closes a side, the closure is carried to the sides whose branch
ends a copy of its chain (`synthcopies.copy_of`): the longest run of the chain's last
instructions, the branch among them, whose opcodes and branch offsets the instructions the
same distance on repeat, the two sides' targets the same distance from their branches.
Operands may differ: each operand address of the chain maps to the copy's.

Before its own candidates, a side tries the changes of each closed side it is a copy of
(each once), mapped to the copy (`synthcopies.mapped`): a byte an operand of the chain names
to the copy's operand's (through an index, at the same index; through a pointer, the
pointer's bytes), a byte of the chain's own instructions (a patched operand) to the copy's,
a register or any other byte unchanged. Each change sets the same bits to the same values
in each of the side's situations, distinct on its needed bits and the mapped locations, and
only where its location may take that value (`Domain.holds`, or the values calls are entered
with). The run is accepted and certified as any other: a carried closure is a certified run
of the copy taking the side, never an asserted one.

## Objects and dispatch tables

Copies of a routine the songs run only in part (voices, channels) leave the same code unrun in
some copies and run in others. Two inputs from the memory model of the song facts let synth
reach those copies, never other memory:

- `objects`: the memory objects (collections of addresses), each table's extent and each
  family of copies' bytes. Where play stores a byte of one, a run may store any byte of it,
  load it, and vary it: its bytes play never stores are `stored` bytes over the union of the
  values its stored bytes hold, and the proof treats them as variable. A byte of one that an
  accepted run stores and no certified call does is play state (*Fixpoint*, `played`): it
  holds the states' value, never varied.
- `tables`: each indexed load's table bytes, `[(pc, addresses)]` (darc-cyty's `cells.tables`,
  its extent at its stride and phase). A run's load there may read any of them that is song
  data, an entry the songs never read included: play never stores it, runs it, nor does init
  or the song set vary it.
- `dispatch`: each patched `JMP`, `JSR` or branch whose operand bytes stores take from indexed
  loads of tables of one index, `{pc, operands, loads, entries, targets}` (darc-cyty's
  `Layout.dispatch`). Its `targets` the runs never took are frontier sides
  (`cloudchaymber.frontier.frontier`'s `targets`), and a run may read every entry of the
  tables' extents. The search sets the index the tables share (`need`'s related value roots of
  the operand bytes) to the entry giving the target. The tables' bytes (each load's entries
  and extent, and the `tables` bytes of a dispatch's load) are code pointers: never song data,
  init-only or an object's varied bytes, so no run rewrites a handler table. The proof holds
  them fixed: where the operand byte's stored bits by the code alone (`stored_bits` with no
  observed reads) never hold a target's byte, that target's side is `unreachable`, as when a
  guard bounds the index short of its entries.

Results still shape code only: objects, dispatch tables and tables come from the song facts,
and no synthetic fact changes them, the extents, song data or header sizes.

## Outcomes

| Outcome | Meaning | `why` |
|---|---|---|
| `closed` | a run took it, or an accepted call took it on the way | the source state, its call class and the changed `(loc, mask, value)`; a carried closure (*Copies*) names the side it was carried from |
| `unreachable` | the code alone makes it so, whatever any variable byte holds: `cloudchaymber.frontier.unreachable` proves it with the fixed bytes fixed and the stored bytes held to their stored bits | the flag and its value |
| `unread` | every candidate that took the side read a byte the song set does not read there and that is not constant across it | those addresses |
| `open` | otherwise | situations, distinct keys, candidates, and refusals by reason; or that no certified call executes the branch |

A candidate refused for storing outside play's stores and objects names, in its
explanation's group, each such store's instruction, its address and that address's kind.

A played byte (*Fixpoint*) no certified call stores is stored for the proof: its bound is
the states' value and what play's own stores, run or not, may leave in it, so a flag only
another entry (a sound-effect call) sets stays at its value. A side is `unreachable` only
where code makes it so: a flag a constant sets, a repeated test
of a byte nothing changes in between, a guard on every path, or a bit every store clears. A
side that depends on any data value (song data, an init-only byte the states disagree on, a
stored byte some store may set) is never unreachable: synth closes it, or it stays `unread`
or `open`. A dispatch's target its operand never holds is the one exception (*Objects and
dispatch tables*): its handler tables are code pointers, never varied.

## Explaining a side

`synth.explain(got, branch, target)` gives one `Explanation` per frontier side of a
`Synthesized`, from what synth keeps in `Synthesized.evidence` (the image, entry, stored bits,
init-only values, song data mask and the search's record of each side not closed); its `str`
is readable and `record[name]` reads a field. A side that is no frontier side raises
`KeyError`. Every side records:

- `conditions`: the flag conditions on its chain, the side's own last;
- `operands`: per load the condition reads (`pc`, `addr`), through its roots and the stores
  supplying them, its `domain` as synth sees it (`bounded`, `unbounded` or `unknown`), its
  `kind` (`input` for a device byte, `stored`, `init`, `song data`, `memory` or `fixed`),
  `values`, and its `stores`, each with its `pc`, `origin` (song, synthetic or unproven), the
  song `states` it runs in and the `loads` feeding it. Store links are possible sources across
  calls;
- `scope`: each certificate's call scope (`calls`, `scope`, `closed`): a finite scope bounds
  the situations examined, even where a synthetic change could close a side beyond it;
- `tried`: the search's counts; a closed side's `admitted` stores and `overreads` from its run.

The branch proof of an unreachable side is the guard in `why`. A side not closed also records:

- `kind`: `unreachable` (with `why` the proof), `unread` (with `needs` the bytes its takers
  read that no state reads there), `no situation` (no certified call executes the branch),
  `no candidate` (with `why` the tier it lacks: every deciding byte excluded, a cell written
  before it is read, no selector for a dispatch, or a control-dependent change), or `refused`;
- `decides`: the branch and the flag it needs, or the dispatch operand and the target's bytes,
  with `need`'s conditions on the chain; `path` and `roots` the chain back to its roots;
- `varies` and `excluded`: the chain's bytes (its cell and operand roots and the bytes its
  instructions read by name), each with its domain kind or the reason it is not varied (code,
  fixed, dispatch table, played, or written before it is read);
- `situations`, `tiers` (the candidates each tier proposed) and `candidates`: the refused
  candidates grouped by changed locations and refusal, each group's count and one example, at
  most `GROUPS` groups.

For a model with external inputs, certification of a fixed input image and synthesis with
volatile addresses are separate assumptions; certification itself refuses a volatile read
whose answer decides an address or a transfer ([inputs](facts.md#inputs)).

`tools/synth_side.py` prints each side's explanation.

## Fixpoint

After each round, the frontier, `stored_bits` and the unreachability proof are computed over
the song facts with every synthetic one so far, to which a round adds the runs the one before
accepted (`synthjoin.Joined`); `stored_bits` only when a round accepted a run, starting from its
last result (`start`), since added code only adds stores; the proof only of the sides still
tried (`only`), and the bound of a dispatch's operand bytes only where a side needs a value there
that the image does not hold. A side's need is worked out from what `need` reads of the joined
code alone (`Joined.needing`): the edges into its chain, the instructions holding a byte the
chain names or setting the decimal flag, and the values fetched there.
The domain's bounds are that first result. Accepted states
become situations. Sides still `unread` or `open` are tried again from the new situations
only. The rounds end when one accepts nothing.

### Reuse across passes

A pass differs from the one before only in the domain's played-dependent answers (`stored`,
`held`, `song`, `init`, `fixed`, `kept`). `synthmemo.Memo` keeps each side's steps (one carry
and search per round), its needs (per side and what of the code it reads; the covers of
a relation shared by a side's needs of the same chain, roots and bytes). A later pass reuses
a side's step where every earlier step of the side was
reused and the step's inputs are unchanged: its need, the closings it carries from (those
whose copy it is), the entry registers, and the sources it searched (all of them where it
carried a closing). What the step asked is noted: the native search's questions of the values
a byte may hold, the bytes left alone and the taints it took (`native.Noted`), Python's domain reads by
`synthmemo.Watched`. Each answer is asked again, and each taint whose call reads or fetches a
byte whose variability changed is found again. Situations a step never came to are no part
of it. A step that found nothing over fewer sources is searched on over the new ones from its
kept state. Any other domain field differing drops every step.
`Synthesized` is the same with or without reuse.

Runs are kept too (`synthmemo.Runs`): a search's run of changes on a situation by the
situation (its source's signature and class) and the changes, the least recently used dropped
past `RUN_BYTES` of results.
The stores of each handler the selector tier looks into (`_handler_stores`) are kept per
handler, dropped with the image or `written`.
Stored bits (`stored_bits` of the domain and of each round, and the bound of the dispatch
proof) and the unreachability proof are solved once per their inputs: the executed code, edges
and fetches, the stored and fixed bytes, the reads, writes, start, stored bits and sides asked
where given (`Memo.solve`, `domain(solved=)`). Those of one synth share one
`cloudchaymber.kept.Kept` (`Memo.proofs`, `domain(proofs=)`): a proof whose inputs differ goes
on with the graphs, range solutions and verdicts of the others it has in common.

## The facts

`synth.certify_call(state, pc, volatile, regs)` gives one call's `facts.Facts`: its accesses,
edges, slots and bases, the values its patched code held when fetched, the values the data
bytes it stores hold, the bytes it stores before loading, and one record (`how` `call`, the
state's digest, the registers). `Synthesized.facts` is their union:

- `proven` is `{pc: "synthetic"}`.
- `certificates` holds one record per run: `how`, `side`, `from`, `changed`, `ok` and
  `calls`.
- `states`, `state_slots` and `state_bases` are empty, so synthetic facts never reach a
  song's own facts.
- `cells` and `fetches` are the union of the calls' values; `scratch` the bytes some call
  holds scratch that every other call holds scratch too or never loads.

An element is synthetic where these facts hold it and the song facts do not
(`Synthesized.provenance`).

## The join

`synth.join(song, synthesized)` (a `Synthesized`) gives the facts a lifter takes its paths
and copies from. Synthesis shapes code only: every store-derived fact (which bytes are
variable, their values, mirrors, code-as-data) is the certified song facts' alone.

- `executed`, `edges` and loads in `accesses`, `slots` and `bases` are joined.
- A synthetic store is joined only at addresses a certified store takes or that are volatile.
  The rest, stores the certified runs never make, are left out and named by
  `synth.unproven(song, synthesized)` (`{pc: addresses}`): a byte the song facts hold
  constant stays constant.
- `proven`, `certificates`, `states`, `state_slots`, `state_bases`, `assumed`, `entry` and
  `driver` are the song facts'. Play stays proven by the song set's proof, never relabelled
  `synthetic`.
- `cells` are the song facts'. A synthetic value is added only for a byte the song facts
  neither bound nor read and that no unproven store takes.
- `fetches` are as `cells`, except that a byte the song facts bind also holds the synthetic
  fetches' values there that a certified call stores (its `cells`).
- `scratch`: each side's bytes that stay scratch beside the other (`facts.kept_scratch`).
- A song field that is None stays None.

Synth's own frontier and proofs take every synthetic fact, unproven stores among them.

`facts.union` is not the join: its `proven` would relabel play, and it drops a song bound
wherever a synthetic call reads the byte unbounded.

## Time

`Synthesized.time` and each `Side.time` hold the seconds spent per phase: `need`,
`situations`, `candidates` (the native search), `runs` (the calls of what it gives), `certification` and
`frontier` (the domain, frontier, `stored_bits` and unreachability recomputed per round).
`tools/synth_report.py` runs `synth` on saved song sets and prints each tune's frontier before
and after, its outcome counts, its phases, and each side's reason and time.
`tools/synth_side.py` runs it on one saved song set and prints, for the sides named, each
round's need, every candidate whose call takes the side and returns with its refusal, and
the outcome as `synth.explain` gives it; `--out` pickles the result for `tools/facts_where.py`.
`tools/synth_profile.py` runs it once on a saved song set with the domain, frontier, proof,
`stored_bits`, need, native search, later tiers, runs and certification timed and counted
per fixpoint pass and round, the sides each pass searches that the one before had decided,
what the runs kept answered, and cProfile's top functions (`--dump` saves the stats).
`tools/synth_cost.py` runs it on saved song sets and prints the calls it ran (traced plays,
ways, based plays, taints and certifications) and each side's outcome, tries and seconds per
phase, costliest first; `--out DIR` pickles each result and `--against DIR` compares it with
one pickled before, timings apart (sides, runs, facts, their join, rounds and evidence), naming
what differs with exit code 1.
`tools/synth_sets.py` saves synth's arguments where a caller such as a lift runs it
(`capture`), in the form `synth_report.load` reads, and prints every side's explain record of
saved sets.

## Known open questions

These answers of gravity-inversion's synth check (every song of each tune) stay after the
copy-asymmetry and varied-unproven causes in synth were fixed; neither is a synth defect:

- incoherent, copy-asymmetry: the `$0A65->$084B` side is `unread`. The handler indexes a
  table by `A`, which `$0A65`'s caller loads from per-voice state where `$0C49`'s loads a
  zero-page byte; the two share only the `JSR`, which the question takes as a copy. The
  selector tier sets the command but not that per-voice byte, so every taker indexes past the
  entries any song reads.
- emomyst, copy-asymmetry: `$1A13->$1A15` is `unreachable`. `CLC` makes the branch always
  taken, and its patched offset comes from a dispatch table with no zero entry, so its
  targets never include `$1A15`; `$1951`'s table holds a zero entry and its side closes.

## Port-selected memory

Pass the same `banked.Map`, entry images, entry PC and independent volatile
spans to certification and synthesis. Declare mapped I/O on the map so that
RAM behind a disabled device stays readable.

```python
song = runfacts.certify(images, play, (), machine=mapping)
result = synth.synth(states, play, (), song, machine=mapping, verify=check_call)
joined = synth.join(song, result)
```

Each state supplies its certified image and optionally the bytes written by
init. Each certificate identifies the starting registers, RAM and map.
The mapped search starts from the initialized entry of each song and from
accepted synthetic entries. It uses the branch condition's satisfying bit
masks for direct and indexed RAM reads. A proposal can change multiple RAM inputs.
For a condition with several value roots, `frontier.need(..., rows=True)`
evaluates the first root with the remaining cell inputs fixed to the
entry image. This avoids allocating the product of the roots' domains.
For joint proposals the solver propagates supported values in both
directions over each opcode output table, intersecting the domains of
shared inputs. It binds one input at a time with preference for the
original value and propagates again after binding. The cost of a table
depends on one instruction's inputs. Unresolved roots, unsupported
tables and conflicting bindings leave a reason on the open side.
The search is incomplete. Only mapped execution can close a side.

The search keeps the port, stack, ROM,
executed bytes, init and play stores, and bytes differing between songs fixed.
A mapped call must return, take the requested edge and avoid reads of output
devices. The optional `verify(run)` callback receives the witness before
acceptance. Raise an exception to reject an analysis if independent execution
disagrees. Each accepted call supplies the next frontier. A side that the
search cannot witness stays open. There is no claim that a synthetic entry
occurs naturally in the song.

`factsources.Sources` identifies the song state or synthetic run behind each
`bank_pc` (PC, mapping), `bank_fetch` (address, mapping, value) and
`bank_access` (PC, store, mapping, address). The join retains mapped device
writes. A synthetic RAM store requires a certified store in the same mapping
at that address. This check precedes projecting away the mapping.

### Shared inputs and predecessor conditions

The mapped solver binds direct and uniquely located indexed reads of one
RAM byte to a shared axis. It unions the demanded bits before restricting
any axis and emits one edit per address. Earlier branch conditions on
the incoming chain join the constraint set when they share a value input
with the side or another connected condition. A one-input condition
restricts its axis with a cube cover. Multi-input conditions contribute
opcode tables and output restrictions. Traversal stops at calls and joins.

Only a separate flag-range analysis of a closed, immutable entry graph
can mark a mapped side unreachable. It treats data as unknown, excludes
indirect control, stores of unknown address, stack edits, writable code
and bank windows, and records
the forced flag at the branch. Unresolved addresses, domain conflicts
and proposals refused by mapped execution remain open.
