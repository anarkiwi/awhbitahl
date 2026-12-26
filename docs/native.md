# Native drivers

`awhbitahl._native` holds the orbit and certification drivers over jennings' 6510 core.
`awhbitahl.native.MPU` wraps a jennings `MPU`: each driver takes the MPU's registers and
memory layout (`MPU.save_state(ram=False)`, jennings' docs/native.md#state), runs its own
`Cpu` with the GIL released over a `FlatMemory` on the memory's own RAM (its buffer,
`FlatMemory::with_shared_ram`), and loads the registers and layout it leaves back into the MPU;
the RAM is as the run left it. A memory with watched or observed addresses gives the drive its
hooks (`NativeMemory.hooks`), run by jennings' own `jennings_machine::hooks::PyHooks`: its
callbacks fire at the same accesses in the same order as on the jennings core, and the first
exception stops the drive and is raised once the MPU has its state back. They see the MPU's
registers as they were when the drive began and its RAM as the run leaves it. A `Core` runs one
drive at a time; another, from a thread or a callback, raises `RuntimeError`. Every other attribute is the jennings MPU's. `mpu_of` makes one from a jennings MPU, a
`NativeMemory` or bytes; `machine_of` gives the `awhbitahl._native.Machine` of a
`jennings.machine.Machine`; `Cancel` cancels the drivers of both extensions run in its scope.

## Layout

| Path | Role |
|---|---|
| `crates/awhbitahl-core/src/orbit.rs` | `orbit`: an entry's calls repeated until its state repeats, with their distinct accesses and edges. |
| `crates/awhbitahl-core/src/taint.rs` | `Learn`: each call's locations tainted with the entry locations they came from, by data and control, every call or each census class's first; `trajectory`: locations per call. |
| `crates/awhbitahl-core/src/census.rs` | `Census`: calls sorted into classes by what `Learn` sees of each, with entry snapshots, first-seen edges, exits and written memory, and cell columns. |
| `crates/awhbitahl-core/src/period.rs` | `periods`: first repeats of column sets of a trajectory and where each breaks its period. |
| `crates/awhbitahl-core/src/graph.rs` | `Graph`: a dependence graph's strongly connected components, their condensation, ancestors and the longest path. |
| `crates/awhbitahl-core/src/facts.rs` | the facts of cells and slots: fetches, slots, pairs and stored values observed over calls. |
| `crates/awhbitahl-core/src/planned.rs` | `Observation`: one run of the calls cut into segments, its columns and classes, and units closed over it ([planned.md](planned.md)). |
| `crates/awhbitahl-core/src/compose.rs` | the segment runner `planned.rs` runs a unit's segments by, and what the runs note. |
| `crates/awhbitahl-core/src/ways.rs` | `call_edges`: one call's control edges, a call whose state repeats ended without running its budget out. |
| `crates/awhbitahl-core/src/watch.rs` | `Watch`: the fold of a free run's instruction and access rings; `Groups`: distinct members by group, in order of first sight. |
| `crates/awhbitahl-core/src/flow.rs` | Per-opcode data flow for the drivers: cloudchaymber's `cloudchaymber-sem` table. |
| `crates/awhbitahl-core/examples/calls.rs` | calls per second plain, by census and by a census-driven `Learn`. |
| `crates/awhbitahl-py` | PyO3 extension `awhbitahl._native`: `Core` and the classes below. |

## Drivers

`orbit(pc, acc, max_cycles, limit, keep=None, volatile=None, remap=None)` runs that loop
natively: calls of `pc` (each as `run_to_rts_accesses`, `remap` applied) until the digest of
RAM at `keep` before a call was seen before (`"closed"`), `limit` calls ran (`"open"`), or a
call loads an address of `volatile` (`"volatile"`), jams (`"jam"`), does not return within
`max_cycles` (`"cycles"`) or leaves its frame other than by its own RTS (`"left"`), that
call included. It
returns `(end, states, accesses, edges)`: the distinct states, the distinct access keys and
the distinct `pc << 16 | next` of consecutive instructions within a call, both ascending
uint64 memoryviews. The driver inserts edges and accesses directly into sets
with inline storage for sparse successors and bitmaps for dense ones. On plain RAM with
the whole address space selected, it combines address-dependent page digests by XOR,
refreshing only pages whose bytes changed. This includes stack and remapped writes
that reach RAM. Partial spans, hooks and devices use the original span digest.
`cells`, locations
(addresses, `REG` + a register index), are hashed in place of the RAM at `keep`.

`call_edges(pc, acc, max_cycles)` runs one call (as `run_to_rts`) on a memory with nothing
mapped, watched or observed and returns `(stop, edges)`: `"sp"` unless it ended otherwise, and
the distinct `pc << 16 | next` of its consecutive instructions, ascending little-endian
uint64 bytes. After each
instruction the registers and the bytes written are compared with a checkpoint taken at
doubling instruction counts; where both are as at the checkpoint the call repeats for ever, and
the whole periods left within `max_cycles` are added to the cycle, instruction and jam counts
rather than run. The call then runs on to the budget's end, so the MPU and its RAM are left
exactly as the whole call leaves them, with the same edges. An MPU with an interrupt line live
is run without the comparison.

`trajectory(pc, acc, max_cycles, calls, cells, remap=None)` returns `(stop, rows)`: uint8
`[calls, len(cells)]`, the locations at each call's entry. `learn(learner, pc, acc,
max_cycles, calls, remap=None, census=None)` adds calls to a `Learner(control, written,
explicit=False)`
(`control` `{pc: branches}` it is directly control dependent on, `written` the memory a call
may write, `explicit` tainting by data alone, a load's value apart from its address and a
data load of a constant at `pc` as `CONST + pc`, `CONST = 0x20000`, control only into
`gated`). `learner.learned()` returns a dict of little-endian arrays:

| key | dtype | entry |
|---|---|---|
| `persistent` | uint32 | a location some call reads before writing and some call writes |
| `deps` | uint64 | `loc << 32 \| src`: end-of-call `loc` depends on entry `src` (`loc` itself included) |
| `edges` | uint64 | `pc << 16 \| next`, consecutive instructions within a call |
| `sites` | uint64 | `(pc << 2 \| kind) << 18 \| loc`: `loc` taints a data load's (kind 0) or store's (1) address, where control goes (2), or a data store's byte (3) at `pc` |
| `stored` | uint64 | explicit only (else empty), `loc << 32 \| src` over every data store to memory `loc`: `src` taints the byte stored |
| `addressed` | uint64 | as `stored`: `src` taints the store's address |
| `gated` | uint64 | as `stored`: `src` taints the conditions of the branches the store is (transitively) under, and at each call's end those of the branches `loc`'s store sites are control dependent on that ran |
| `exits` | uint16 | a PC that ended a call |
| `written` | uint16 | an address some call wrote |

`decided(ram, regs, pc, max_cycles, calls, inputs)` runs the calls once with the loads of the
half-open spans `inputs` as inputs, any byte at each: `(decided, carried)`, the `(pc, kind,
address, bits)` of each address or transfer (kinds as `sites`) those bits of an answer reach
and the memory a value depending on one is stored to ([inputs](facts.md#inputs)). Labels are
kept from one call into the next, but for `A` and the return address the caller sets.

Locations are addresses, `REG + index` for registers and `CONST + pc` for constants. Both
stop early at a call that does not return (`stop` other than `"sp"`).

`census(census, pc, acc, max_cycles, calls, remap=None)` adds calls to a `Census(cells)`:
`census.calls` and `census.classes` count them and their classes, `census.columns()` holds
each cell's value at each call's entry (one byte per call, cell after cell) and
`census.firsts()` gives `{"edges", "accesses", "exits", "written"}` as `(items, calls)`,
little-endian uint64 / uint64 / uint16 / uint16 items in order of first sight with the uint32
call each was first seen in, so any prefix of the calls has its own sets. An access is
`pc << 19 | kind << 16 | address`, its kind's number in `components.ACCESSES` and its address
the one the instruction named, before any remap. `census.prefix(calls)` is the census of the
first `calls` calls where they end it or precede a class's first call (`census.first(class)`,
`census.class_of(call)`), and `Core.restore(census, class)` sets the state that class's first
call started from: run on from there, under another remap that agrees on every access before
it, the prefix is that remap's census. Given to `learn` as `census`, the
census must cover the learner's calls from the state this core held at its first: each class's
first call is restored from its snapshot and tainted, the rest only add the implicit flows
learned since their class last ran ([coverage.md](coverage.md#learning-once-per-class)).

`periods_of(rows, subsets)` takes a C- or Fortran-contiguous uint8 `[calls, cells]` array and
returns per column list `((preperiod, period), t)`: the first row equal on those columns to an
earlier one, and the first `t` from the preperiod whose rows `t` and `t + period` agree there
while rows `t + 1` and `t + 1 + period` do not (None for either where there is none).

`Digraph(n, src, dst)` condenses the graph of edges `src[i] -> dst[i]` over nodes `0..n` (self
loops and repeated edges ignored) to its strongly connected components, numbered sinks first so
that every edge between two components runs from the higher number to the lower:
`components()` per node, `members()` per component, `predecessors(c)`, `sinks()`,
`closed(seeds)` (per list of components, the nodes of those and of all their ancestors, by one
traversal) and `longest()` (the edges on the longest path between components).
`components.Graph` holds the cells' graph on it; the sets it gives are those of the
definitions in [coverage.md](coverage.md#the-learners-taint) whatever algorithm finds
them, and the closures are ordered by `closure_order` alone, so the numbering never reaches a
result. The feed set is the tainted cells' components and their ancestors, found by one
traversal from all of them rather than one search per cell.
`tests/test_components_parts.py` checks the closures and the feed set against networkx's
condensation with one search per tainted cell.

`stored_calls(stored, pc, acc, max_cycles, calls, census=None)` runs calls (each as
`run_to_rts`) adding every value a write stores to a byte of a `Stored(mask, start)` (64 KiB
of 0/1 and the 64 KiB the calls start from) to its 256-bit set, each byte's start value in it
from the first; `stored.values()` gives the bytes ascending as little-endian uint16 and their
32-byte little-endian sets. A `census` that has run as many calls has each call added as it
runs, and a call that does not return then ends the run ([facts.md](facts.md#stored-values)).

A driver claims its core and memory for the running thread; independent MPUs run in parallel
threads. The drivers run on a memory with nothing mapped or watched (`FlatMemory::plain`)
through `RamBus`, its RAM without page checks, and on any other through its hooks. See
[coverage.md](coverage.md#the-learners-taint).


### Search

The search of [synth.md](synth.md#candidates) runs over these:

- `Situations`: entry states of one routine's calls, each as the bytes in which it differs from
  one base image and its registers, with the accesses and distinct instructions of its call.
  `of_census(image, census, pc, max_cycles)` takes the first call of each class of a census,
  `of_entries(entries, pc, max_cycles)` memories and registers given.
- `Engine(pc, max_cycles)`: runs calls from situations with some bytes changed. One memory
  serves every call: the bytes a call writes are put back after it, and going from one
  situation to the next writes only the bytes they differ in. `way` tells whether a call goes
  from one instruction to another and returns; a call whose registers and memory repeat ends
  there. `bits` gives the entry bits a branch's way depends
  on: what a `Learner` with bits and no control dependences has for that branch's control site
  in that call, found for it alone. The bit rules compose, so the call is run once noting which
  bits of each location depend on any entry bit (which settles the gates) and read backwards
  from the branch (`awhbitahl_core::slice`). `lands` tells whether a call takes a side,
  returns and reads within `Bounds` at given loads, the call ended at the first that does not.
  `after` gives the address a load reads next after another, the call ended there or where its
  registers and memory repeat.
- `Values`: per byte, the values an entry may hold there.
- `Bounds`: where a call may load, per address and instruction: a candidate whose call takes
  the side and returns but certainly loads outside is refused natively, as is one that reads
  past the song set's reads through a base (`bases`) its instruction reads through in none.
- `Need`: a side's roots, cubes, relation and bases as the search reads them.
- `Search(side)`: `begin` a step, `start` a source, then `next` until None: the next
  candidate whose call takes the side and returns. `noted()` is what the step rests on, and
  `Noted.stale` whether that has changed.

### Parallel projections

`periods_of(rows, subsets, workers=1)` accepts a positive keyword-only worker count.
Independent batches share read-only columns and return results in input order. Use
multiple workers for large batches. Each worker needs its own repeat lookup table.

## Watching a free run

`Watch(table, devices, cart, sid, sentinel, frame)` folds the records of vagrant-moses'
instruction and access rings ([trace.md](trace.md#free-running)) for `awhbitahl._run_watch`.
`take(rows, bus, marks, origin, last)` reads each record of a batch once. An instruction is
observed where the last of `marks`, `(cycle, open)`, at or before its start is open and it is
not at `sentinel`; an access belongs to the instruction it started in, and those of the batch's
last instruction wait for the next take unless it is the `last`. `rows()` gives the distinct
`edges`, `fetches`, `accesses`, `cart_reads` and `io` rows, each packed in a uint64, ascending,
`entered()` the first instruction after each interrupt vector read and `sid()` the last value
written to each SID register.

`Copies(fields, memory, cart, loaders, kernal)` folds the copy log for `awhbitahl.copies`:
`read(log)` gives the cycles of the copies from memory to RAM, `keep(mappings)` keeps those
whose mapping is not -1, and `pairs()` gives the distinct pairs per store and per cartridge
load. Both classes raise `ValueError` for records whose fields are not where they read them.
