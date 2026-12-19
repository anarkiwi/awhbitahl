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
| `crates/awhbitahl-core/src/memo.rs` | `memo_orbit`: `orbit` by units memoised on what they read, a repeated state confirmed by comparison ([memo.md](memo.md)). |
| `crates/awhbitahl-core/src/memo/fibre.rs` | `memo_orbit_fibre`: calls run by a tape of one period of the memory outside the cells set apart ([memo.md](memo.md#fibre-and-tape)). |
| `crates/awhbitahl-core/src/taint.rs` | `Learn`: each call's locations tainted with the entry locations they came from, by data and control, every call or each census class's first; `trajectory`: locations per call. |
| `crates/awhbitahl-core/src/census.rs` | `Census`: calls sorted into classes by what `Learn` sees of each, with entry snapshots, first-seen edges, exits and written memory, and cell columns. |
| `crates/awhbitahl-core/src/period.rs` | `periods`: first repeats of column sets of a trajectory and where each breaks its period. |
| `crates/awhbitahl-core/src/graph.rs` | `Graph`: a dependence graph's strongly connected components, their condensation, ancestors and the longest path. |
| `crates/awhbitahl-core/src/segments.rs`, `inputs.rs`, `facts.rs`, `kept.rs` | calls cut at chosen PCs, input loads made again with every other byte, the facts of cells and slots, kept units followed. |
| `crates/awhbitahl-core/src/flow.rs` | Per-opcode data flow for the drivers: cloudchaymber's `cloudchaymber-sem` table. |
| `crates/awhbitahl-core/examples/memo.rs`, `calls.rs` | `memo_orbit` timed at each grain; calls per second plain, by census and by a census-driven `Learn`. |
| `crates/awhbitahl-py` | PyO3 extension `awhbitahl._native`: `Core` and the classes below. |

## Drivers

`orbit(pc, acc, max_cycles, limit, keep=None, volatile=None, remap=None)` runs that loop
natively: calls of `pc` (each as `run_to_rts_accesses`, `remap` applied) until the digest of
RAM at `keep` before a call was seen before (`"closed"`), `limit` calls ran (`"open"`), or a
call loads an address of `volatile` (`"volatile"`), jams (`"jam"`), does not return within
`max_cycles` (`"cycles"`) or leaves its frame other than by its own RTS (`"left"`,
[memo.md](memo.md#closure)), that call included. It
returns `(end, states, accesses, edges)`: the distinct states, the distinct access keys and
the distinct `pc << 16 | next` of consecutive instructions within a call, both ascending
uint64 memoryviews. Each set is a 64 Ki-bit page per instruction (and direction), so a call
costs its instructions and accesses whatever the orbit's length; a call whose sequence of
instructions and named accesses repeats an earlier call's (interned exactly) adds nothing to
them and is not added. `cells`, locations
(addresses, `REG` + a register index), are hashed in place of the RAM at `keep`.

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
definitions in [coverage.md](coverage.md#components-and-cover-calls) whatever algorithm finds
them, and the closures are ordered by `closure_order` alone, so the numbering never reaches a
result. The feed set is the tainted cells' components and their ancestors, found by one
traversal from all of them rather than one search per cell.
`python tools/graph_bench.py STATES.pkl` learns a state's components as `facts.flowed` does and
finds the closures and the feed set both natively and by networkx's condensation with one
search per tainted cell (as before the native graph), checking that they are equal;
`--exclude LO:HI` (hex, repeatable) names the ranges, such as I/O, left out of the state.

`stored_calls(stored, pc, acc, max_cycles, calls, census=None)` runs calls (each as
`run_to_rts`) adding every value a write stores to a byte of a `Stored(mask, start)` (64 KiB
of 0/1 and the 64 KiB the calls start from) to its 256-bit set, each byte's start value in it
from the first; `stored.values()` gives the bytes ascending as little-endian uint16 and their
32-byte little-endian sets. A `census` that has run as many calls has each call added as it
runs, and a call that does not return then ends the run ([facts.md](facts.md#stored-values)).

The core's `cut_calls(pc, acc, max_cycles, calls, cuts, remap=None, lead=0, free=None,
values=None)` runs
`lead` calls and then `calls` calls each cut into segments where it arrives at a PC of `cuts`,
and returns what each segment reads before writing, stores and leaves, runs reading a `free`
location made again with its other `values`; `awhbitahl.segments.cut` unpacks it
([coverage.md](coverage.md#certificates-by-segments)).

A driver claims its core and memory for the running thread; independent MPUs run in parallel
threads. The drivers run on a memory with nothing mapped or watched (`FlatMemory::plain`)
through `RamBus`, its RAM without page checks, and on any other through its hooks; the
memoised orbit needs a plain one. See
[coverage.md](coverage.md#components-and-cover-calls).
