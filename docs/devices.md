# Proofs with devices

A machine's devices (jennings' docs/devices.md: the parts, the C ABI, the call schedule and the
bus cycles) answer the reads of the orbits and proofs here when given as `machine=`:
`memo.orbit`, `memo.flow`, `MPU.orbit`, `facts.certify` and `certificate.certify`. With no
machine every one of them behaves exactly as it does without devices.

## What changes with a machine

- **State.** A call's entry state is the tracked memory and registers as before, plus, for
  each *relevant* part, `canon(part, T_k)`, plus `k % len(period)` when a tuple `period`
  schedules calls.
  The canonical state is taken before `enter`. A part is relevant once a call has read one of
  its addresses (dummy reads included), and so is every part in its `deps`. A stealing part
  is relevant from the start, because its stalls change every call's cycles, and so is a
  part marked `schedules`, because it sets when every call enters.
- **Relevance only grows.** When a call makes a new part relevant, the states seen so far
  were taken without it. The set of seen states is emptied, and repeats are looked for only
  among the calls entered after that call. `states` counts calls, as before.
- **Writes.** A write to an answered address goes to the device only. The RAM under answered
  addresses is never read or written by the calls.

## Inputs

The addresses a part lists as `inputs` stay volatile in the banks the part answers in. A call
that loads one there ends the orbit as `"volatile"`, as today; the bus tells, since only it
knows the port at the load. Outside the part's banks the address is tracked memory like any
other. Each proof run on the machine takes as volatile, by address, the caller's `volatile`
less the addresses the machine answers (`Machine.volatile(spans)`), and its state cells
include RAM under the answered addresses. The certificate and the taint routes, which run on
flat RAM, take every answered address as volatile or an input whatever the port holds
(`Machine.volatile(spans, inputs=True)` with the answered ranges). Without a machine the
caller's `volatile` is taken by address, as before.

## The proofs with a machine

### Plain execution

`NativeMPU.run_to_rts_accesses(..., machine=)` and `NativeMPU.orbit(..., machine=)` run the
calls on the devices with nothing memoised. `orbit` is the oracle the memo is tested against.
Its digest is the RAM (or cells) digest together with the relevant parts' canonical bytes.
`jennings.machine.reference_orbit` does the same in Python over `NativeMPU.step`, with its
own cycle table. The tests hold all three to each other. A call that does not return within
`max_cycles`, the cycles stolen counted, ends the orbit as `"cycles"` in all three, and one
that leaves its frame other than by its own RTS as `"left"`, as without
a machine ([memo.md](memo.md#closure)), so no proof with a machine takes it.

### `memo.orbit`

Units are memoised on the memory and registers they read, as before. Devices add three rules:

- A unit during which a device was accessed, or cycles were stolen, is not stored. The
  instruction that accessed a device, and the instruction after it, become cuts. From then on
  such an instruction is a unit of its own, run every time, and the code around it is still
  memoised.
- A stored unit is replayed only where `busy(t) >= t + cycles`, where `t` is the machine cycle
  now and `cycles` are the unit's. No cycle can then be stolen while it runs. Elsewhere it is
  run instead, and not stored again.
- The tape (`fibre`) is refused with a machine (`ValueError`).

`stats["devices"]` gives the device accesses, the units left unstored for a device, and the
relevant parts, as `(device, part)`.

### The cycle cap

The routes that run without devices take `max_cycles` lowered to the cap: the largest `m`
with `m + Σ steal_bound(m) <= max_cycles`, each bound asked of a fresh clone of the device
in its starting state (`Machine.cap`). The bound holds only for runs that write no control
address. A result such a route gives is therefore kept only if none of its stores (all the
calls' stores, which is what it proves) reaches a control address
(`Machine.writes_controls`). Otherwise the route hands the result on, as it does when a call
fails. A per-instance bound is far tighter than one from any state. A video chip from any
state would have to allow the most DMA it can make on every line.

### `memo.flow`

The memo routes (`memo-first`, `fallback`) run on the machine. The taint routes (`fed`,
`kept`, and their far forms) run, as before, on flat RAM under the cap, with the caller's
`volatile` and the answered addresses volatile. A call they run that loads an answered
address hands the result on to the memo routes, as a volatile load does today. So does a
call that runs past the cap, and a result with a store to a control address. On a hosted
machine no run without the machine stands for its calls, so `flow` goes from `memo-first`
straight to the memo's `fallback`. The state cells
of the memo routes leave out only the machine's volatile addresses, so RAM under banked-out
I/O is state.

### `facts.certify` and `certificate.certify`

- With a machine, `facts.certify` records the entry registers its closures saw. Each closed
  state's record has `entry`, the distinct `[A, X, Y, P]` its calls entered with, and
  `Facts.entry` joins them over the states as `{register: tuple of values}` for A, X, Y and
  each flag C, Z, I, D, V, N (`facts.entry_sets`). The closure ran every call up to the repeat,
  and every later call is one of those again, so the set is every value any call enters with.
  A register with one value is a proven constant at entry; one with several takes those
  values only. `Facts.entry` is None without a machine, or where a state's orbit did not
  close (its certificate makes no claim on the entry registers).

- `facts.certify(..., machine=)` proves each state by the closure on the machine first.
  Where `values` are asked for and the closure's calls read a device, the values (which
  `facts` replays on flat RAM) are taken by the certificate route instead.
- The certificate route, and `certificate.certify(..., machine=)`, take answered addresses as
  inputs, as they take I/O today. A certificate holds for every byte an input could read,
  hence for whatever the device reads. It runs under the cap, so its cycle bound covers the
  stolen cycles, and it is refused where a store it certifies reaches a control address.
  On a hosted machine `certificate.certify` refuses the machine (`ValueError`), and
  `facts.certify` takes only closures: a state whose closure stays open, or whose values
  would need flat replays, raises `Unproven`.

## Why a proof with devices is exact

The claim is that a proof with a machine gives what running the same calls on that machine
gives, as `NativeMPU.orbit(machine=)` runs them: the same end, accesses, edges and `states`.

1. **Plain execution is defined by the adapter.** In every proof, every executed instruction
   goes through the same `DevBus`. It has the same schedule, the same cycle table and the
   same RDY rule, and the cycles stolen are added to `cpu.cycles` before the next instruction.
   An instruction that is run is therefore run as plain execution runs it.
2. **A replayed unit is the unit run again.** A stored unit accessed no device and had no
   stall, so its execution was a function of the memory and registers it read, as it is
   without devices ([memo.md](memo.md#what-a-unit-is-keyed-on)). At replay its reads match.
   `busy(t) >= t + cycles` means no read cycle in the window is stalled, so it would take the
   same cycles. It touches no device, so no device state changes except by time. Devices
   advance lazily, so the next access finds them at the right cycle either way.
3. **Repeat detection holds every state a read can see.** Banking changes nothing here:
   the port is tracked memory, and a part not reached by any access is not read. Suppose calls `a < b`, both entered
   after relevance last grew, have equal states: equal memory, registers, `k % len(period)`
   where periods schedule calls, and canonical bytes of every relevant part, taken at the
   entry cycles `T_a` and `T_b`. Between `a` and `b`, no part outside the
   relevant set was read (else it would have become relevant, after `a`). Run from `b`: every
   value read from memory and registers is the same as from `a`. Every read of a relevant part
   at `T_b + d` gives what the read at `T_a + d` gave, by time-shift invariance with `deps`
   closed. Every stall is the same, because stealing parts are relevant. So the call from `b`
   returns at `R_b = T_b + (R_a - T_a)`. The entry of the next call is part of the call's
   transition. With periods its gap is the same, because the phase index is equal. With
   `next_entry` the parts it depends on are relevant from the start, so their canonical
   bytes at `T_b` equal those at `T_a`, and after the same operations, by time-shift
   invariance, they are equal at `R_b` and `R_a`. `next_entry` is deterministic from those
   parts and `t` and shifts with `t` (guarantee 5), so `T_{b+1} - R_b = T_{a+1} - R_a`, and
   the next entry's phase relative to every relevant part's state is the same. Repeat
   detection needs no separate entry phase: it is in the canonical bytes taken at entry.
   The entry registers are part of the transition too. Without `entry_regs` they are those
   the previous call left (registers the memo tracks are in the state). With it they are
   `entry_regs(T_b)`, which equals `entry_regs(T_a)` because the parts it depends on are
   relevant from the start and their canonical bytes are equal at `T_a` and `T_b`. The
   host's code in `leave` is part of the transition as well: it is a function of the device's
   state and `t` (guarantee 1) and of the memory it reads, which is the proof's memory, and
   its writes go to the proof's memory before the next state is taken. So equal states at
   `a` and `b` give equal memory after the host's code at `R_a` and `R_b`. So the run from `b` is the run from `a`,
   shifted, up to `b + (b - a)`. It reads no part outside the set, and by induction it repeats
   for ever. A part that has never been read cannot have changed any value the calls saw. So
   the calls up to `b` hold every access and edge there are.
4. **Stolen cycles are counted wherever cycles are.** They are in `cpu.cycles`, so
   `max_cycles` stops a call on the machine exactly as plain execution does, and a replay is
   refused if it would take the call past the limit, as before. The taint routes and the
   certificate run without devices, under the cap `m`. A result of theirs is kept only where
   no store of any call reaches a control address. The machine's calls then write no
   control address either, because their stores are those calls' stores (point 5). So each
   device's bound holds from its starting state for the whole run, and a call that finishes
   within `m` of its own cycles finishes within `max_cycles` however many cycles the devices
   take. A call that does not finish within `m` fails the route instead of being assumed.
5. **The taint routes see no device.** The only results the taint routes keep are ones where
   no call they ran loaded an answered address. Such a call reads no device, so on flat RAM
   it reads exactly what it reads on the machine. Its writes to answered addresses go to RAM
   there and to the device on the machine, and either way no load of theirs reads them back.
   Its events are therefore those of the machine's calls, and the routes' arguments
   ([memo.md](memo.md#proven-orbit-from-the-flow-of-the-calls)) apply unchanged. With banked
   parts, the routes take a part's whole ranges as volatile whatever the port holds. A call
   that loads one, banked in or not, hands the result on, so no flat load stands for a device
   read.

What it rests on beyond [memo.md](memo.md#what-the-result-depends-on): the device's
guarantees above, and the cycle table being the 6510's. `tests/test_devices.py` checks the
table against `cloudchaymber.isa` for every opcode, and checks each test device's proofs against
plain execution.

## Tests

`jennings.machine` holds four small devices: a latched register (reads give `$F0 | last
written`), a free-running counter (reads give the cycle phase modulo a period), a stealer
(holds RDY low for a fixed window of every frame), and an interrupt timer whose
`next_entry` enters each call after the `JMP *` in progress when it wraps, so entries jitter
with where calls return. A banked counter checks that its input is volatile only when banked
in. The tests run small routines on them
through every route, with constant and tuple periods, and compare the results with
`MPU.orbit(machine=)` and `reference.reference_orbit`. They also compare each route's result with
the same route run without a machine, on routines that touch no device.
