# Orbits with devices

A machine's devices (jennings' docs/devices.md: the parts, the C ABI, the call schedule and the
bus cycles) answer the reads of `MPU.orbit` and `provenance.starts` when given as `machine=`.
With no machine each behaves exactly as it does without devices. The proofs that took a
machine (`facts.certify(machine=)`, `certificate.certify`, `memo.orbit`) are removed in 0.8.0
and 0.8.1 ([removed-0.8.md](removed-0.8.md)).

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
other. An orbit run on the machine takes as volatile, by address, the caller's `volatile`
less the addresses the machine answers (`Machine.volatile(spans)`), and its state cells
include RAM under the answered addresses. Without a machine the caller's `volatile` is taken
by address, as before.

## Plain execution

`NativeMPU.run_to_rts_accesses(..., machine=)` and `MPU.orbit(..., machine=)` run the calls on
the devices. The orbit's digest is the RAM (or cells) digest together with the relevant
parts' canonical bytes. `jennings.machine.reference_orbit` does the same in Python over
`NativeMPU.step`, with its own cycle table. A call that does not return within
`max_cycles`, the cycles stolen counted, ends the orbit as `"cycles"`, and one that leaves its
frame other than by its own RTS as `"left"`, as without a machine.

## Why an orbit with devices is exact

The claim is that the orbit's first repeated state holds every access and edge the calls on
that machine make, for ever.

1. **Execution is defined by the adapter.** Every executed instruction goes through the
   same `DevBus`. It has the same schedule, the same cycle table and the same RDY rule, and
   the cycles stolen are added to `cpu.cycles` before the next instruction.
2. **Repeat detection holds every state a read can see.** Banking changes nothing here:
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
   the previous call left (registers the orbit tracks are in the state). With it they are
   `entry_regs(T_b)`, which equals `entry_regs(T_a)` because the parts it depends on are
   relevant from the start and their canonical bytes are equal at `T_a` and `T_b`. The
   host's code in `leave` is part of the transition as well: it is a function of the device's
   state and `t` (guarantee 1) and of the memory it reads, which is the orbit's memory, and
   its writes go to the orbit's memory before the next state is taken. So equal states at
   `a` and `b` give equal memory after the host's code at `R_a` and `R_b`. So the run from `b` is the run from `a`,
   shifted, up to `b + (b - a)`. It reads no part outside the set, and by induction it repeats
   for ever. A part that has never been read cannot have changed any value the calls saw. So
   the calls up to `b` hold every access and edge there are.
3. **Stolen cycles are counted wherever cycles are.** They are in `cpu.cycles`, so
   `max_cycles` stops a call on the machine exactly as it stops one without devices.

What it rests on: the device's guarantees above, and the cycle table being the 6510's.

## Tests

`crates/awhbitahl-core/tests/device.rs` holds four small devices: a latched register (reads give
`$F0 | last written`), a free-running counter (reads give the cycle phase modulo a period), a
stealer (holds RDY low for a fixed window of every frame), and an interrupt timer whose
`next_entry` enters each call after the `JMP *` in progress when it wraps, so entries jitter
with where calls return. The tests run small routines on them, with constant and tuple
periods, and check the orbit's end and states.
