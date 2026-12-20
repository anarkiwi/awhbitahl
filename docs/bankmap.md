# Host page maps

Pass a host map to `runfacts.certify` with `machine=`. The map selects one of
eight configurations using the effective low three bits of the port at
`$00/$01`. Each row has one byte per 256-byte page. Use 0 for RAM, 1 for
ROM with writable underlying RAM, and 2 for output. Reads from output
windows cannot be certified. The port page must remain RAM.

## deity-informant

Use the host's existing ROM image, page tables and pull mask.

```python
from awhbitahl import banked, bankmap, runfacts
from deity_informant.smc.machines import banked_map

machine = bankmap.from_pages(**banked_map())
facts = runfacts.certify(states, pc, [], machine=machine)
lift_facts = banked.trace(states[0], pc, machine)
```

## vagrant-moses

For a host with write-only I/O, supply a 64 KiB image containing the
host's BASIC, character and KERNAL ROM bytes at their mapped addresses.

```python
from awhbitahl import bankmap, runfacts
from vagrant_moses import memmap as mm
import numpy as np

pages = np.array([0, 1, 1, 1, 2], dtype=np.uint8)
addresses = np.arange(0, 65536, 256)
configs = [
    pages[mm.region(addresses, bits)]
    for bits in range(8)
]
machine = bankmap.from_pages(configs=configs, rom=rom)
facts = runfacts.certify(states, pc, [], machine=machine)
```

Use `facts.bank_fetches[address, bank]` to resolve code bytes in each view
and `facts.bank_accesses[pc, store, bank]` for data addresses.

## Composing two independent segments

Set `Map(..., cut=pc)` to try a split at an instruction reached once
per call. For example, with a page-table map, use
`dataclasses.replace(machine, cut=second_voice)`. The first call runs
as a prefix. After that, each part must hand off constant registers
and every RAM byte touched by both parts must be constant at each
boundary. The two port registers are always shared. A shared byte may
have different values at the cut and at return.

Under these conditions the varying bytes at call boundaries belong
to just one part each. Each part repeats from its own previous state
independently. Every future transition is then one already executed,
including its instruction fetches, bank selections and memory effects.
The sum of the two longest segment times must fit the call budget.
The certificate records both earlier call indices in `repeats`.
If the split cannot be proved, the joint orbit continues up to the
same call limit. Finite prefixes always execute the requested calls.

## C64 lifter integration

The C64 host and its `machine_facts` API moved from vagrant-moses to
levytayshun. Use the host's post-init RAM and registers, including the
port direction and latch, for a repeated entry called with A zero.

```python
from awhbitahl import banked, bankmap
from deity_informant import wholeprog
from levytayshun import host

config = host.bank_map(roms)
facts = banked.trace(state, pc, bankmap.from_pages(**config))
program = wholeprog.lift(bytes(state.memory), [pc], [(0xD000, 0xE000)], facts, bank=config)
```

## Measuring a bounded play orbit

`banked.measure(state, pc, machine, limit, max_cycles, trace_calls=0)`
returns the completed call count, total cycles, executed starts and banked
access and fetch maps. `repeat` identifies the earlier call boundary when the
state returns to it. A prefix still open at `limit` has `repeat=None`.
Each of the first `trace_calls` calls contributes one ordered list of
`pc << 17 | store << 16 | addr` keys to `logs`. Measurement tracks whole-state
repeats even when the map provides a segment cut.
