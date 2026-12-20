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
