# Host page maps

Pass a host map to `runfacts.certify` with `machine=`. The map selects one of
eight configurations using the effective low three bits of the port at
`$00/$01`. Each row has one byte per 256-byte page. Use 0 for RAM, 1 for
ROM with writable underlying RAM, and 2 for output. Reads from output
windows cannot be certified. The port page must remain RAM.

## deity-informant

Use the host's existing ROM image, page tables and pull mask.

```python
from awhbitahl import bankmap, runfacts
from deity_informant.smc.machines import banked_map

machine = bankmap.from_pages(**banked_map())
facts = runfacts.certify(states, pc, [], machine=machine)
```

## vagrant-moses

For a host with write-only I/O, supply a 64 KiB image containing the
host's BASIC, character and KERNAL ROM bytes at their mapped addresses.

```python
from awhbitahl import bankmap, runfacts
from vagrant_moses import memmap as mm

pages = bytes([0, 1, 1, 1, 2])
configs = [
    bytes(pages[mm.region(addr, bits)] for addr in range(0, 65536, 256))
    for bits in range(8)
]
machine = bankmap.from_pages(configs=configs, rom=rom)
facts = runfacts.certify(states, pc, [], machine=machine)
```

Use `facts.bank_fetches[address, bank]` to resolve code bytes in each view
and `facts.bank_accesses[pc, store, bank]` for data addresses.
