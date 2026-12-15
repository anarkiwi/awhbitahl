# Init provenance and start states

`awhbitahl.provenance` runs an init routine once per value of `A` and gives the start states it
leaves: each run's 64 KiB memory, its volatile accesses to replay first, and the addresses it
stored to. `Run` tags every byte init writes with where its value came from.

```python
from awhbitahl import provenance

states = provenance.starts(image, init, volatile, accs=range(songs))   # [State]
runs = provenance.run(image, init, range(songs), volatile, skip=True)  # Init
gathered = provenance.gather(image, states, volatile)                  # Starts
tags = provenance.Run(image, volatile).call(init, a).tags              # {addr: tag}
```

## Runs

`run(image, pc, accs, volatile, machine=None, skip=False)` runs init at `pc` on a copy of
`image` with `A` set to each value in `accs`. It returns an `Init`. With `skip`, a value init
never returns with is left out. Without `skip`, it raises the machine's `RuntimeError`.

A machine is `machine(mem, pc, a)`. It runs init on `mem` (a `bytearray` it leaves as init
does) and gives `(io, stored)`:

- `io` is the run's volatile accesses `(addr, value, write)` in order. A machine giving
  `(addr, value)` pairs gives writes only.
- `stored` is every address it stored to.

`native(volatile, max_cycles=MAX_CYCLES)` is the default machine. It runs on the jennings
native core (a `trace.Session`) and raises `RuntimeError` when init does not return within
`max_cycles` cycles. Its bus has the dummy accesses of the 6502:

- An indexed access reads its address before the carry. A load does so only where the index
  crosses a page.
- A read-modify-write stores back the byte it read before it stores its result.

Its `stored` holds every byte init wrote, each push and the return addresses of the run's
own frame and of each `JSR` that ran.

`starts(image, init, volatile, accs=None, machine=None)` is `states(run(...))` over the
distinct values of `accs` (default `[0]`), ascending.

`Init` is a `Starts` with these fields besides:

| Field | Meaning |
|---|---|
| `accs` | the values of `A` that ran (the labels) |
| `image` | the image the runs started from |
| `writes[i]` | run `i`'s volatile writes `(addr, value)`, in order |
| `stored[i]` | the addresses run `i` stored to, ascending |
| `io[i]` | run `i`'s volatile accesses `(addr, value, write)`, reads included |

## Start states

A `State(label, memory, io=(), stored=None)` is one start state:

- `label` names it.
- `memory` is its 64 KiB.
- `io` is the volatile accesses to replay before the first call.
- `stored` is the addresses written to leave it. None means the bytes where it differs from
  the image.

`states(init)` gives the `State` of each run of an `Init`, labelled by its `A`.

`gather(image, states, volatile)` gives the `Starts` of states taken over `image`. Labels must
differ and each memory must be 64 KiB. Otherwise it raises `ValueError`.

A `Starts(labels, states, io, free, kept)` holds the states together:

| Field or method | Meaning |
|---|---|
| `states` | the memories, one row per state |
| `io` | the replay of each state |
| `free` | the addresses stored outside the stack page and the volatile ranges (`kept`), ascending |
| `mask` | `free` as a boolean array |
| `values()` | `{addr: [values]}`: each free byte's value in each state |
| `same()` | the free bytes holding one value in every state |
| `with_states(images)` | these with 64 KiB images besides (no label, nothing replayed). The free bytes include those where an image differs from the first state |

## Provenance tags

`Run(image, volatile).call(pc, a=0, max_steps=10_000_000)` steps init on the native core and
carries a tag per register and byte. It gives `tags` (`{addr: tag}`, every byte written),
`vals` (the byte each key was first loaded with), `writes` (volatile writes) and `mem`. It
raises `RuntimeError` when init does not return within `max_steps` instructions.

A key is `(base, off)`: `off` past the word at key `base`, or `(None, addr)` for an absolute
address. A tag is one of:

| Tag | Meaning |
|---|---|
| `None` | a constant of init's code (an immediate, a stack pointer, a return address) |
| `("L", key)` | the byte loaded at `key` |
| `("W", keys, 0, n)` | the low byte of addition chain `n` on a word loaded at one of `keys` |
| `("W", key, 1, n)` | the high byte of chain `n` on the word at `key` |
| `X` (`"X"`) | anything else: other arithmetic, decimal mode, a volatile read |

A read through a pointer whose two bytes are a word's, or a chain on it, is keyed by that
word and the offset from the value it held.

## Comparing implementations

`tools/provenance_compare.py` compares `provenance` with another module that has the same
`run`, `states` and `Run`, by default `deity_informant.initruns`. It compares the runs, start
states, I/O, stored addresses and byte tags, and prints one JSON line per case.

```bash
python tools/provenance_compare.py --cases                     # the test programs
python tools/provenance_compare.py T.sid... --images DIR --volatile D000-E000
```

For a SID it runs every song. The image is `DIR/<stem>.bin` if given, else the payload over
zeros. Both implementations raising counts as equal. The tool exits 1 if any case differs.
