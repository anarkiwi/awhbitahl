# awhbitahl

Orbits and certification of repeatedly called 6502/6510 routines, and 6502 code coverage, over
[jennings](https://github.com/anarkiwi/jennings)' native core and
[cloudchaymber](https://github.com/anarkiwi/cloudchaymber)'s instruction semantics.

## Install

```bash
pip install awhbitahl          # wheels carry the native drivers (awhbitahl._native)
pip install awhbitahl[dev]     # + test and lint tooling
```

## Use

```python
from awhbitahl import memo, runfacts
from awhbitahl.native import mpu_of

mpu = mpu_of(image)                            # a jennings MPU with awhbitahl's drivers
end, states, accesses, edges = memo.orbit(mpu, play, 0, 200_000, 100_000)
facts = runfacts.certify(states_from_init, play, volatile)   # accesses, edges, certificates
```

| Module | What |
|---|---|
| `awhbitahl.orbit`, `awhbitahl.memo` | an entry's calls to the first repeated state, natively and without emulating what was seen ([docs/memo.md](docs/memo.md)) |
| `awhbitahl.runfacts` | the run facts of a routine from each start state, each proven by a verified certificate |
| `awhbitahl.components`, `certificate`, `segments`, `driven`, `inputs`, `counters` | autonomous components by data and control taint, their cover calls, certificates verified by replay ([docs/coverage.md](docs/coverage.md#components-and-cover-calls)) |
| `awhbitahl.compose` | calls cut into segments grouped into units by the state they read, and their orbits composed ([docs/segmentation.md](docs/segmentation.md)) |
| `awhbitahl.facts` | accesses, edges, self-modified values, scratch bytes and access slots as plain data ([docs/facts.md](docs/facts.md)) |
| `awhbitahl.native` | the MPU wrapper and the native drivers on a copy of a jennings core's state ([docs/native.md](docs/native.md)) |
| `awhbitahl.coverage` | 6502 code coverage: coverage maps, coverage.py reports on listings, ELF sources, the `--cov6502` pytest plugin ([docs/coverage.md](docs/coverage.md)) |
| `awhbitahl.smc`, `awhbitahl.resolve`, `awhbitahl.explain` | self-modifying-code and interrupt obligations, computed jumps through constant tables, one-way branches explained |
| `awhbitahl.decoding`, `awhbitahl.dataflow` | instruction decoding, roles and value-set transfer ([docs/decoding.md](docs/decoding.md)); each instruction's output-to-input dependencies |

Machines with device models answer the reads of the orbits and proofs as `machine=`
([docs/devices.md](docs/devices.md)).

## Command line

```bash
awhbitahl dis prog.bin@1000 -e 1000 --resolve        # recursive descent from an entry
awhbitahl dis dump.bin -e 600 --labels io.lbl        # outside calls marked external
awhbitahl xref dump.bin 0500 -e 600                  # references in the reached code
pytest --cov6502                                     # 6502 coverage of a test suite
```
