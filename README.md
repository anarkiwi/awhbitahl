# awhbitahl

Observation, init provenance, orbits and certification of repeatedly called 6502/6510
routines, and 6502 code coverage, over
[jennings](https://github.com/anarkiwi/jennings)' native core and
[cloudchaymber](https://github.com/anarkiwi/cloudchaymber)'s instruction semantics.

## Install

```bash
pip install awhbitahl          # wheels carry the native drivers (awhbitahl._native)
pip install awhbitahl[dev]     # + test and lint tooling
```

## Use

```python
from awhbitahl import memo, provenance, runfacts
from awhbitahl.native import mpu_of

mpu = mpu_of(image)                            # a jennings MPU with awhbitahl's drivers
end, states, accesses, edges = memo.orbit(mpu, play, 0, 200_000, 100_000)
starts = provenance.starts(image, init, volatile, accs=range(songs))   # what init leaves per song
facts = runfacts.certify([s.memory for s in starts], play, volatile)  # accesses, edges, certificates
```

| Module | What |
|---|---|
| `awhbitahl.trace` | observed facts of a host-driven program: starts, edges, stored values, stack heights, page-1 accesses and effective addresses ([docs/trace.md](docs/trace.md)) |
| `awhbitahl.freerun` | observed facts of a program, a snapshot (with its VSF chip state) or a tune running free on vagrant-moses' C64 with ROMs and interrupts: also fetched opcodes, per-site data addresses and interrupt entries with their beam positions; the machine's state and beam at cut points, a run's stages, value search and who writes a range ([docs/trace.md](docs/trace.md#free-running)) |
| `awhbitahl.provenance` | init's runs per value of `A`: the start states they leave, their I/O to replay, the addresses they store, and each written byte's provenance, to a return, a pc or the first written instruction ([docs/provenance.md](docs/provenance.md)) |
| `awhbitahl.orbit`, `awhbitahl.memo` | an entry's calls to the first repeated state, natively and without emulating what was seen ([docs/memo.md](docs/memo.md)) |
| `awhbitahl.runfacts` | the run facts (`facts.Facts`) of a routine from each start state, each proven by a verified certificate |
| `awhbitahl.synth` | synthetic facts: the frontier sides the song set leaves unrun, each closed by a certified run from a state with only its needed bits changed, proven unreachable by the code alone, needing an unread byte, or open ([docs/synth.md](docs/synth.md)) |
| `awhbitahl.synthdomain` | what a synthetic state may change and where its runs may load and store: the song set's footprint, stored values and memory-model bounds ([docs/synth.md](docs/synth.md)) |
| `awhbitahl.synthcopies` | copies of a closed side's chain at other addresses and the locations its changes map to there ([docs/synth.md](docs/synth.md#copies)) |
| `awhbitahl.components`, `certificate`, `segments`, `driven`, `inputs`, `counters` | autonomous components by data and control taint, their cover calls, certificates verified by replay ([docs/coverage.md](docs/coverage.md#components-and-cover-calls)) |
| `awhbitahl.compose` | calls cut into segments grouped into units by the state they read: their orbits composed, or a unit closed over its links' read values ([docs/segmentation.md](docs/segmentation.md)) |
| `awhbitahl.factsources` | which start states and synthetic runs give each fact, what one origin alone gives, why synth may vary a byte, and two facts compared; `tools/facts_where.py`, `tools/facts_diff.py` ([docs/factsources.md](docs/factsources.md)) |
| `awhbitahl.cost` | deterministic counts of a certification's work per state: routes tried, passes over the calls, compositions, work repeated and discarded; `tools/facts_cost.py` ([docs/cost.md](docs/cost.md)) |
| `awhbitahl.facts` | the one certified facts type `Facts` and its song-set `union`: accesses, edges, self-modified values, scratch bytes and access slots as plain data ([docs/facts.md](docs/facts.md)) |
| `awhbitahl.native` | the MPU wrapper and the native drivers on a copy of a jennings core's state ([docs/native.md](docs/native.md)) |
| `awhbitahl.coverage` | 6502 code coverage: coverage maps, coverage.py reports on sidecar-backed sources (ELF sources here, listings from [jennings-handler](https://github.com/anarkiwi/jennings-handler)), the `--cov6502` pytest plugin ([docs/coverage.md](docs/coverage.md)) |
| `awhbitahl.coverage.obligations`, `awhbitahl.explain` | self-modifying-code and interrupt obligations over cloudchaymber's static analysis, one-way branches explained |

Machines with device models answer the reads of the orbits and proofs as `machine=`
([docs/devices.md](docs/devices.md)).

## Command line

```bash
pytest --cov6502                                     # 6502 coverage of a test suite
```
