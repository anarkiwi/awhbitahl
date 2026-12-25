# awhbitahl

Observation, init provenance, orbits and certified run facts of repeatedly called 6502/6510
routines, and 6502 code coverage, over the native core of
[jennings](https://github.com/anarkiwi/jennings) and the instruction semantics of
[cloudchaymber](https://github.com/anarkiwi/cloudchaymber).

## Install

```bash
pip install awhbitahl          # wheels carry the native drivers (awhbitahl._native)
pip install awhbitahl[dev]     # + test and lint tooling
```

## Use

```python
from awhbitahl import provenance, runfacts
from awhbitahl.native import mpu_of

mpu = mpu_of(image)                            # a jennings MPU with awhbitahl's drivers
end, states, accesses, edges = mpu.orbit(play, 0, 200_000, 100_000)  # to the first repeated state
starts = provenance.starts(image, init, volatile, accs=range(songs))  # what init leaves per song
mems = [s.memory for s in starts]
facts = runfacts.certify(mems, play, volatile)               # every call, each state proven
first = runfacts.certify(mems, play, volatile, calls=4096)   # the first 4,096 calls only
```

| Module | What |
|---|---|
| `awhbitahl.trace` | observed facts of a host-driven program: starts, edges, stored values, stack heights, page-1 accesses and effective addresses ([docs/trace.md](docs/trace.md)) |
| `awhbitahl.freerun` | observed facts of a program, a snapshot (with its VSF chip state) or a tune running free on vagrant-moses' C64 with ROMs and interrupts: also fetched opcodes, per-site data addresses and interrupt entries with their beam positions; the machine's state and beam at cut points, a run's stages, value search and who writes a range ([docs/trace.md](docs/trace.md#free-running)) |
| `awhbitahl.provenance` | init's runs per value of `A`: the start states they leave, their I/O to replay, the addresses they store, and each written byte's provenance, to a return, a pc or the first written instruction ([docs/provenance.md](docs/provenance.md)) |
| `awhbitahl.runfacts` | the run facts (`facts.Facts`) of a routine from each start state: of every call, or of the first `calls` ([docs/facts.md](docs/facts.md)) |
| `awhbitahl.planned`, `awhbitahl.observe` | one observation of the calls, a model of what it shows and the one proof it chooses ([docs/planned.md](docs/planned.md)) |
| `awhbitahl.synth` | synthetic facts: the frontier sides the song set leaves unrun, each closed by a certified run from a state with only its needed bits changed, proven unreachable by the code alone, needing an unread byte, or open ([docs/synth.md](docs/synth.md)) |
| `awhbitahl.synthdomain` | what a synthetic state may change and where its runs may load and store: the song set's footprint, stored values and memory-model bounds ([docs/synth.md](docs/synth.md)) |
| `awhbitahl.synthjoin` | the song facts joined with synth's accepted runs, each added once, and the proofs over them ([docs/synth.md](docs/synth.md#fixpoint)) |
| `awhbitahl.synthcopies` | copies of a closed side's chain at other addresses and the locations its changes map to there ([docs/synth.md](docs/synth.md#copies)) |
| `awhbitahl.factsources` | which start states and synthetic runs give each fact, what one origin alone gives, why synth may vary a byte, and two facts compared; `tools/facts_where.py`, `tools/facts_diff.py` ([docs/factsources.md](docs/factsources.md)) |
| `awhbitahl.cost` | deterministic counts of a certification's work per state: calls observed, situations run and discarded, refinements; `tools/facts_cost.py` ([docs/cost.md](docs/cost.md)) |
| `awhbitahl.facts` | the one certified facts type `Facts`, its join `joined` and song-set `union`, `diff`: accesses, edges, stored and self-modified values, scratch bytes and access slots as plain data ([docs/facts.md](docs/facts.md)) |
| `awhbitahl.native` | the MPU wrapper and the native drivers on a copy of a jennings core's state ([docs/native.md](docs/native.md)) |
| `awhbitahl.coverage` | 6502 code coverage: coverage maps, coverage.py reports on sidecar-backed sources (ELF sources here, listings from [jennings-handler](https://github.com/anarkiwi/jennings-handler)), the `--cov6502` pytest plugin ([docs/coverage.md](docs/coverage.md)) |
| `awhbitahl.coverage.obligations`, `awhbitahl.explain` | self-modifying-code and interrupt obligations over cloudchaymber's static analysis, one-way branches explained |

Machines with device models answer the reads of `MPU.orbit` and `provenance` as `machine=`
([docs/devices.md](docs/devices.md)). Names removed in 0.8.0 and 0.8.1:
[docs/removed-0.8.md](docs/removed-0.8.md).

## Command line

```bash
pytest --cov6502                                     # 6502 coverage of a test suite
```
