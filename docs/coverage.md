# Coverage

`awhbitahl.coverage` records which bytes a 6502 program executed, which way each branch
went, and which data bytes it read or wrote. Recording lives in the engine VM
(`CoverageVM`), so deity-informant's drivers (`run_sub`, `run_irq`, `run_irq_driven`)
are covered as well as `CoverageMPU.step`. On top of the recording sit coverage.py
reporting (listings or ELF/DWARF sources), a static self-modifying-code and interrupt-vector
analysis with test obligations, `explain` for branches that only went one way, and a pytest
plugin.

```bash
pip install awhbitahl   # numpy, coverage.py, pyelftools, tqdm
```

## Walkthrough: the sequencer fixture

[`tests/fixtures/sequencer`](#fixture) is a three-voice tone sequencer built with llvm-mos.
Build it (or use the committed `sequencer.bin.elf`), run song 0, and report:

```bash
docker build --target artifacts --output type=local,dest=tests/fixtures/sequencer \
    tests/fixtures/sequencer
```

```python
from awhbitahl.coverage import CoverageMPU, call
from awhbitahl.coverage.elf import load_elf, write_sidecars
from awhbitahl.explain import explain
from awhbitahl.coverage.report import write_data
from awhbitahl.coverage.obligations import check, write_obligations
from cloudchaymber.vsa.smc import analyze

mem, syms = load_elf("sequencer.bin.elf")

def song0(mpu):                                  # deterministic driver, reused by explain
    mpu.memory = mem.tolist()
    call(mpu, syms["init"], a=0)
    for _ in range(300):
        call(mpu, syms["play"])

mpu = CoverageMPU()
song0(mpu)
cov = mpu.cov

fx = ("fx_off", "fx_vibrato", "fx_slide", "fx_pulse")   # reached only by RTS dispatch
entries = {syms["init"]: {"a": {0, 1}}, syms["play"]: {}} | {syms[h]: {} for h in fx}
smc = analyze(mem, entries, **cov.oracle())      # code-byte writers, values, vectors
assert not check(smc, cov)                       # every dynamic code write was predicted

sources = write_sidecars("sequencer.bin.elf", ["init", "play"])   # sequencer.s, freq.c
write_data(cov, sources + [write_obligations(smc, "smc.txt")])
print(explain(song0, cov, smcmap=smc, symbols=syms))
```

```bash
coverage report -m      # with the .coveragerc below: sequencer.s, freq.c and smc.txt
```

`sequencer.s` shows the portamento code as missing and `voice+9` (`lda slide,x; beq vibrato`)
as a partial branch; `smc.txt` lists the self-modified operand obligations. `explain`
says why the branch never fell through:

```
voice+9: only taken (record 50432)
  constant A at init_voice+12
  constant X at voices
  slide set by init_voice+20
  slide also written by fx_slide ...
```

`slide` only ever held init's `lda #0`, and the never-executed `fx_slide` handler is the
other writer, so a test that plays song 1 (whose patterns use effect `$92`) covers the
branch. Interrupt-driven code adds vector obligations ([Interrupts](#interrupts)); the
[pytest plugin](#pytest-plugin) records each test's coverage under its node id.

```python
from awhbitahl.coverage import CoverageMPU, CoverageMap, EXEC, call, one_way

mpu = CoverageMPU(pc=0x0800)          # drop-in MPU; mpu.cov survives reset()
...                                   # load code, mpu.step() / mpu.irq() / mpu.nmi()
call(mpu, 0x1000, a=0, counter=(0x0300, 64))  # run to RTS; $0300 = instructions // 64 & $FF before each
cov = mpu.cov
executed = (cov.flags & EXEC).nonzero()[0]
one_way(cov, mpu.memory)              # {(branch pc, target never taken)}
cov.save("run.npz")
total = CoverageMap.load("a.npz")
total |= CoverageMap.load("b.npz")    # OR flags, add hits, union the sets

from cloudchaymber.isa import lift
from cloudchaymber.vm import run_sub
from awhbitahl.coverage import CoverageVM
vm = CoverageVM(mem)                  # any PcodeVM driver
run_sub(vm, 0x1000, {}, lift)
vm.cov
```

## CoverageMap

| field | meaning |
|---|---|
| `flags` | `uint8[65536]`, OR of the flags below per address |
| `hits` | `uint32[65536]`, executions of the instruction starting at each address |
| `edges` | `{(src, dst)}` dynamic control transfers: `JMP (ind)`, `RTS`, `RTI`, `BRK` |
| `entries` | `{(vector, target)}` interrupts taken through `CoverageMPU.irq`/`nmi` |
| `variants` | `{(pc, bytes)}` instructions run with a written byte (bytes little-endian) |
| `defuse` | `{(writer, cell, pc)}` code or pointer bytes used at `pc` whose last store was at `writer` |
| `image` | `uint8[65536]`, 1 where an instruction ran with none of its bytes written |
| `chains` | `{(pointer, previous target or -1, target)}` every vector consumption (IRQ, NMI, BRK, `JMP (ind)`) |

| flag | value | set on |
|---|---|---|
| `EXEC` | 1 | an executed opcode byte (JAM included) |
| `OPERAND` | 2 | the operand bytes of an executed instruction |
| `TAKEN` | 4 | a conditional branch that branched |
| `FALLTHRU` | 8 | a conditional branch that did not branch |
| `READ` | 16 | a data byte loaded by an instruction |
| `WRITE` | 32 | a data byte stored by an instruction |

Branch direction comes from the opcode's tested flag, so a zero-offset branch is still
classified. `READ`/`WRITE` cover the instruction's own data accesses (including `PHA`/`PHP`
pushes and `PLA`/`PLP` pulls) and the pointer bytes read by `JMP (ind)` (with the NMOS
page wrap), `BRK`, and taken IRQ/NMI entries; opcode fetch and the return-address/status
stack traffic of `JSR`/`RTS`/`RTI`/`BRK` and interrupt entry are not flagged.
`CoverageVM.last_writer` (`int32[65536]`, -1 for the image) tracks the last instruction to
store each byte (the `JSR` or `BRK` for the return address and status it pushes, and the
vector address, e.g. `$FFFE`, for an IRQ/NMI frame), which `variants`, `defuse` and `image` are built from; a consumed pointer
byte that was written adds a `defuse` record whose `pc` is the `JMP (ind)` or `BRK`, or the
handler for IRQ/NMI. `CoverageVM.vector_target` holds the last target taken through each
pointer, the previous target of the next `chains` record. `save` writes one `.npz`;
`CoverageMap.load` reads it back (files without the newer keys load with them empty).

`call(mpu, addr, a=0, x=0, y=0, max_steps=1_000_000, counter=None)` pushes the sentinel
`RETURN` and steps until it returns there; with `counter=(address, steps)`, the byte at
`address` holds `n // steps & $FF` before the `n`-th instruction, so code polling a
hardware counter there terminates. There is no default address: the caller names it.

`one_way(cov, mem)` gives the branches a coverage map saw go one way only and the targets
they never took. The static flow helpers it uses (`successors`,
`instruction_bytes`, `control_operands`, `STOPS`, `return_edges`, `control_dependence`) are
`cloudchaymber.flow.graph`'s ([cloudchaymber docs/flow.md](https://github.com/anarkiwi/cloudchaymber/blob/main/docs/flow.md#graphs)).

## Reporting

`coverage report/html/xml/lcov` (with `--fail-under`) work on 6502 code through the
`awhbitahl.coverage.plugin` coverage.py plugin. A reported source `prog.s` needs a sidecar
`prog.s.jcov` (`save_sidecar`); `elf.write_sidecars` writes them for ELF/DWARF sources,
[jennings-handler](https://github.com/anarkiwi/jennings-handler)'s `listing.Listing` writes a
disassembly and its sidecar from memory, entry points and a `CoverageMap`, and `write_data`
turns a `CoverageMap` into coverage.py branch data.

```python
from awhbitahl.coverage.report import write_data

write_data(mpu.cov, "prog.s")                 # .coverage-6502
write_data(mpu.cov, "prog.s", suffix=True, context="test_a")   # per-process, for combine
```

`write_data` erases a new data file on its first write; to add several contexts to one file
pass the same open `coverage.CoverageData` as `data=`.

```ini
# .coveragerc
[run]
plugins = awhbitahl.coverage.plugin
data_file = .coverage-6502
branch = True
```

```bash
coverage combine                  # merge suffixed .coverage-6502.* files
coverage report -m --fail-under=90
coverage html; coverage lcov
```

The sidecar is JSON and independent of how the source was produced:

| key | rows | meaning |
|---|---|---|
| `lines` | `[line, address]` | instruction start addresses of each executable line |
| `arcs` | `[from, to]` | static arcs; `(-L, L)` enters at line `L`, `(L, -L)` leaves from it (a branch to its own line also uses `(L, -L)`) |
| `transitions` | `[address, mask, from, to]` | arc `(from, to)` ran when `flags[address] & mask` and line `to` executed |

`write_data` also adds each dynamic edge whose ends both map to lines. A branch line has two
exits, so a branch seen going one way is a partial branch, and the missing arc message names
both lines with their addresses.

## Sources from ELF/DWARF

`awhbitahl.coverage.elf` reports the original assembly and C of a program built with debug
line tables (e.g. llvm-mos `-g`, whose `.elf` sits beside the binary).

```python
from awhbitahl.coverage import CoverageMPU, call
from awhbitahl.coverage.elf import load_elf, write_sidecars
from awhbitahl.coverage.report import write_data

mem, syms = load_elf("prog.elf")              # 64K image of PT_LOAD segments, {symbol: address}
mpu = CoverageMPU(memory=mem.tolist())
call(mpu, syms["init"], a=0)                  # run a subroutine to its RTS
for _ in range(300):
    call(mpu, syms["play"])
sources = write_sidecars("prog.elf", ["init", "play"])       # <source>.jcov per source file
write_data(mpu.cov, sources)
```

Every instruction start inside a DWARF row's range `[address, next row address)` maps to the
row's line (line-0 rows continue the previous line), so a C line usually owns several
addresses. Arcs come from each instruction's static successors (`cloudchaymber.flow.graph`):
flow within a line adds no arc, a branch or jump back into its own line is `(L, -L)`, flow
with no successor in the same source exits `(L, -L)`, and the given entries, `JSR` callees
and starts with no static predecessor (e.g. RTS-dispatch targets) enter `(-L, L)`. DWARF
paths under the compilation directory (`/work` in the llvm-mos SDK container) resolve against
`root` (default: the ELF's directory); `write_sidecars` skips sources that do not exist.

`call` pushes the return address `RETURN - 1` and steps until the subroutine returns to
`RETURN` at the caller's stack depth, raising `RuntimeError` after `max_steps`.

### Fixture

`tests/fixtures/sequencer` is an original three-voice tone sequencer (`sequencer.s`, with the
note-to-frequency helper in `freq.c`) writing each voice's registers to an output device at
`$B400`: `init` (A = song) at `$1000`, `play` at `$1003`.
It uses self-modifying pattern/sequence pointers and voice register offsets, a PHA/PHA/RTS
effect dispatch, vibrato only in song 0 and portamento only in song 1. It is built for
llvm-mos' platform-neutral `mos-common` target; the committed raw `sequencer.bin` (loaded at
`$1000`) and `sequencer.bin.elf` are rebuilt reproducibly with the llvm-mos SDK image, and CI
fails if they differ:

```bash
docker build --target artifacts --output type=local,dest=tests/fixtures/sequencer \
    tests/fixtures/sequencer
```

## Static SMC analysis

`cloudchaymber.vsa.smc.analyze` finds, without running the program, every instruction that can
write each code byte and the values the byte can hold, and the interrupt handlers constant
vector pairs install ([cloudchaymber docs/smc.md](https://github.com/anarkiwi/cloudchaymber/blob/main/docs/smc.md)). A coverage map gives it the
runs' oracle inputs: `CoverageMap.oracle()` is `{"edges", "interrupts", "executed"}`.

```python
from cloudchaymber.vsa.smc import analyze

smc = analyze(mem, {syms["init"]: {"a": {0, 1}}, syms["play"]: {}}, **mpu.cov.oracle())
```

### SMC obligations

`awhbitahl.coverage.obligations.obligations(smc)` turns the cells into test obligations: for every cell and writer, the
writer's value was executed or, for a vector byte, consumed (`def`, a `defuse` record); for
code cells that are not `data_dependent`, every executable variant was executed (`value`:
`variants`, or for the image byte an `image` run of an instruction covering the cell); every
static interrupt handler was entered (`entry`) and every handler chain edge taken (`chain`,
see [Interrupts](#interrupts)). `write_obligations(smc, "smc.txt", labels)` writes one line per
obligation and a sidecar whose `obligations` table (`[line, kind, cell, a, b]`) `write_data`
evaluates against a `CoverageMap`, so `coverage report --fail-under` gates these obligations
alongside code. `check(smc, cov)` lists dynamic code and vector writes the analysis did not
predict (a writer outside W(cell), or an executed byte outside Var(cell)).

| row kind | holds when (`report.held`) |
|---|---|
| 0 | `(a, cell, *)` in `defuse`: writer `a`'s value at `cell` was used |
| 1 | `cell` was executed holding byte `a` after a code write (`variants`) |
| 2 | the instruction at `b` ran with none of its bytes written (`image`) |
| 3 | `(cell, *, a)` in `chains`: target `a` was taken through pointer `cell` |
| 4 | `(cell, a, b)` in `chains`: target `b` followed target `a` through `cell` |

```python
from awhbitahl.coverage.obligations import check, write_obligations
from awhbitahl.coverage.report import write_data
from cloudchaymber.vsa.smc import analyze

smc = analyze(mem, entries, **mpu.cov.oracle())
assert not check(smc, mpu.cov)
write_data(mpu.cov, [write_obligations(smc, "smc.txt", {0x1064: "seq_rd+1"}), "sequencer.s"])
```

## Interrupts

`analyze(..., vectors=VECTORS)` treats vector bytes like code bytes, enters the handlers that
constant pairs install and reports torn vectors ([cloudchaymber docs/smc.md](https://github.com/anarkiwi/cloudchaymber/blob/main/docs/smc.md#interrupts)).

The `entry` obligation of a handler holds once it was taken through its vector; a `chain`
edge from a handler on the same vector holds when that handler's target was followed by the
new one (`chains` record `(vector, source, handler)`), and from any other source when the
handler followed no target or one of that vector's handlers. The writers of vector bytes
carry `def` obligations, held when an interrupt or `JMP (ind)` consumed their value.

```python
from awhbitahl.coverage import CoverageMPU
from awhbitahl.coverage.report import held
from awhbitahl.coverage.obligations import check, obligation_rows
from cloudchaymber.vsa.smc import analyze

smc = analyze(mem, [init])         # init installs h1 with SEI; h1 -> h2 -> h3 -> h1
mpu = CoverageMPU(memory=mem.tolist(), pc=init)
for _ in range(5):                 # h3's vector write is only consumed by the fifth IRQ
    while mpu.pc != idle:
        mpu.step()
    mpu.irq()
missing = [ob for ob, rows in obligation_rows(smc) if not held(rows, mpu.cov).any()]
assert not missing and not check(smc, mpu.cov) and not smc.hazards
```

`CoverageMPU.irq()`/`nmi()` always enter through the current vector. To make
cloudchaymber's `run_irq`/`run_irq_driven` follow a rewritten vector, pass
`handler=vector(0xFFFE)` (`from cloudchaymber.vm import vector`),
which reads the vector from `vm.mem` at each entry.

## Explaining partial branches

`awhbitahl.explain.explain(run, cov, smcmap=None, symbols=None, progress=False)`
answers why a branch only went one way. `run(mpu)` is the deterministic driver that produced
`cov`; it is called again on a fresh `TraceMPU` (a `CoverageMPU` recording each
instruction's loads and stores from `_rd`/`_wr`, its stack pointer and which operand bytes
were written during the run). For every branch with exactly one of `TAKEN`/`FALLTHRU`, the
dynamic backward slice of its condition (`"PC"` in `cloudchaymber.flow.semantics.instance`, `addressed`) is taken at its
last executed instance: walking the trace backward, each record that sets a needed location
replaces it with that output's inputs. Flow templates are cached per instruction bytes and
records that cannot set a needed location are skipped.

The slice follows registers, flags, memory, address dependencies (an indexed load depends on
its index; a pull on SP), self-modified operands (`flow(..., operands=)` ties an operand-built
constant to its bytes, kept only when the run wrote them), the stack traffic of
JSR/RTS/RTI/BRK and interrupt entries (RTI restores the flags from the status byte the
entry pushed), and registers a driver sets between steps (constants at `None`, "driver").

| `Explanation` field | meaning |
|---|---|
| `branch`, `direction`, `index` | branch address, the direction seen, trace record sliced |
| `inputs` | `{location: value}` never set before the branch: bytes read but not written by the run (tune data, initial image) and registers at the first step |
| `constants` | `Constant(pc, loc)`: `loc` set by `pc` from no data input, e.g. `lda #0` |
| `pcs`, `writers` | instructions in the slice; `{address: pcs}` that set its bytes |
| `alternatives` | with `smcmap`: `{address: static writers never executed}`, from `SmcMap.writers` target sets |

`explain` returns an `Explanations` list whose `str` is the compact text
(`format_explanations`, addresses as `label+offset` from `symbols`, e.g. `load_elf`'s).
`slice_of(trace, index, roots=("PC",), initial=None)` slices any record of a `TraceMPU.trace`.
Bytes the driver writes directly into memory between steps count as inputs with the value
read. Alternatives are as precise as the `SmcMap`: code reached through observed transfers
keeps its register values (on the fixture only `fx_slide` is listed for `slide`), while
executed code that `analyze` still had to seed runs in an unknown context, so indexed stores
reachable only from such seeds list every address their index can
reach.

## pytest plugin

`awhbitahl.coverage.pytest_plugin` is registered as a `pytest11` entry point and is inert
unless `pytest --cov6502[=DATAFILE]` (default `.coverage-6502`) is given; importing it does
not load numpy or the engine. The `cov6502` fixture creates or adopts the MPUs a test runs
and names the sources to report:

```python
def test_song1(cov6502):
    mpu = cov6502.mpu(memory=mem.tolist())     # or cov6502.adopt(mpu | vm | cov)
    call(mpu, syms["init"], a=1)
    for _ in range(300):
        call(mpu, syms["play"])
    cov6502.sources(*sources, "smc.txt")        # sidecar-backed sources
```

At teardown the merged maps of the test are written with `write_data` under
`context=<nodeid>` to `DATAFILE.<worker>` (`gwN` under xdist, `main` otherwise); the
controller removes earlier `DATAFILE.*` files at session start. Combine and report with the
plugin's `.coveragerc`:

```bash
pytest -n auto --cov6502
coverage combine && coverage report -m && coverage html --show-contexts
```

## The learner's taint

A `Learner` (`awhbitahl._native`, [native.md](native.md#drivers)) taints every location of a
call (64 KiB of memory and the registers, `REG + index`) with the entry locations its value
came from. The planned observation learns its classes by it (`Observation.learn`,
[planned.md](planned.md)) and synth learns a call's needs by it ([synth.md](synth.md)):

- data, per instruction, from deity-informant's `cloudchaymber-sem` table (`flow.rs`): each opcode's
  dependences on symbolic registers, operand bytes and accesses, from the same lifter
  templates the core is generated from. A load depends on its address and the byte it reads,
  a store's byte on the value stored; `PHA`/`PLA` flow through the stack page, `JSR`/`RTS`/
  `RTI`/`BRK` through their frames;
- control: every output of an instruction also takes the conditions of the branches it is
  directly control dependent on (and its own opcode byte), and a location's store sites
  pass their controlling conditions on at the end of a call, so a store that did not happen
  still makes the location depend on why;
- at entry, a location written by no call is a constant and taints nothing; operand bytes
  are read at fetch, so a self-modified operand or opcode is state. `Remap` applies: a
  redirected read is of the location it reads from, a `ZERO` read is a constant and a
  redirected write writes nothing.

`components.Components`, read off a learner result by `components._components`, holds `persistent` (locations some call reads before writing and some call
writes, the stack page and I/O excluded by `exclude`; of the registers only X, Y and the
flags but B), `deps` (each location's end-of-call dependence), `closures` (each sink SCC of
`deps` over the persistent locations with its ancestors: autonomous by construction),
`sites` (`(pc, kind)` to the locations tainting a load's (`LOAD`) or store's (`STORE`)
address, where control goes from `pc` (`CONTROL`): a branch's condition and offset, a
jump's target, an `RTS`/`RTI` frame, an opcode byte, or the byte a data store at `pc` stores
(`VALUE`), as the stored location gets it), `feed` (the persistent locations in any load,
store or control site's taint with their ancestors) and `feeding` (the closures containing
one). A location's dependence on itself is left out of `deps`.

### Learning once per class

A call's class is its sequence of events as the learner's bus sees them: each instruction's PC
and opcode, each followed by its accesses in order, each with its kind (load, store, stack
pull or push, other read or write) and the location it reaches after `remap` (an address, a
`ZERO` read or a suppressed write). Two calls of one class are learned alike:

- everything a `Learner` computes for an instruction is a function of its opcode (the flow
  table), the locations its accesses reach, the taints those locations hold, the control
  dependence of its PC and the memory any call writes. A location's taint at a call's entry is
  its own (or nothing, for memory no call writes), and within the call it is set only by the
  call's own instructions, so by induction over the events every taint, site, condition and
  end-of-call value is the same;
- what is added to the learned state is unioned in (`deps`, sites, `stored`, `addressed`,
  `gated`, edges, exits, locations read first and written), so the second call adds nothing,
  except one thing that is not a function of the call: the implicit flows. A store site's
  controlling branches enter `deps` at the end of every call that ran the branch, from the
  first call that reached the store site on. A repeat therefore adds, for each implicit pair
  `(loc, branch)` learned since its class last ran and each branch the class ran, that
  branch's condition as the class's first call left it. The learner keeps those conditions per
  class and adds exactly these.

So a `Learner` fed a census (`NativeMPU.learn(..., census=...)`) taints each class's first
call, from its entry state (the registers and the memory any earlier call modified, kept by
the census with an undo log of first writes), and for each later call adds only the implicit
flows it would.
Class identity is exact: calls are hashed, and equal hashes compared event by event.

A read of memory no call writes taints nothing whatever its address (and in explicit mode is
the constant of its PC), and that memory is never persistent, so the learner coarsens the
census classes: it makes each such read alike (one read of a constant, by its kind), the
written memory being its own `written` and the census' own, and taints the first call of each
coarse class. A song read at an advancing pointer then learns as one class
(`Learner.classes` counts them).

The control dependence and written memory are of all the calls learned from, so a learner
over `n` calls is taken on to `m` only when calls `n` to `m` see no new edge, exit or written
address. Edges and accesses alone do not decide what a call teaches: a call can take only
edges and accesses seen before and still combine them into a path no call took, making a
new dependence (`z = y` only when bits 7 and 6 of a counter are both set, after every edge and access has
been seen). The class of that call is new, so it is
learned.

`NativeMPU.orbit(..., cells=locations)` hashes only those locations (addresses and
`REG + index`) for the state, e.g. `comps.feed`, where RAM holding stale scratch would not
repeat.

Each taint is an interned sorted set of locations, and every union of two is memoised by the
pair. A memo hit is one probe with an inline key; holding the sets as bitsets over a dense
index of the locations would still probe to intern each gathered set, after copying and
combining its words, so the sets stay as they are.
