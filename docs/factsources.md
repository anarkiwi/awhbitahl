# Fact sources

`awhbitahl.factsources` answers, for certified facts and optionally a synth result, which
origins give a fact and what one origin alone gives. It reads what the records and runs keep
and runs no call.

```python
from awhbitahl import factsources

src = factsources.Sources(got)          # a song set's Facts, or a synth.Synthesized
src.where("access", lambda k: k[0] == pc)   # records of the elements a predicate accepts
src.sole("r3")                          # what run 3 alone gives (only=False: all it gives)
src.side(branch, target)                # a synth side: outcome, why and its runs
src.varied(addr)                        # the stores naming addr and the runs changing it
```

## Elements and origins

An element is one item of a `Facts` field, keyed by kind:

| kind | key | field |
|---|---|---|
| `executed` | `(pc,)` | `executed` |
| `edge` | `(pc, to)` | `edges` |
| `access` | `(pc, store, addr)` | `accesses` |
| `slot` | `(pc, store, i, addr)` | `slots` |
| `base` | `(pc, store, i, base, y)` | `bases` |
| `cell` | `(addr, value)` | `cells` |
| `fetch` | `(addr, value)` | `fetches` |
| `scratch` | `(addr,)` | `scratch` |
| `bank_pc` | `(pc, bank)` | `banks` |
| `bank_fetch` | `(addr, bank, value)` | `bank_fetches` |
| `bank_access` | `(pc, store, bank, addr)` | `bank_accesses` |
| `bank_value` | `(pc, store, bank, i, addr, value)` | `bank_values` |
| `bank_base` | `(pc, store, bank, i, addr, base, y)` | `bank_bases` |

An origin is `sN`, start state `N` of the song facts (an index of `Facts.states`), or `rN`,
run `N` of `Synthesized.runs`. A state's elements come from its record's `own` and the
per-state fields ([records](facts.md#records)); a run's from `Run.facts`, the facts of its
certified call. Facts whose records keep no `own` raise `Unsourced`.

A song state gives a byte's cell value either by binding it or, where it never stores the
byte, by holding it; either way the record's `own.cells` names the value. A scratch byte
comes from each state that stores it before loading it on every call.

## Records

One JSON record per element:

```json
{"kind": "access",
 "element": {"pc": 4126, "store": false, "addr": 4206, "value": null, "to": null,
             "i": null, "base": null, "y": null},
 "origins": [
   {"origin": "song", "state": "0",
    "entries": [{"entry": 4096, "route": "composed", "kind": "units linked", "closed": true,
                 "calls": 4096, "exact": "exact", "by": "congruence"}]},
   {"origin": "synthetic", "run": 0, "side": [4120, 4122], "source": "0", "call": 0,
    "round": 1, "regs": [0, 0, 48], "exact": "exact",
    "changed": [{"loc": 4202, "mask": 1, "value": 1, "kind": "song data",
                 "stores": [{"pc": null, "origin": "none"}]}]}],
 "joined": true,
 "left_out": null,
 "exact": "exact"}
```

- `entries`: per entry certified from the state, its route (`form` of the record), its `kind`
  ([planned](planned.md#decision-table): `whole state repeats`, `needed state repeats`, `units apart, each repeating`
  or `units linked`), whether a unit is closed, its calls, its claim (`exact.claim` of the
  record) and what makes it exact (`exact.by`: `determinism`, `taint`, `congruence`,
  `sandwich`, ...). A record without `exact` claims `exact` unless a unit is closed.
- `changed[].kind`: the domain's kind of the byte when the run was accepted (`stored`,
  `init-only`, `song data` or `fixed`); `stores`, the stores naming it, each `song`
  (certified) or `synthetic`, or one `none` where no store names it.
- `joined`: whether the facts answered for hold the element: the song facts, or of a synth
  result the joined facts (`synth.join`).
- `left_out`: `"unproven store"` for a store only synthetic runs make, which the join drops.
- `exact`: the strongest claim among its origins.

A side's record is `{"kind": "side", "element": {"side": [b, t]}, "outcome", "why", "runs"}`;
`varied`'s is `{"kind": "varied", "element": {"addr"}, "stores", "runs"}`, a synthetic store
marked `unproven` where the join leaves it out, each run with the change it made there.

## `tools/facts_where.py`

```
tools/facts_where.py IN.pkl QUERY [--json]
```

`IN.pkl` is a pickled `Facts` or `Synthesized`. `QUERY` is one of:

| query | answers |
|---|---|
| `--pc PC` | `executed` at `PC`, edges from or to it, its accesses, slots and bases |
| `--access PC:ADDR[:load\|store]` | the access (both kinds where not given) |
| `--edge A:B` | the edge |
| `--cell ADDR[:VALUE]` | the byte's cell, mapped operand and fetch values (all where `VALUE` is not given); where it has none, each state that leaves it open and why |
| `--base PC:BASE:Y` | flat and mapped indexed bases |
| `--side BRANCH:TARGET` | the side |
| `--varied ADDR` | the stores and runs that make `ADDR` variable |
| `--origin ID [--sole]` | what origin `ID` gives; with `--sole`, what no other origin gives |

Numbers are decimal, `0x` or `$` hex. `--json` prints one record per line, otherwise one line
each for reading. The exit code is 0 where the query is answered, matches or not, and 2 with
a one-line reason on standard error where the input or query is not.

## `tools/facts_diff.py`

```
tools/facts_diff.py A.pkl B.pkl [--fields KIND,...] [--json] [--check]
```

`awhbitahl.facts.diff(a, b)` gives, per kind, the element keys `b` holds and `a` does not
(`added`) and the reverse (`removed`); `factsdiff.compare(a, b)` gives each as the record
above, its origins from the side that holds it where that side keeps them, else as
`{"kind", "element"}`, and `sides`, the synth sides whose outcome differs
(`{"side", "from", "to"}`, null where a result lacks the side). Each pickle is a `Facts` or a
`Synthesized`, compared by the facts a lifter takes: a synth result's joined facts.

`--fields` takes any of the kinds and `side`. `--json` prints the comparison as one document;
otherwise one line per change, `+` added or `-` removed, under its pc (its address where it has
none), with its origins, or `same`. The exit code is 0, 1 with `--check` where anything
differs, and 2 with a one-line reason where the input is not read.

`bank_jump` records keep the instruction PC, active mapping, indirect JMP
pointer and target in one element. The pointer is its low-byte address.
Use `--pc` to inspect its song or synthetic origins.
