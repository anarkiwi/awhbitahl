# Cost records

Each state's record in a `runfacts.certify` result holds `cost`, the counts of the work its
certification did. They are deterministic: equal across runs of one build, whatever the host's
load, so tests assert them and budgets hold them. Seconds are not recorded here.

```json
{"attempts": [{"route": "composition", "order": 1, "outcome": "proved", "used": true,
               "calls": 4096, "situations": 66590}],
 "passes": [{"by": "census", "calls": 4096}, {"by": "orbit", "calls": 1048576}],
 "compositions": 2,
 "calls": 3162125,
 "situations": 132914,
 "repeated": {"calls": 2113549, "situations": 66324},
 "discarded": {"attempts": 0, "situations": 802},
 "restored": 0,
 "stages": {"certify": {"calls": 12288, "situations": 66590},
            "verify": {"calls": 2101248, "situations": 66324},
            "values": {"calls": 1048589, "situations": 0}}}
```

| field | counts |
|---|---|
| `attempts` | each route `certificate.certify` tried, in order: `segments`, `cover point` or `composition`; `outcome` `proved`, `refused: <why>` or `abandoned`; `used` where its certificate is the one returned; the calls and situations run while it was tried |
| `passes` | each machine run from the start state: the native method that first ran it and the calls it ran in all, every later chunk on the same machine counted in the same pass; a pass run on by another method holds `parts`, `[method, calls]` of each in turn |
| `compositions` | native compositions (`compose_units`) run |
| `calls` | calls run over all passes |
| `situations` | situations run over all compositions, every closure tried counted |
| `repeated.calls` | calls run again from the start state: all passes' calls but the longest pass's |
| `repeated.situations` | situations of compositions but the largest |
| `discarded.attempts` | routes that proved a certificate not used |
| `discarded.situations` | situations run by closures tried and not kept: a race's other choices, a closure run again keyed on congruence |
| `restored` | calls run from a call class's first call (`MPU.restore`), not from the start state |
| `stages` | calls and situations per stage: `certify` (the routes), `verify` (the replay and the sandwich's accesses half) and `values` (the value facts and the sandwich's value half) |

The counts are taken at one place each: passes and restores in `native.MPU`'s call-running
methods, compositions in `compose._units_composed`, routes in `certificate._joint`. `cost`'s
hooks count only inside `cost.recording()`; elsewhere they do nothing. `costreport.main` is the CLI.

## `tools/facts_cost.py`

```
tools/facts_cost.py IN.pkl [--json]
```

`IN.pkl` is a pickled `Facts` (its records' `cost`) or a saved song set `{"play", "volatile",
"states"}` (each state its memory or `(label, memory, stored)`), certified when read. `--json`
prints one record per line, `{"record", "entry", ...cost}`; without it, one line each. The exit
code is 0 where every record has its cost, else 2 with a one-line reason on standard error.
