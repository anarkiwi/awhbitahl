# Cost records

Each state's record in a `runfacts.certify` result holds `cost`, the counts of the work its
certification did. They are deterministic: equal across runs of one build, whatever the host's
load, so tests assert them and budgets hold them. Seconds are not recorded here.

```json
{"calls": 65536, "situations": 509804,
 "passes": [{"by": "observation", "calls": 65536}],
 "discarded": {"situations": 0}, "hints": {"rejected": 0}, "refined": {}}
```

| field | counts |
|---|---|
| `calls` | calls the observation ran |
| `situations` | situations run by the closures kept |
| `classes` | classes of segment runs the observation met |
| `passes` | the one pass over the calls: `observation` in forever mode, `observe` in length mode |
| `discarded.situations` | situations run by closures not kept: a unit closed again after a refinement |
| `hints.rejected` | times the observation stopped at an entry whose state hashed as an earlier one's and the model did not decide there |
| `refined` | per refinement (`core`, `link values`) the closures that took it |

Length mode records hold `calls`, `situations` (0) and `passes` only.

## `tools/facts_cost.py`

```
tools/facts_cost.py IN.pkl [--json]
```

`IN.pkl` is a pickled `Facts` (its records' `cost`) or a saved song set `{"play", "volatile",
"states"}` (each state its memory or `(label, memory, stored)`), certified when read. `--json`
prints one record per line, `{"record", "entry", ...cost}`; without it, one line each. The exit
code is 0 where every record has its cost, else 2 with a one-line reason on standard error.
