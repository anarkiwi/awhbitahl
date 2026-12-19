# Names removed in 0.8.0 and 0.8.1

0.8.0 certifies by the planned pipeline alone ([planned.md](planned.md)). It removes the
`facts.certify` keywords below. The earlier routes ship in 0.8.0 unused by any certify or synth
route, and 0.8.1 removes them with the names below.

## Removed in 0.8.0

| name | where it was | replacement |
|---|---|---|
| `machine=` | `facts.certify` | none: no certify route takes a machine; `MPU.orbit(..., machine=)` and `provenance.starts(..., machine=)` still do |
| `entry=` | `facts.certify` | certify the entry of an `entry.stub` put in each state by `entry.entered` ([facts.md](facts.md#entry-registers)) |
| `inputs=` | `facts.certify` | none: a call that loads a volatile byte is `Unproven` |
| `memo_limit=` | `facts.certify` | none: the observation runs until its model chooses a proof, up to `limit` calls |
| `workers=` | `facts.certify` | none: the states are certified one after another |
| `max_cycles=` | `facts.certify` | none: every call is bounded by the one `MAX_CYCLES` |

## Removed in 0.8.1

The earlier routes, held by `facts.routed` and `runfacts.routed` in 0.8.0 with the keywords
above, are removed with their tests and comparison tools.

Modules removed whole: `awhbitahl.certificate`, `awhbitahl.segments`, `awhbitahl.memo`,
`awhbitahl.kept`, `awhbitahl.inputs`, `awhbitahl.orbit`, `awhbitahl.counters`,
`awhbitahl.taints`, `awhbitahl.reference` and `awhbitahl.threads`.

| name | where it was | replacement |
|---|---|---|
| `certify`, `verify`, `closure`, `by_segments`, `by_composition`, `from_dict` | `awhbitahl.certificate` | `runfacts.certify(states, pc, volatile)`; its records' `form`, `kind` and `exact` say which proof held |
| `Certificate`, `Segmented`, `Composed`, `Open`, `Verdict`, `Closure`, `Segmenting` | `awhbitahl.certificate` | none: a state with no proof raises `facts.Unproven` |
| `state_digest`, `remap_digest` | `awhbitahl.certificate` | none: the observation hashes the state natively |
| `REGISTERS`, `CARRIED`, `TAINTS`, `COMPOSED_FIRST` | `awhbitahl.certificate` | none: no route to configure |
| `cut` | `awhbitahl.segments` | `runfacts.certify([state], pc, (), calls=N).accesses` |
| `Trace`, `Parts`, `Found`, `Refused`, `Spent`, `classify`, `examine`, `candidates`, `propose`, `linked`, `never_repeats`, `registers_fed`, `BASE`, `MAX_SEGMENTS`, `LINKED_FORKS` | `awhbitahl.segments` | none: the observation chooses the cut (`planned.Model.cut`) |
| `orbit` | `awhbitahl.memo` | `native.mpu_of(image).orbit(pc, acc, max_cycles, limit, ...)`: the same `(end, states, accesses, edges)`, without `stats` |
| `state_cells` | `awhbitahl.memo` | `keep` and `volatile` of `MPU.orbit` |
| `calls_seen`, `GRAINS`, `AUTO`, `QUICK` | `awhbitahl.memo` | none |
| `Unit`, `Machine`, `Cycle`, `Events`, `gates`, `units`, `follow`, `python`, `native`, `kept_orbit`, `CHAIN`, `RUNS` | `awhbitahl.kept` | none: units are `planned.Unit` of the model |
| `Dependent`, `Reads`, `check`, `dependent`, `verified`, `addresses`, `split`, `load_keys`, `loads_of`, `tainted`, `returned` | `awhbitahl.inputs` | none: a call that loads a volatile byte is `Unproven` |
| `orbit`, `walk` | `awhbitahl.orbit` | `native.mpu_of(image).orbit(pc, 0, max_cycles, limit, volatile=..., remap=...)` |
| `sources` | `awhbitahl.orbit` | none: a remap is passed to `MPU.orbit` as it is |
| `Counter`, `loose`, `recognise`, `progression`, `UNREAD`, `READ`, `COMPARED`, `INDEX` | `awhbitahl.counters` | none |
| `Learned`, `taint_calls`, `taint_classes`, `classes_of`, `agrees`, `LEARNED`, `TAINT`, `TAINTS` | `awhbitahl.taints` | none: needs are learned per class by `Observation.learn` |
| `Composition`, `compose`, `closed`, `check`, `cut_of`, `noted`, `regs16`, `LOOK`, `LEARN`, `ROUNDS`, `PREFIX`, `SAMPLES`, `SANDWICH` | `awhbitahl.compose` | `runfacts.certify`: units linked are closed by `planned.prove` |
| `census`, `Cycles`, `Flows`, `control`, `cover`, `cover_calls`, `cycles`, `explicit`, `learn`, `starts`, `trajectory`, `widen` | `awhbitahl.components` | none: the model reads the observation's columns and classes |
| `masked` | `awhbitahl.components` | none: `planned` masks the observation's columns itself |
| `routed`, `certificate`, `closure`, `Closed`, `flowed`, `Flowed`, `census`, `each`, `Segmenting`, `Dependent`, `QUICK`, `MEMO_LIMIT`, `TAINT` | `awhbitahl.facts` | `runfacts.certify` |
| `Passes`, `slots`, `slot_values`, `cell_values`, `data_values`, `stored_values`, `valued`, `fetches`, `scratch`, `loaded_first`, `classes` | `awhbitahl.facts` | none: the observation notes slots, fetches, stored values and early loads in its one pass |
| `accesses`, `exact_of`, `cell_sets`, `slot_sets`, `scratch_set`, `entry_sets`, `widened`, `REGISTERS`, `SLOTS` | `awhbitahl.facts` | none: the records of `runfacts.certify` hold them |
| `routed`, `composed`, `valued`, `composed_valued`, `stored` | `awhbitahl.runfacts` | `runfacts.certify` |
| `reference_orbit` | `awhbitahl.reference` | none: the device proofs went with `facts.routed`'s `machine=` |
| `_beside` | `awhbitahl.threads` | none: the states are certified one after another |
| `kept`, `memo`, `segments`, `inputs` | `crates/awhbitahl-core/src` | `planned.rs` (`Observation`); `census`, `flow`, `orbit` and `period`, which it, the taint and `MPU.orbit` run on, stay |
| `compose`, `compose_every`, `learn_calls`, `learn_situations`, `verify_transitions`, `Composed`, `Followed`, `Link`, `Program`, `SegSpec`, `UnitSpec`, `Situation`, `Transition`, `FOLD_FIRST` | `crates/awhbitahl-core/src/compose.rs` | `planned.rs`: the segment runner stays |
| `Inputs`, `follow_units`, `compose_units`, `verify_transitions`, `learn_units`, `BASE`, `MAX_SEGMENTS`, `MAX_FORKS`, `Core.memo_orbit`, `Core.cut_calls`, `Core.check_inputs`, `Core.learn_classes`, `Core.fetch_calls` | `awhbitahl._native` | none |
| `Inputs`, `follow_units`, `BASE`, `MAX_SEGMENTS`, `MAX_FORKS`, `MPU.fetch_calls`, `MPU.learn_classes` | `awhbitahl.native` | none |

`compose.needs`, `compose.tables`, `components.machine`, `components.location`,
`components.Calls`, `components.STACK`, `facts.exclude`, `facts.footprint`, `facts.MAX_CYCLES`, `facts.LIMIT`,
`runfacts.certify` and `native.mpu_of(...).orbit` stay.

## Used by consumers

gravity-inversion `tools/` imports: `certificate.certify`, `verify`, `Open` and `REGISTERS`;
`components.Calls`, `trajectory`, `explicit`, `control`, `cycles` and `cover`;
`facts.certificate` and `facts.Dependent`; `memo.orbit` and `memo.state_cells`; `orbit.walk` and
`orbit.sources`. Its worktrees' tools also import `segments.cut`, `memo.calls_seen`,
`components.learn` and `components.masked`. None passes a removed `facts.certify` keyword.
deity-informant imports none of these names.
