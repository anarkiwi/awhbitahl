"""Facts of PSID files by one observation and the proof its model chooses (docs/planned.md).

python tools/planned_facts.py SID... [--ref DIR] [--out DIR] [--kinds] [--songs N] [--record]
python tools/planned_facts.py SID... --played CALLS [--songs N] [--out DIR]
python tools/planned_facts.py SID... --modes [--songs N]
python tools/planned_facts.py SID... --ref DIR --explain CALLS
"""

import argparse
import json
import pathlib
import pickle
import sys
import time

import numpy as np
from reference_facts import states_of, volatile

from awhbitahl import components as C
from awhbitahl import facts as F
from awhbitahl import planned as P
from awhbitahl import runfacts as R


def kinds(path, songs, limit):
    """Print the model of each of the first ``songs`` start states of ``path`` as it is when
    it chooses a proof, with the seconds the observation and the model took."""
    play, states = states_of(path)
    for k, state in enumerate(states[:songs]):
        t = time.perf_counter()
        seen, calls = P.Watched(state, play, volatile()), P.FIRST
        while True:
            out = P.model(seen.run(calls))
            if out.kind != "undecided" or calls >= limit:
                break
            calls = min(2 * calls, limit)
        took = time.perf_counter() - t
        print(f"{pathlib.Path(path).stem} song {k}: {took:.2f}s (observe {seen.seconds:.2f}s)")
        print("\n".join("  " + line for line in P.table(out)), flush=True)


def speed(path, calls):
    """Print the calls a second of the observation and of the stored-values pass alone."""
    play, states = states_of(path)
    t = time.perf_counter()
    P.observe(states[0], play, volatile(), calls)
    mine = time.perf_counter() - t
    mask = np.ones(0x10000, bool)
    t = time.perf_counter()
    F.stored_values(states[0], play, calls, mask)
    plain = time.perf_counter() - t
    name = pathlib.Path(path).stem
    print(f"{name}: observation {calls / mine:,.0f} calls/s, stored pass {calls / plain:,.0f}")


def played(path, calls, songs, out=None):
    """One line per song of ``path``: ``calls`` calls of it in length mode, their counts, and
    the calls a second of length mode and of plain play (the native orbit) of them."""
    name = pathlib.Path(path).stem
    play, states = states_of(path)
    for k, state in enumerate(states[:songs]):
        t = time.perf_counter()
        facts = R.certify([state], play, volatile(), calls=calls)
        mine = time.perf_counter() - t
        t = time.perf_counter()
        C.machine(state).orbit(play, 0, F.MAX_CYCLES, calls)
        plain = time.perf_counter() - t
        if out is not None:
            with open(pathlib.Path(out) / f"{name}-{k}-{calls}.pkl", "wb") as f:
                pickle.dump(facts, f)
        got = {
            "tune": name,
            "song": k,
            "calls": calls,
            "seconds": round(mine, 3),
            "calls_per_second": round(calls / mine),
            "plain_calls_per_second": round(calls / plain),
            **{f: len(getattr(facts, f)) for f in ("accesses", "edges", "cells", "fetches")},
        }
        print(json.dumps(got), flush=True)


def modes(path, songs):
    """One line per song of ``path`` proven by every byte repeating: forever mode against
    length mode at the calls to the repeat, field by field (docs/facts.md#length-mode)."""
    name = pathlib.Path(path).stem
    play, states = states_of(path)
    for k, state in enumerate(states[:songs]):
        forever = P.certify([state], play, volatile())
        rec = forever.certificates[0]
        got = {"tune": name, "song": k, "by": rec["exact"]["by"], "calls": rec["calls"]}
        if rec["exact"]["by"] == "determinism":
            length = R.certify([state], play, volatile(), calls=rec["calls"])
            diff = F.diff(length, forever)
            got["diff"] = {f: {h: len(v) for h, v in d.items()} for f, d in diff.items()} or "same"
        print(json.dumps(got), flush=True)


def explain(path, ref, calls):
    """One line of ``path``'s first song: each element its reference in ``ref`` and forever
    mode differ in, by kind, as playing ``calls`` calls makes it or not, the first few values
    play makes that the new facts leave open, and any the new facts give that play does not."""
    name = pathlib.Path(path).stem
    play, states = states_of(path)
    with open(pathlib.Path(ref) / f"{name}.pkl", "rb") as f:
        old = pickle.load(f)["facts"]
    new = P.certify(states[:1], play, volatile())
    made = F.elements(R.certify(states[:1], play, volatile(), calls=calls))
    got, wrong = {}, {}
    for kind, d in F.diff(old, new).items():
        for side, items in d.items():
            seen = [x in made[kind] for x in map(tuple, items)]
            got[f"{kind} {side}"] = {"played": sum(seen), "not played": len(seen) - sum(seen)}
            if side == "removed" and any(seen):
                wrong[kind] = [x for x, s in zip(items, seen) if s][:4]
    unmade = {k: [x for x in F.elements(new)[k] if x not in made[k]][:4] for k in ("cell", "fetch")}
    opened = sorted(set(old.cells) - set(new.cells))
    print(
        json.dumps(
            {
                "tune": name,
                "calls": calls,
                "diff": got,
                "old_values_now_open": wrong,
                "given_not_played": unmade,
                "cells_given_to_open": len(opened),
                "opened": opened,
                "why": new.certificates[0].get("open", {}),
            }
        ),
        flush=True,
    )


def row(path, ref, out, record=False):
    """One result line of ``path`` certified, compared with its reference in ``ref``."""
    name = pathlib.Path(path).stem
    play, states = states_of(path)
    t = time.perf_counter()
    try:
        facts = P.certify(states, play, volatile())
    except P.Unproven as e:
        return {
            "tune": name,
            "unproven": str(e)[:300],
            "seconds": round(time.perf_counter() - t, 2),
        }
    took = time.perf_counter() - t
    if out is not None:
        with open(pathlib.Path(out) / f"{name}.pkl", "wb") as f:
            pickle.dump(facts, f)
    recs = facts.certificates
    if record:
        keys = ("form", "kind", "closed", "calls", "model", "cost", "exact")
        print(json.dumps({k: recs[0][k] for k in keys}, indent=1, default=str))
    got = {
        "tune": name,
        "songs": len(recs),
        "kind": sorted({r["kind"] for r in recs}),
        "strategy": sorted({r["model"]["strategy"] for r in recs}),
        "calls": sum(r["cost"]["calls"] for r in recs),
        "situations": sum(r["cost"]["situations"] for r in recs),
        "exact": sorted({f"{r['exact']['claim']} by {r['exact']['by']}" for r in recs}),
        "seconds": round(took, 2),
        "stages": {
            k: round(sum(t.get(k, 0) for t in P.TIMINGS), 2)
            for k in ("observe", "model", "close", "exact", "facts")
        },
    }
    base = pathlib.Path(ref) / f"{name}.pkl" if ref else None
    if base is not None and base.exists():
        with open(base, "rb") as f:
            old = pickle.load(f)
        got["reference_seconds"] = round(old["seconds"], 1)
        if old["facts"] is None:
            got["diff"] = "reference unproven"
        else:
            diff = F.diff(old["facts"], facts)
            got["diff"] = {k: {h: len(v) for h, v in d.items()} for k, d in diff.items()} or "same"
            if diff:
                got["first"] = {k: {h: v[:4] for h, v in d.items()} for k, d in diff.items()}
    return got


def main(argv=None):
    """Print the kinds, or certify each PSID and compare."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sids", nargs="+")
    ap.add_argument("--ref", help="directory of tools/reference_facts.py pickles")
    ap.add_argument("--out", help="directory to pickle the facts in")
    ap.add_argument("--kinds", action="store_true", help="observe and model only")
    ap.add_argument("--limit", type=int, default=P.LIMIT, help="with --kinds, the most calls")
    ap.add_argument("--speed", type=int, help="time this many calls observed, and plainly")
    ap.add_argument("--record", action="store_true", help="print the first song's record")
    ap.add_argument("--played", type=int, help="length mode: the facts of this many calls")
    ap.add_argument("--modes", action="store_true", help="forever against length mode")
    ap.add_argument("--explain", type=int, help="with --ref, each difference against play")
    ap.add_argument("--songs", type=int, default=1, help="with --kinds, the songs modelled")
    args = ap.parse_args(argv)
    for path in args.sids:
        if args.explain:
            explain(path, args.ref, args.explain)
        elif args.modes:
            modes(path, args.songs)
        elif args.played:
            played(path, args.played, args.songs, args.out)
        elif args.speed:
            speed(path, args.speed)
        elif args.kinds:
            kinds(path, args.songs, args.limit)
        else:
            got = row(path, args.ref, args.out, args.record)
            print(json.dumps(got, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
