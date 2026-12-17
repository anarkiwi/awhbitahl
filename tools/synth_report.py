"""Synthesize facts for saved song sets and report each frontier side's outcome.

Each input is a pickle of ``{"play", "volatile", "states", "facts"}``: ``states`` a list of
``(label, memory, stored)`` and ``facts`` the song set's certified facts as a tuple; with
``"objects"``, ``"dispatch"`` and ``"tables"``, darc-cyty's synth bounds (``synth_bounds``).
``--no-objects`` ignores them.

    python tools/synth_report.py out/curated/*.pkl --json out/curated/report.json
"""

import argparse
import json
import pathlib
import pickle
import sys
import time

from cloudchaymber import frontier as FR
from tqdm import tqdm

from awhbitahl import synth
from awhbitahl.facts import Facts
from awhbitahl.provenance import State


def load(path):
    """``(states, play, volatile, facts, bounds)`` of a saved song set, ``bounds`` synth's
    ``objects``, ``dispatch`` and ``tables``."""
    rec = pickle.loads(pathlib.Path(path).read_bytes())
    states = [State(label, memory, (), tuple(stored)) for label, memory, stored in rec["states"]]
    bounds = {k: tuple(rec.get(k, ())) for k in ("objects", "dispatch", "tables")}
    return states, rec["play"], tuple(rec["volatile"]), Facts(*rec["facts"]), bounds


def measure(path, objects=True):
    """The report of one saved song set, with its frontier before and after and the time;
    ``objects`` passes its synth bounds to synth."""
    states, play, volatile, facts, bounds = load(path)
    image = bytes(states[0].memory)
    dispatch = bounds["dispatch"]
    t = time.monotonic()
    got = synth.synth(states, play, volatile, facts, **(bounds if objects else {}))
    took = time.monotonic() - t
    joined = synth.join(facts, got)
    out = synth.report(got)
    out["name"] = pathlib.Path(path).stem
    targets = {d["pc"]: d["targets"] for d in dispatch} if objects else None
    out["before"] = len(FR.frontier(image, facts.executed, facts.edges, facts.fetches, targets))
    out["after"] = len(FR.frontier(image, joined.executed, joined.edges, joined.fetches, targets))
    out["seconds"] = round(took, 2)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pickles", nargs="+")
    p.add_argument("--json", help="write every report here")
    p.add_argument(
        "--no-objects", action="store_true", help="pass synth none of the song set's bounds"
    )
    args = p.parse_args(argv)
    reports = []
    for path in tqdm(args.pickles, desc="song sets", unit="set"):
        r = measure(path, not args.no_objects)
        reports.append(r)
        c = r["counts"]
        print(
            f"{r['name']}: frontier {r['before']} -> {r['after']}, closed {c['closed']}, "
            f"unreachable {c['unreachable']}, unread {c['unread']}, open {c['open']}, "
            f"rounds {r['rounds']}, {r['seconds']} s",
            flush=True,
        )
        print("  phases: " + ", ".join(f"{k} {v:.2f} s" for k, v in r["time"].items()), flush=True)
        for s in r["sides"]:
            took = sum(s["time"].values())
            print(
                f"  {s['branch']}->{s['target']} {s['outcome']} ({took:.2f} s): {s['why']}",
                flush=True,
            )
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(reports, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
