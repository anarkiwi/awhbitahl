"""Synthesize facts for saved song sets and report each frontier side's outcome.

Each input is a pickle of ``{"play", "volatile", "states", "facts"}``: ``states`` a list of
``(label, memory, stored)`` and ``facts`` the song set's certified facts as a tuple.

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

from awhbitahl import runfacts, synth
from awhbitahl.provenance import State


def load(path):
    """``(states, play, volatile, facts)`` of a saved song set."""
    rec = pickle.loads(pathlib.Path(path).read_bytes())
    states = [State(label, memory, (), tuple(stored)) for label, memory, stored in rec["states"]]
    return states, rec["play"], tuple(rec["volatile"]), runfacts.Certified(*rec["facts"])


def measure(path):
    """The report of one saved song set, with its frontier before and after and the time."""
    states, play, volatile, facts = load(path)
    image = bytes(states[0].memory)
    t = time.monotonic()
    got = synth.synth(states, play, volatile, facts)
    took = time.monotonic() - t
    executed = facts.executed | got.facts.executed
    edges = facts.edges | got.facts.edges
    fetches = {**facts.fetches, **got.facts.fetches}
    out = synth.report(got)
    out["name"] = pathlib.Path(path).stem
    out["before"] = len(FR.frontier(image, facts.executed, facts.edges, facts.fetches))
    out["after"] = len(FR.frontier(image, executed, edges, fetches))
    out["seconds"] = round(took, 2)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pickles", nargs="+")
    p.add_argument("--json", help="write every report here")
    args = p.parse_args(argv)
    reports = []
    for path in tqdm(args.pickles, desc="song sets", unit="set"):
        r = measure(path)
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
