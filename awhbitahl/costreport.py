"""The cost record of each start state's certification, printed (docs/cost.md)."""

import argparse
import json
import pickle
import sys

from awhbitahl import planned
from awhbitahl.facts import Facts, Unproven

#: The counts a record's ``cost`` holds.
COUNTS = ("calls", "situations", "classes", "passes", "discarded", "hints", "refined")


def _line(i, rec):
    """One line of record ``i``'s kind, proof and counts."""
    got = rec["cost"]
    shut = ", a unit closed" if rec.get("closed") else ""
    refined = ", ".join(f"{k} {v}" for k, v in sorted(got["refined"].items())) or "none"
    return (
        f"record {i}: {rec.get('kind')}{shut}, exact by {rec.get('exact', {}).get('by')}; "
        f"{len(got['passes'])} passes, {got['calls']} calls, {got['classes']} classes, "
        f"{got['situations']} situations ({got['discarded']['situations']} discarded), "
        f"refined {refined}, {got['hints']['rejected']} hints rejected"
    )


def main(argv=None):
    """``facts_cost IN.pkl [--json]``: each start state's cost record of a pickled
    :class:`~awhbitahl.facts.Facts`, or of a saved song set certified now (docs/cost.md)."""
    ap = argparse.ArgumentParser(prog="facts_cost", description=main.__doc__.splitlines()[0])
    ap.add_argument("facts", help='a pickled Facts, or a song set {"play", "volatile", "states"}')
    ap.add_argument("--json", action="store_true", help="one JSON record per state per line")
    args = ap.parse_args(argv)
    try:
        with open(args.facts, "rb") as f:
            got = pickle.load(f)
        if isinstance(got, dict):
            states = [bytes(s[1] if isinstance(s, tuple) else s) for s in got["states"]]
            got = planned.certify(states, got["play"], [tuple(v) for v in got["volatile"]])
        if not isinstance(got, Facts):
            raise ValueError(f"not a Facts or a song set: {type(got).__name__}")
        missing = [
            i for i, r in enumerate(got.certificates) if not set(COUNTS) <= set(r.get("cost", ()))
        ]
        if missing:
            raise ValueError(f"records {missing} keep no cost counts")
    except (OSError, pickle.UnpicklingError, KeyError, ValueError, Unproven) as e:
        print(f"facts_cost: {e}", file=sys.stderr)
        return 2
    for i, rec in enumerate(got.certificates):
        if args.json:
            mine = {"record": i, "entry": rec.get("entry"), "kind": rec.get("kind")}
            print(json.dumps({**mine, **rec["cost"]}))
        else:
            print(_line(i, rec))
    return 0
