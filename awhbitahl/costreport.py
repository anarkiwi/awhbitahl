"""The cost record of each start state's certification, printed (docs/cost.md)."""

import argparse
import json
import pickle
import sys

from awhbitahl import runfacts
from awhbitahl.facts import Facts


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
            got = runfacts.certify(states, got["play"], [tuple(v) for v in got["volatile"]])
        if not isinstance(got, Facts):
            raise ValueError(f"not a Facts or a song set: {type(got).__name__}")
        missing = [i for i, r in enumerate(got.certificates) if "cost" not in r]
        if missing:
            raise ValueError(f"records {missing} keep no cost")
    except (OSError, pickle.UnpicklingError, KeyError, ValueError, runfacts.Unproven) as e:
        print(f"facts_cost: {e}", file=sys.stderr)
        return 2
    for i, rec in enumerate(got.certificates):
        mine = {"record": i, "entry": rec.get("entry"), **rec["cost"]}
        if args.json:
            print(json.dumps(mine))
            continue
        routes = ", ".join(f"{a['route']} {a['outcome']}" for a in mine["attempts"])
        print(
            f"record {i}: {routes}; {len(mine['passes'])} passes, {mine['calls']} calls "
            f"({mine['repeated']['calls']} repeated), {mine['compositions']} compositions, "
            f"{mine['situations']} situations ({mine['discarded']['situations']} discarded)"
        )
    return 0
