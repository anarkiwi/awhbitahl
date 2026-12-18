"""Hold the composed route to the joint and segment routes, state by state.

    python tools/compose_compare.py INPUT.pkl [--states 0,3] [--no-joint] [--json OUT]

Each input pickles ``{"states", "play", "volatile"}``; per state, orbits, accesses, edges and
each run-fact field of the composed route (``certificate.certify``'s ``composed_first``) beside
the others'.
"""

import argparse
import functools
import json
import pickle
import sys
import time

from tqdm import tqdm

from awhbitahl import certificate as V
from awhbitahl import runfacts as R

FIELDS = ("accesses", "slots", "bases", "cells", "fetches")


def certified(state, play, volatile, composed):
    """``(certificate, facts, seconds)`` of ``state`` by the composed route or the others."""
    plain = V.certify
    V.certify = functools.partial(plain, composed_first=composed)
    try:
        t = time.perf_counter()
        exclude = R._exclude(volatile)  # pylint: disable=protected-access
        cert = V.certify(state, play, R.LIMIT, max_cycles=R.MAX_CYCLES, exclude=exclude)
        took = time.perf_counter() - t
        facts = R.certify([state], play, volatile) if not isinstance(cert, V.Open) else None
        return cert, facts, took
    finally:
        V.certify = plain


def compared(mine, theirs):
    """``{field: "equal" | "wider" | "narrower" | "other"}`` of run facts ``mine`` against
    ``theirs``."""
    out = {}
    for name in (*FIELDS, "scratch"):
        a, b = getattr(mine, name), getattr(theirs, name)
        if a == b:
            out[name] = "equal"
        elif isinstance(a, frozenset):
            out[name] = "narrower" if a <= b else "other"
        elif set(b) <= set(a) and all(set(b[k]) <= set(a[k]) for k in b):
            out[name] = "wider"
        else:
            out[name] = "other"
    return out


def one(state, play, volatile, joint):
    """The comparison record of one state."""
    cert, facts, took = certified(state, play, volatile, True)
    rec = {"route": type(cert).__name__, "seconds": round(took, 2)}
    if isinstance(cert, V.Composed):
        rec.update(orbit=[cert.preperiod, cert.period], groups=cert.groups, orbits=cert.orbits)
    else:
        rec["why"] = getattr(cert, "segments", "")
    if not joint:
        return rec
    other, theirs, took = certified(state, play, volatile, False)
    rec["joint"] = {"route": type(other).__name__, "seconds": round(took, 2)}
    if isinstance(other, V.Open):
        return rec
    rec["joint"]["orbit"] = [other.preperiod, other.period]
    rec["same"] = {"accesses": cert.accesses == other.accesses, "edges": cert.edges == other.edges}
    if facts is not None and theirs is not None:
        rec["facts"] = compared(facts, theirs)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input")
    ap.add_argument("--states", default=None, help="comma-separated state indices")
    ap.add_argument("--no-joint", action="store_true", help="the composed route alone")
    ap.add_argument("--json", default=None, help="write the records here")
    args = ap.parse_args(argv)
    with open(args.input, "rb") as f:
        doc = pickle.load(f)
    states = [bytes(s) for s in doc["states"]]
    which = range(len(states)) if args.states is None else map(int, args.states.split(","))
    out = {}
    for i in tqdm(list(which), desc="states", unit="state"):
        out[i] = one(states[i], doc["play"], doc["volatile"], not args.no_joint)
        print(i, json.dumps(out[i]), flush=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
