"""Time the taint learner on saved states and compare what it learns across builds.

``learn_bench.py STATES.pkl... [--calls N] [--certify] [--dump DIR] [--against DIR]``: each
first state's calls learned from as ``components.learn`` and ``explicit`` do, one JSON line per
input with the seconds and, against a dump, whether each ``Learner.learned()`` is equal. With
``--certify``, also the seconds of ``runfacts.certify`` of every state (``volatile`` spans),
its facts dumped and compared as the learned results are; ``--stages``, the seconds of its
certify, verify and valued stages of the first state alone.
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

from tqdm import tqdm

from awhbitahl import certificate as V
from awhbitahl import components as C
from awhbitahl import runfacts

#: The learners timed: by data and control, and explicit.
MODES = (("learn", False), ("explicit", True))


def learned(doc, calls):
    """``({mode: Learner.learned()}, {mode: seconds}, census seconds)`` of ``doc``'s first state."""
    state, pc = C.machine(doc["states"][0]), doc["play"]
    kw = {"acc": 0, "max_cycles": C.MAX_CYCLES, "remap": None}
    t = time.perf_counter()
    cen = C.census(state, pc, calls, **kw)
    census_s = time.perf_counter() - t
    got, seconds = {}, {}
    for mode, explicit in MODES:
        t = time.perf_counter()
        got[mode] = C._learn_on(state, pc, cen, calls, explicit, kw).learner.learned()
        seconds[mode] = round(time.perf_counter() - t, 4)
    return got, seconds, round(census_s, 4)


def certified(doc):
    """``(seconds, facts)`` of ``runfacts.certify`` of ``doc``'s states and play."""
    t = time.perf_counter()
    got = runfacts.certify(doc["states"], doc["play"], doc.get("volatile", ()))
    return round(time.perf_counter() - t, 4), got


def stages(doc):
    """``{stage: seconds}`` of ``runfacts.certify``'s stages on ``doc``'s first state."""
    state, pc, volatile = bytes(doc["states"][0]), doc["play"], doc.get("volatile", ())
    out, t = {}, time.perf_counter()
    exclude = runfacts._exclude(volatile)  # pylint: disable=protected-access
    cert = V.certify(state, pc, runfacts.LIMIT, max_cycles=runfacts.MAX_CYCLES, exclude=exclude)
    out["certify"], t = round(time.perf_counter() - t, 3), time.perf_counter()
    if isinstance(cert, V.Open):
        return {**out, "route": "Open"}
    V.verify(state, cert, taint=runfacts.TAINT)
    out["verify"], t = round(time.perf_counter() - t, 3), time.perf_counter()
    acc = {}
    for (q, kind), at in cert.accesses.items():
        key = (q, kind == C.STORE)
        acc[key] = acc.get(key, frozenset()) | frozenset(at)
    runfacts.valued(state, pc, cert, acc, volatile)
    out["valued"] = round(time.perf_counter() - t, 3)
    return {**out, "route": type(cert).__name__}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--calls", type=int, default=1 << 18)
    ap.add_argument("--certify", action="store_true", help="also time runfacts.certify")
    ap.add_argument("--stages", action="store_true", help="also time its stages")
    ap.add_argument("--dump", type=Path, help="a folder to save each input's learned results in")
    ap.add_argument("--against", type=Path, help="a folder of results --dump saved")
    args = ap.parse_args(argv)
    bad = 0
    for path in tqdm(args.inputs, desc="inputs", unit="input"):
        doc = pickle.loads(path.read_bytes())
        got, seconds, census_s = learned(doc, args.calls)
        rec = {"input": path.stem, "calls": args.calls, "census_s": census_s, **seconds}
        if args.certify:
            rec["certify_s"], got["facts"] = certified(doc)
            rec["accesses"] = len(got["facts"].accesses)
        if args.stages:
            rec["stages"] = stages(doc)
        name = f"{path.stem}-{args.calls}.pkl"
        if args.dump:
            args.dump.mkdir(parents=True, exist_ok=True)
            (args.dump / name).write_bytes(pickle.dumps(got))
        if args.against:
            want = pickle.loads((args.against / name).read_bytes())
            rec["equal"] = {mode: got[mode] == want[mode] for mode in got if mode in want}
            bad += not all(rec["equal"].values())
        print(json.dumps(rec), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
