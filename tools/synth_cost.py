"""What synth's search costs per side on saved song sets, and whether two results agree.

python tools/synth_cost.py SAVED.pkl... [--out DIR] [--against DIR] [--json]: the calls synth
runs, then each frontier side's outcome, tries and seconds per phase, costliest first. ``--out``
pickles each result; ``--against`` names each part differing from a pickled one (exit code 1).
"""

import argparse
import collections
import dataclasses
import json
import pathlib
import pickle
import sys
import time

from synth_report import load
from tqdm import tqdm

from awhbitahl import synth

#: The functions of :mod:`awhbitahl.synth` that each run a call, as ``(name, label)``.
CALLS = (
    ("_run", "plays"),
    ("_based", "based"),
    ("certify_call", "certified"),
)
#: The counts of the native engine of synth's search, as ``(attribute, label)``.
ENGINE = (("ways", "ways"), ("learned", "taints"))
#: The counts of a side's ``tried`` shown, in column order.
TRIED = ("situations", "keys", "candidates", "certified", "selectors", "arguments", "repeats")


def counted(counts):
    """Wrap each of :data:`CALLS` this build of synth has to count its calls in ``counts``;
    the originals to restore."""
    real = {}
    for name, label in CALLS:
        if not hasattr(synth, name):
            continue
        real[name] = getattr(synth, name)

        def call(*args, _real=real[name], _label=label, **kwargs):
            counts[_label] += 1
            return _real(*args, **kwargs)

        setattr(synth, name, call)
    return real


def measure(path):
    """``(result, cost)`` of synth on saved set ``path``: ``cost`` its seconds and the calls
    it ran, by :data:`CALLS` and :data:`ENGINE` label."""
    states, play, volatile, facts, bounds = load(path)
    counts = collections.Counter()
    real, engines = counted(counts), []
    real["Engine"] = synth.Engine
    synth.Engine = lambda *a: engines.append(real["Engine"](*a)) or engines[-1]
    start = time.perf_counter()
    try:
        got = synth.synth(states, play, volatile, facts, quiet=True, **bounds)
    finally:
        for name, fn in real.items():
            setattr(synth, name, fn)
    cost = {"seconds": round(time.perf_counter() - start, 2)}
    cost.update((label, counts[label]) for _, label in CALLS)
    cost.update((label, sum(getattr(e, name) for e in engines)) for name, label in ENGINE)
    return got, cost


def rows(got):
    """Per side, costliest first: its ends, outcome, :data:`TRIED` counts and seconds."""
    out = []
    for s in got.sides:
        out.append(
            {
                "side": f"${s.branch:04X}->${s.target:04X}",
                "outcome": s.outcome,
                **{k: s.tried.get(k, 0) for k in TRIED},
                "seconds": round(sum(s.time.values()), 3),
                "time": {k: round(v, 3) for k, v in s.time.items()},
            }
        )
    return sorted(out, key=lambda r: -r["seconds"])


def table(got, cost, out):
    """Print ``cost`` and the per side table of ``got`` to ``out``."""
    print(", ".join(f"{k} {v}" for k, v in cost.items()), file=out)
    print("phases: " + ", ".join(f"{k} {v:.2f} s" for k, v in got.time.items()), file=out)
    head = ("side", "outcome", *TRIED, "seconds")
    print(" ".join(f"{h:>11}" for h in head) + "  phases", file=out)
    for r in rows(got):
        phases = " ".join(f"{k}={v:.2f}" for k, v in r["time"].items() if v >= 0.005)
        print(" ".join(f"{r[h]:>11}" for h in head) + f"  {phases}", file=out)


def _plain(value):
    """``value`` with a dataclass as the dict of its fields."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    return value


def differences(a, b):
    """The parts of results ``a`` and ``b`` (:class:`awhbitahl.synth.Synthesized`) that
    differ, timings apart: sides by end, runs by number, the facts and their join with the
    song facts by field, the rounds and the evidence."""
    out = []
    sides = [{(s.branch, s.target): s[2:5] for s in got.sides} for got in (a, b)]
    for key in sorted(set(sides[0]) | set(sides[1])):
        if sides[0].get(key) != sides[1].get(key):
            out.append(f"side ${key[0]:04X}->${key[1]:04X}")
    if [s[:2] for s in a.sides] != [s[:2] for s in b.sides]:
        out.append("side order")
    if len(a.runs) != len(b.runs):
        out.append(f"runs {len(a.runs)} != {len(b.runs)}")
    out += [f"run {k}" for k, (x, y) in enumerate(zip(a.runs, b.runs)) if x != y]
    for name, x, y in (
        ("facts", a.facts, b.facts),
        ("join", synth.join(a.song, a), synth.join(b.song, b)),
    ):
        x, y = _plain(x), _plain(y)
        out += [f"{name}.{field}" for field in x if x[field] != y[field]]
    for name in ("rounds", "volatile", "evidence"):
        if getattr(a, name) != getattr(b, name):
            out.append(name)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("saved", nargs="+")
    p.add_argument("--out", help="pickle each result into this directory, as NAME.pkl")
    p.add_argument("--against", help="compare each result with NAME.pkl of this directory")
    p.add_argument("--json", action="store_true", help="print one JSON record per set")
    args = p.parse_args(argv)
    differ = 0
    for path in tqdm(args.saved, desc="song sets", unit="set", disable=len(args.saved) < 2):
        name = pathlib.Path(path).stem
        got, cost = measure(path)
        if args.json:
            print(json.dumps({"name": name, **cost, "sides": rows(got)}), flush=True)
        else:
            print(f"=== {name}")
            table(got, cost, sys.stdout)
        if args.out:
            out = pathlib.Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{name}.pkl").write_bytes(pickle.dumps(got))
        if args.against:
            other = pickle.loads((pathlib.Path(args.against) / f"{name}.pkl").read_bytes())
            diff = differences(other, got)
            differ += bool(diff)
            print(f"{name}: " + ("same" if not diff else "differs: " + ", ".join(diff)))
        sys.stdout.flush()
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
