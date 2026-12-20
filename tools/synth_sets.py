"""Saved song sets: synth's inputs captured from a lift, and every side's explain record.

``capture(directory, name)`` saves the arguments of the next :func:`awhbitahl.synth.synth`
call in the form :func:`synth_report.load` reads. ``python tools/synth_sets.py SAVED.pkl...``
prints, per set, its outcome counts and each side's :func:`awhbitahl.synth.explain` record.
"""

import argparse
import contextlib
import dataclasses
import pathlib
import pickle
import sys
import time

from synth_report import load
from tqdm import tqdm

from awhbitahl import synth


def save(path, states, play, volatile, facts, **bounds):
    """Pickle synth's arguments to ``path`` as :func:`synth_report.load` reads them."""
    rec = {
        "play": play,
        "volatile": [tuple(map(int, r)) for r in volatile],
        "states": [
            (
                getattr(s, "label", i),
                bytes(getattr(s, "memory", s)),
                tuple(getattr(s, "stored", ())),
            )
            for i, s in enumerate(states)
        ],
        "facts": tuple(getattr(facts, f.name) for f in dataclasses.fields(facts)),
    }
    rec.update({k: list(bounds.get(k, ())) for k in ("objects", "dispatch", "tables")})
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(rec))


@contextlib.contextmanager
def capture(directory, name):
    """Within, each :func:`awhbitahl.synth.synth` call saves its arguments to
    ``directory/name.pkl`` before it runs."""
    real = synth.synth

    def saving(states, pc, volatile, facts, **kw):
        bounds = {k: v for k, v in kw.items() if k != "quiet"}
        save(pathlib.Path(directory) / f"{name}.pkl", states, pc, volatile, facts, **bounds)
        return real(states, pc, volatile, facts, **kw)

    synth.synth = saving
    try:
        yield
    finally:
        synth.synth = real


def explained(path):
    """``(seconds, lines)``: synth of saved set ``path``, its outcome counts then each side's
    explain record, sides in address order."""
    states, play, volatile, facts, bounds = load(path)
    start = time.perf_counter()
    got = synth.synth(states, play, volatile, facts, quiet=True, **bounds)
    took = time.perf_counter() - start
    counts = {}
    for s in got.sides:
        counts[s.outcome] = counts.get(s.outcome, 0) + 1
    lines = [f"=== {pathlib.Path(path).stem}: {counts}"]
    for s in sorted(got.sides, key=lambda s: (s.branch, s.target)):
        lines.append(str(synth.explain(got, (s.branch, s.target))))
    return took, lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("saved", nargs="+")
    a = p.parse_args(argv)
    for path in tqdm(a.saved, desc="sets", unit="set"):
        took, lines = explained(path)
        print("\n".join(lines), flush=True)
        print(f"{pathlib.Path(path).stem} synth seconds {took:.1f}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
