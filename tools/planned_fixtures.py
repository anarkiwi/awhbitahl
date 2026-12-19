"""The small routines of the tests by one observation and the proof its model chooses, each
compared with the facts the routes certify (docs/planned.md).

python tools/planned_fixtures.py [NAME...]
"""

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tests"))

import fixtures as X  # noqa: E402  pylint: disable=wrong-import-position,import-error
import test_oracle as T  # noqa: E402  pylint: disable=wrong-import-position,import-error

from awhbitahl import facts as F  # noqa: E402  pylint: disable=wrong-import-position
from awhbitahl import planned as P  # noqa: E402  pylint: disable=wrong-import-position
from awhbitahl import runfacts as R  # noqa: E402  pylint: disable=wrong-import-position


def row(name):
    """One result line of case ``name``."""
    src, per, _ = T.CASES[name]
    ram, pc = T.image(src, per)
    t = time.perf_counter()
    theirs = R.certify([ram], pc, X.VOLATILE)
    old = time.perf_counter() - t
    seen = P.Watched(ram, pc, X.VOLATILE)
    t = time.perf_counter()
    try:
        mine = P.certify([ram], pc, X.VOLATILE)
    except P.Unproven as e:
        return {
            "case": name,
            "unproven": str(e)[:300],
            "model": P.table(P.model(seen.run(P.FIRST))),
        }
    took = time.perf_counter() - t
    rec, diff = mine.certificates[0], F.diff(theirs, mine)
    return {
        "case": name,
        "kind": rec["kind"],
        "strategy": rec["model"]["strategy"],
        "calls": rec["cost"]["calls"],
        "situations": rec["cost"]["situations"],
        "exact": f"{rec['exact']['claim']} by {rec['exact']['by']}",
        "seconds": round(took, 2),
        "reference": [theirs.certificates[0]["form"], round(old, 2)],
        "diff": {k: {h: v[:4] for h, v in d.items()} for k, d in diff.items()} or "same",
    }


def main(argv=None):
    """Print each case's line."""
    for name in (argv if argv else sys.argv[1:]) or sorted(T.CASES):
        print(json.dumps(row(name), default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
