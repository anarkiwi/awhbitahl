"""The small routines of the tests by one observation and the proof its model chooses, each
compared with the facts the routes certify (docs/planned.md).

python tools/planned_fixtures.py [NAME...]

NAME is a case of test_oracle, or a routine of the fixtures module with its ``a`` and ``b``
after a colon (``PEER:151,157``); each line gives its model where it is refused.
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
    if name in T.CASES:
        src, per, _ = T.CASES[name]
    else:
        src, _, given = name.partition(":")
        src, per = getattr(X, src), tuple(map(int, given.split(","))) if given else None
    ram, pc = T.image(src, per)
    t = time.perf_counter()
    try:
        theirs = R.certify([ram], pc, X.VOLATILE)
    except R.Unproven:
        theirs = None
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
    rec = mine.certificates[0]
    diff = F.diff(theirs, mine) if theirs is not None else {"routes": {"unproven": ["refused"]}}
    return {
        "case": name,
        "kind": rec["kind"],
        "strategy": rec["model"]["strategy"],
        "calls": rec["cost"]["calls"],
        "situations": rec["cost"]["situations"],
        "exact": f"{rec['exact']['claim']} by {rec['exact']['by']}",
        "seconds": round(took, 2),
        "reference": [theirs and theirs.certificates[0]["form"], round(old, 2)],
        "closures": [c["situations"] for c in rec["model"]["closures"]],
        "refined": rec["cost"]["refined"],
        "diff": {k: {h: v[:4] for h, v in d.items()} for k, d in diff.items()} or "same",
    }


def main(argv=None):
    """Print each case's line."""
    for name in (argv if argv else sys.argv[1:]) or sorted(T.CASES):
        print(json.dumps(row(name), default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
