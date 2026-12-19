"""Each closure planned's proof runs on a PSID file: its unit, its links' value counts, its
situations, strays and refinements, and the seconds it took (docs/planned.md).

python tools/planned_closes.py SID [--no-moving]

``--no-moving`` drops the decide rule for code bytes fetched as data.
"""

import argparse
import sys
import time

from reference_facts import states_of, volatile

from awhbitahl import planned as P


def watched(inner):
    """``inner``, a closure of :mod:`awhbitahl.planned`, printing what each run of it did."""

    def closed(seen, out, k):
        links = {f"${c:04X}": len(v) for c, v in out.loose.items()}
        print(f"unit {k} links {links}", flush=True)
        t = time.time()
        got = inner(seen, out, k)
        keys = ("situations", "witnesses", "strays", "refined", "pruned")
        print(f"  {time.time() - t:.1f}s", {x: got.get(x) for x in keys}, flush=True)
        return got

    return closed


def main(argv=None):
    """Certify the first song of the PSID file and print its closures."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sid")
    ap.add_argument("--no-moving", action="store_true", help="no rule for code fetched as data")
    args = ap.parse_args(argv)
    if args.no_moving:
        P._moving = lambda *_: set()  # pylint: disable=protected-access
    P._closed = watched(P._closed)  # pylint: disable=protected-access
    play, states = states_of(args.sid)
    try:
        facts = P.certify(states[:1], play, volatile())
        print(facts.certificates[0]["kind"], facts.certificates[0]["exact"])
    except P.Unproven as e:
        print("refused:", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
