"""The reference facts' records, a line each: python tools/reference_table.py REF_DIR."""

import pathlib
import pickle
import sys


def main(argv=None):
    """Print per reference its seconds and each record's form, calls and route outcomes."""
    argv = sys.argv[1:] if argv is None else argv
    for path in sorted(pathlib.Path(argv[0]).glob("*.pkl")):
        with open(path, "rb") as f:
            got = pickle.load(f)
        facts = got["facts"]
        if facts is None:
            print(f"{path.stem}: {got['seconds']:.1f}s unproven {got['unproven'][:120]}")
            continue
        recs = facts.certificates
        forms = sorted({r["form"] for r in recs})
        calls = [r["calls"] for r in recs]
        cost = recs[0]["cost"]
        tries = [(a["route"], a["outcome"], a["calls"]) for a in cost["attempts"]]
        exact = sorted({r["exact"]["by"] for r in recs})
        print(
            f"{path.stem}: {got['seconds']:.1f}s songs={len(recs)} forms={forms} "
            f"calls={min(calls)}..{max(calls)} run={sum(r['cost']['calls'] for r in recs)} "
            f"situations={sum(r['cost']['situations'] for r in recs)} exact={exact} first={tries}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
