"""The reference facts' records, a line each: python tools/reference_table.py REF_DIR."""

import collections
import pathlib
import pickle
import sys

from awhbitahl.costreport import COUNTS
from awhbitahl.facts import Facts


def line(name, got):
    """The line of reference ``name``: ``got`` a pickled :class:`Facts`, or a dict of its
    ``facts`` (None where unproven), ``seconds`` and ``unproven``."""
    if isinstance(got, Facts):
        got = {"facts": got}
    took = f"{got['seconds']:.1f}s " if got.get("seconds") is not None else ""
    facts = got["facts"]
    if facts is None:
        return f"{name}: {took}unproven {got.get('unproven', '')[:120]}"
    recs = facts.certificates
    missing = [i for i, r in enumerate(recs) if not set(COUNTS) <= set(r.get("cost", ()))]
    if missing:
        return f"{name}: {took}records {missing} keep no cost counts"
    costs = [r["cost"] for r in recs]
    refined = collections.Counter()
    for c in costs:
        refined.update(c["refined"])
    calls = [r["calls"] for r in recs]
    return (
        f"{name}: {took}songs={len(recs)} kinds={sorted({r['kind'] for r in recs})} "
        f"forms={sorted({r['form'] for r in recs})} closed={sum(bool(r['closed']) for r in recs)} "
        f"exact={sorted({r['exact']['by'] for r in recs})} "
        f"calls={min(calls)}..{max(calls)} run={sum(c['calls'] for c in costs)} "
        f"situations={sum(c['situations'] for c in costs)} "
        f"classes={sum(c['classes'] for c in costs)} "
        f"passes={sum(len(c['passes']) for c in costs)} "
        f"discarded={sum(c['discarded']['situations'] for c in costs)} "
        f"hints_rejected={sum(c['hints']['rejected'] for c in costs)} "
        f"refined={dict(sorted(refined.items()))}"
    )


def main(argv=None):
    """Print per reference its seconds, each record's kind, form and proof, and its counts."""
    argv = sys.argv[1:] if argv is None else argv
    for path in sorted(pathlib.Path(argv[0]).glob("*.pkl")):
        with open(path, "rb") as f:
            print(line(path.stem, pickle.load(f)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
