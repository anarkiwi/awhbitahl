"""Which feed locations set the length of a song set's certified orbit.

``python tools/orbitfeed.py SONGSET.pkl... [--json PATH]`` (song sets as tools/synth_report.py
saves them): per start state, play's certificate, each feed location's own period and that of
its low bits, and the orbit each would leave were it not a feed or only its low bits."""

import argparse
import json
import math
import pathlib
import pickle
import sys
import time

import numpy as np
from tqdm import tqdm

from awhbitahl import certificate as V
from awhbitahl import components as C
from awhbitahl import runfacts
from awhbitahl.facts import LIMIT, MAX_CYCLES


def period(col, divisors):
    """The least of ``divisors`` that ``col`` repeats with from its first row on, else None."""
    for d in divisors:
        if d >= len(col) or np.array_equal(col[d:], col[:-d]):
            return d if d < len(col) else None
    return None


def cells(rows, feed, pre, lam):
    """``[{cell, period, distinct, low}]`` of the feed columns of ``rows`` past ``pre``, each
    period a divisor of ``lam``; ``low`` ``{bits: period}`` of its low bits where shorter."""
    divisors = [d for d in range(1, lam + 1) if lam % d == 0]
    tail = rows[pre:]
    out = []
    for i, cell in enumerate(feed):
        col = np.ascontiguousarray(tail[:, i])
        own = period(col, divisors)
        low = {}
        for bits in range(1, 8):
            p = period(col & ((1 << bits) - 1), divisors)
            if p is not None and own is not None and p < own:
                low[bits] = p
        n = len(np.unique(rows[:, i]))
        out.append({"cell": cell, "period": own, "distinct": n, "low": low})
    return out


def without(per, lam):
    """Per cell of ``per`` (``cells``' rows), the orbit period the others leave, and with only
    its low bits, the least ``{bits: period}`` that leaves a shorter one than ``lam``."""
    for i, c in enumerate(per):
        rest = math.lcm(*(o["period"] or lam for j, o in enumerate(per) if j != i))
        c["without"] = rest if rest < lam else None
        c["low_orbit"] = {
            b: math.lcm(rest, p) for b, p in c["low"].items() if math.lcm(rest, p) < lam
        }


def state_report(state, play, volatile):
    """The report of play's certificate from ``state``."""
    t = time.perf_counter()
    exclude = runfacts._exclude(volatile)  # pylint: disable=protected-access
    cert = V.certify(state, play, LIMIT, max_cycles=MAX_CYCLES, exclude=exclude)
    out = {"kind": type(cert).__name__, "calls": int(getattr(cert, "calls", 0) or 0)}
    out["seconds"] = round(time.perf_counter() - t, 2)
    feed = [int(c) for c in getattr(cert, "feed", ()) if isinstance(c, (int, np.integer))]
    out["feed"] = len(feed)
    pre, lam = getattr(cert, "preperiod", None), getattr(cert, "period", None)
    if pre is None or not feed:
        return out
    out["preperiod"], out["period"] = int(pre), int(lam)
    rows = C.trajectory(state, play, feed, int(cert.calls), max_cycles=MAX_CYCLES)
    per = cells(rows, feed, int(pre), int(lam))
    without(per, int(lam))
    out["cells"] = per
    return out


def summary(name, song, rep):
    """One line per state, then one per feed cell that lengthens its orbit."""
    head = f"{name} song {song}: {rep['kind']} calls={rep['calls']} feed={rep['feed']}"
    lines = [head + f" ({rep.get('preperiod')}+{rep.get('period')}) {rep['seconds']}s"]
    for c in sorted(rep.get("cells", ()), key=lambda c: -(c["period"] or 0)):
        if c["without"] or c["low_orbit"]:
            low = ", ".join(
                f"low {b} bits: period {c['low'][b]}, orbit {o}" for b, o in c["low_orbit"].items()
            )
            lines.append(
                f"  ${c['cell']:04X} period {c['period']} ({c['distinct']} values); "
                f"orbit without it {c['without']}" + (f"; {low}" if low else "")
            )
    return "\n".join(lines)


def main(argv=None):
    """Report each song set's states."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pickles", nargs="+", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path)
    args = ap.parse_args(argv)
    out = {}
    for path in tqdm(args.pickles, desc="song sets", unit="set"):
        rec = pickle.loads(path.read_bytes())
        for label, memory, _ in rec["states"]:
            rep = state_report(bytes(memory), rec["play"], tuple(rec["volatile"]))
            out[f"{path.stem}/{label}"] = rep
            tqdm.write(summary(path.stem, label, rep))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
