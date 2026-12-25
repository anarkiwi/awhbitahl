"""Per synth source, its calls, classes, accesses, held bytes and build time, over its
searches the situations they try, and a digest of each synth answer, printed at exit.

python -m pytest -p synth_census ...   (this directory on PYTHONPATH)
"""

import atexit
import hashlib
import sys
import time

from awhbitahl import synth

_SEEN = {}
_ANSWERS = []


def _held(src):
    """Bytes of ``src``'s access fields and traced instructions."""
    return sum(a.nbytes for a in (src.pcs, src.store, src.addr, src.ends))


def _source(original):
    def wrapped(label, mem, pc, record, volatile):
        start = time.perf_counter()
        src = original(label, mem, pc, record, volatile)
        n = len(src.situations)
        _SEEN[label] = {
            "kind": "units" if record.get("closed") else "calls",
            "calls": record["calls"],
            "classes": n,
            "accesses": int(src.ends[-1]) if n else 0,
            "held": _held(src),
            "seconds": round(time.perf_counter() - start, 1),
            "searches": 0,
            "reached": 0,
            "most": 0,
            "union": set(),
        }
        return src

    return wrapped


def _searched(original):
    def wrapped(search, src, clock):
        if src.label in _SEEN:
            seen, calls = _SEEN[src.label], search.native.calls
            seen["searches"] += 1
            seen["reached"] += len(calls)
            seen["most"] = max(seen["most"], len(calls))
            seen["union"].update(calls)
        return original(search, src, clock)

    return wrapped


def _answered(original):
    def wrapped(*args, **kwargs):
        got = original(*args, **kwargs)
        sides = [(s.branch, s.target, s.outcome, s.why, sorted(s.tried.items())) for s in got.sides]
        runs = [
            (r.side, r.source, r.call, r.regs, r.changed, hashlib.sha256(r.state).hexdigest())
            for r in got.runs
        ]
        digest = hashlib.sha256(repr((sides, runs, got.rounds)).encode()).hexdigest()
        _ANSWERS.append(f"answer={digest[:16]} sides={len(sides)} runs={len(runs)}")
        return got

    return wrapped


def _report():
    for answer in _ANSWERS:
        print(f"synth_census {answer}", file=sys.__stderr__)
    for label, seen in _SEEN.items():
        counts = {k: len(v) if isinstance(v, set) else v for k, v in seen.items()}
        line = " ".join(f"{k}={v}" for k, v in counts.items())
        print(f"synth_census source={label} {line}", file=sys.__stderr__)


synth._source = _source(synth._source)  # pylint: disable=protected-access
synth._early = _searched(synth._early)  # pylint: disable=protected-access
synth.synth = _answered(synth.synth)
atexit.register(_report)
