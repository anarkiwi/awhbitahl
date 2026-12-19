"""Per synth source, its calls, classes, accesses, held bytes and build time, over its
searches the classes they reach, and a digest of each synth answer, printed at exit.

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
    arrays = [getattr(src, k, None) for k in ("pcs", "store", "addr", "starts", "ends")]
    arrays += list(getattr(src, "traced", None) or ())
    return sum(a.nbytes for a in arrays if a is not None)


def _source(original):
    def wrapped(label, mem, pc, record, volatile):
        start = time.perf_counter()
        src = original(label, mem, pc, record, volatile)
        n = len(src.starts)
        _SEEN[label] = {
            "kind": type(src).__name__,
            "calls": src.census.calls if hasattr(src, "census") else n,
            "classes": n,
            "accesses": int(src.ends[-1]) if n else 0,
            "held": _held(src),
            "seconds": round(time.perf_counter() - start, 1),
            "searches": 0,
            "reached": 0,
            "most": 0,
            "union": set(),
        }
        reaching = src.reaching

        def counted(pcs, branch):
            got = reaching(pcs, branch)
            seen = _SEEN[label]
            seen["searches"] += 1
            seen["reached"] += len(got)
            seen["most"] = max(seen["most"], len(got))
            seen["union"].update(got)
            return got

        src.reaching = counted
        return src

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
synth.synth = _answered(synth.synth)
atexit.register(_report)
