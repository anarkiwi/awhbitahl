"""Trace synth's search of chosen frontier sides of a saved song set (docs/synth.md).

python tools/synth_side.py SAVED.pkl [BRANCH[:TARGET]...] [--most N] [--out SYNTH.pkl]: per
side its need per round, each candidate with its refusal and the ways its call took at the
branch, and its outcome as :func:`awhbitahl.synth.explain` gives it; ``--out`` pickles the
``Synthesized`` for ``tools/facts_where.py``.
"""

import argparse
import pathlib
import pickle
import sys
from collections.abc import Sized
from contextlib import contextmanager

import numpy as np
from synth_report import load

from awhbitahl import synth, synthexplain


def parse_side(text):
    """``(branch, target)`` of ``BRANCH:TARGET``, target None where not given."""
    parts = [int(p.replace("$", "0x"), 0) for p in text.split(":")]
    return parts[0], parts[1] if len(parts) > 1 else None


def need_text(need):
    """The parts of a ``frontier.need`` that decide the candidates, for reading."""
    roots = ", ".join(
        f"{r.kind}@{hex(r.at) if isinstance(r.at, int) else r.at}"
        f" pc={hex(r.pc) if isinstance(r.pc, int) else r.pc} {'/'.join(sorted(r.uses))}"
        for r in need.roots
    )
    path = " ".join(f"${q:04X}" for q in need.path)
    cubes = " ".join(f"{m:02X}:{b:02X}" for m, b in need.cubes or ())
    rel = need.relation
    if rel is not None:
        rel = len(rel) if isinstance(rel, Sized) else "lazy"
    return (
        f"  path {path}\n  roots {roots}\n  mask {need.mask} cubes {cubes or '-'}"
        f" relation {rel} conditions {need.conditions}"
    )


class Tracer:
    """Wraps synth's need and accept to print the named sides' candidates whose call takes
    the side and returns; the others are counted in the side's explanation."""

    def __init__(self, wanted, most):
        self.wanted, self.most, self.count = wanted, most, {}

    def named(self, side):
        """Whether ``side`` is traced."""
        return any(b == side[0] and t in (None, side[1]) for b, t in self.wanted)

    @contextmanager
    def install(self):
        """Patch synth's search so every traced side's need and candidates print."""
        need, accept = synth.FR.need, synth._Search.accept  # pylint: disable=protected-access
        tracer = self

        def traced_need(image, executed, edges, f, **kw):
            got = need(image, executed, edges, f, **kw)
            if tracer.named((f.branch, f.target)):
                print(f"${f.branch:04X}->${f.target:04X} need:\n{need_text(got)}", flush=True)
            return got

        def traced_accept(search, src, cls, changes, clock):
            got = accept(search, src, cls, changes, clock)
            if tracer.named(search.side):
                n = tracer.count.get(search.side, 0)
                tracer.count[search.side] = n + 1
                if n < tracer.most:
                    tracer.show(search, *src.situation(cls), changes, got)
            return got

        synth.FR.need = traced_need
        synth._Search.accept = traced_accept  # pylint: disable=protected-access

        try:
            yield
        finally:
            synth.FR.need = need
            synth._Search.accept = accept  # pylint: disable=protected-access

    @staticmethod
    def show(search, mem, regs, changes, got):
        """One candidate's line: its changes, outcome and the ways taken at the branch."""
        mem2, regs2 = synth._apply(mem, regs, changes)  # pylint: disable=protected-access
        pcs, _, _ = synth._run(mem2, regs2, search.ctx.pc)  # pylint: disable=protected-access
        hit = np.flatnonzero(pcs[:-1] == search.side[0])
        ways = sorted({f"${int(t):04X}" for t in pcs[hit + 1]})
        print(
            f"  regs {regs} {synthexplain.changes_text(changes)}: "
            f"{'accepted' if got else 'refused'} (refusals so far {dict(search.refused)});"
            f" ways at branch {' '.join(ways) or 'not executed'}",
            flush=True,
        )


def main(argv=None):
    """Run synth on the saved song set tracing the named sides; the exit status."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("saved")
    p.add_argument("sides", nargs="*", type=parse_side)
    p.add_argument("--most", type=int, default=40, help="candidates shown per side")
    p.add_argument("--out", type=pathlib.Path, help="pickle the synth result here")
    args = p.parse_args(argv)
    states, play, volatile, facts, bounds = load(args.saved)
    tracer = Tracer(args.sides, args.most)
    with tracer.install():
        got = synth.synth(states, play, volatile, facts, quiet=True, **bounds)
    if args.out:
        args.out.write_bytes(pickle.dumps(got))
    for s in got.sides:
        if tracer.named((s.branch, s.target)):
            print(synth.explain(got, s.branch, s.target))
    for k, run in enumerate(got.runs):
        if tracer.named(run.side):
            changed = synthexplain.changes_text(run.changed)
            print(f"run {k} {run.side} from {run.source}#{run.call} {changed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
