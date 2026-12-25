"""Where synth's time goes on a saved song set (docs/synth.md, *Time*).

python tools/synth_profile.py SAVED.pkl [--top N] [--sort KEY] [--dump PROF]: its phases
timed and counted per fixpoint pass and round, the sides each pass searches again that an
earlier one decided, then cProfile's top N (its stats saved to PROF where given).
"""

import argparse
import collections
import cProfile
import functools
import io
import pstats
import sys
import time

from cloudchaymber import frontier as FR
from synth_report import load

from awhbitahl import synth, synthmemo

#: The functions timed and counted, as ``(owner, name, label)``.
TIMED = (
    (synth, "domain", "domain"),
    (synth, "proof_args", "proof_args"),
    (FR, "frontier", "frontier"),
    (FR, "unreachable", "unreachable"),
    (FR, "stored_bits", "stored_bits"),
    (FR, "need", "need"),
    (synth, "_taint", "taint"),
    (synth, "_run", "run"),
    (synth, "_way", "way"),
    (synth, "_based", "based"),
    (synth, "certify_call", "certify"),
    (synth._Search, "situations", "situations"),
    (synth._Search, "seeded", "seeded"),
    (synth._Search, "attempt", "attempt"),
    (synth, "_keys", "keys"),
)


class Probe:
    """Times and counts per ``(pass, round)`` and label; the sides searched per pass."""

    def __init__(self):
        self.at = [0, 0]
        self.time = collections.defaultdict(float)
        self.calls = collections.Counter()
        self.searched = collections.defaultdict(set)
        self.decided = {}
        self.depth = collections.Counter()
        self.memo = synthmemo.Memo()

    def wrap(self, owner, name, label):
        """Replace ``owner.name`` by a timed, counted call of it."""
        real = getattr(owner, name)

        @functools.wraps(real)
        def timed(*args, **kwargs):
            if label == "domain":
                self.at = [self.at[0] + 1, 0]
            elif label == "proof_args":
                self.at[1] += 1
            if owner is FR and self.depth["FR"]:
                return real(*args, **kwargs)
            key = (*self.at, label)
            group = "FR" if owner is FR else label
            self.calls[key] += 1
            self.depth[group] += 1
            start = time.perf_counter()
            try:
                return real(*args, **kwargs)
            finally:
                self.depth[group] -= 1
                if not self.depth[group]:
                    self.time[key] += time.perf_counter() - start

        setattr(owner, name, timed)

    def tiers(self):
        """Time and count :meth:`awhbitahl.synth._Search.tier` per tier."""
        real = synth._Search.tier

        def tier(search, k, *args):
            key = (*self.at, f"tier{k}")
            self.calls[key] += 1
            start = time.perf_counter()
            try:
                return real(search, k, *args)
            finally:
                self.time[key] += time.perf_counter() - start

        synth._Search.tier = tier

    def sides(self):
        """Note each side :func:`awhbitahl.synth._search` searches, and each pass's outcomes."""
        search, rounds = synth._search, synth._rounds

        def searched(s, *args, **kwargs):
            self.searched[self.at[0]].add(s.side)
            return search(s, *args, **kwargs)

        def passed(*args, **kwargs):
            got = rounds(*args, **kwargs)
            self.decided[self.at[0]] = {k: v.outcome for k, v in got[0].items()}
            return got

        synth._search, synth._rounds = searched, passed
        made = synthmemo.Memo

        def memo():
            self.memo = made()
            return self.memo

        synthmemo.Memo = memo

    def report(self, out):
        """The per pass and round table, then the sides each pass searches again."""
        labels = sorted({k[2] for k in self.calls}, key=lambda s: (s.startswith("tier"), s))
        print("pass round " + " ".join(f"{s:>16}" for s in labels), file=out)
        for p, r in sorted({k[:2] for k in self.calls}):
            cells = []
            for s in labels:
                n, t = self.calls[(p, r, s)], self.time[(p, r, s)]
                cells.append(f"{t:9.2f}s/{n:<6}" if n else f"{'-':>16}")
            print(f"{p:>4} {r:>5} " + " ".join(cells), file=out)
        for p in sorted(self.searched):
            before = self.decided.get(p - 1, {})
            again = [s for s in self.searched[p] if before.get(s) in ("closed", "unreachable")]
            print(
                f"pass {p}: {len(self.searched[p])} sides searched, {len(again)} decided in pass"
                f" {p - 1}; outcomes {dict(collections.Counter(self.decided.get(p, {}).values()))}",
                file=out,
            )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("saved")
    p.add_argument("--top", type=int, default=30)
    p.add_argument("--sort", default="cumulative", choices=("cumulative", "tottime"))
    p.add_argument("--dump", help="save cProfile's stats here")
    a = p.parse_args(argv)
    states, play, volatile, facts, bounds = load(a.saved)
    probe = Probe()
    for owner, name, label in TIMED:
        probe.wrap(owner, name, label)
    probe.tiers()
    probe.sides()
    prof = cProfile.Profile()
    start = time.perf_counter()
    prof.enable()
    got = synth.synth(states, play, volatile, facts, quiet=True, **bounds)
    prof.disable()
    took = time.perf_counter() - start
    print(f"synth {took:.1f}s phases {got.time}")
    for name in ("runs", "ways"):
        kept = getattr(probe.memo, name)
        print(f"{name} kept: {kept.hits} hits, {kept.misses} misses, {len(kept.kept)} kept")
    for p, (reused, missed) in enumerate(zip(probe.memo.reused, probe.memo.misses), 1):
        print(f"pass {p}: {len(reused)} sides' steps reused; not reused {dict(missed)}")
    probe.report(sys.stdout)
    if a.dump:
        prof.dump_stats(a.dump)
    text = io.StringIO()
    pstats.Stats(prof, stream=text).sort_stats(a.sort).print_stats(a.top)
    print(text.getvalue())
    return 0


if __name__ == "__main__":
    sys.exit(main())
