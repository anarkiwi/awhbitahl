"""The observation's cost against plain play of the same calls (docs/planned.md).

python tools/observe_cost.py SID [--calls N] [--song K] [--only MODE...]
python tools/observe_cost.py SID --spy PY_SPY --profile OUT.txt [--calls N] [--song K]
python tools/observe_cost.py --share OUT.txt
"""

import argparse
import collections
import json
import pathlib
import subprocess
import sys
import time

from tqdm import tqdm

from awhbitahl import facts as F
from awhbitahl import native
from awhbitahl import planned as P

#: The ways of playing calls: plain, an instruction trace, a trace and access log, the orbit.
MODES = ("run", "traced", "accesses", "orbit", "observe")
#: The parts of an observed call, each the frames (as named or as mangled) that mark a sample
#: as its: the run itself or the bus it runs on.
PARTS = (
    ("fresh", ("Observation>::fresh", "Observation5fresh", "7compose5Watch")),
    ("first run", ("Observation>::plain", "Observation5plain", "7planned4Fast")),
    ("hash", ("push_hashed",)),
)
#: The frame that marks a sample as the observation's.
OBSERVED = "Watched.run"
#: The calls each progress update and each orbit run covers.
STEP = 1 << 12


def played(state, pc, calls, mode, volatile=()):
    """Seconds ``calls`` calls of ``pc`` from ``state`` take played as ``mode``."""
    if mode == "observe":
        seen = P.Watched(state, pc, volatile)
        t = time.perf_counter()
        with tqdm(total=calls, desc=mode, unit="call") as progress:
            while seen.calls < calls:
                seen.run(min(seen.calls + STEP, calls))
                progress.update(seen.calls - progress.n)
        return time.perf_counter() - t
    m = native.mpu_of(bytes(state))
    one = {
        "run": m.run_to_rts,
        "traced": m.run_to_rts_traced,
        "accesses": m.run_to_rts_accesses,
    }.get(mode)
    t = time.perf_counter()
    with tqdm(total=calls, desc=mode, unit="call") as progress:
        for done in range(0, calls, STEP):
            n = min(STEP, calls - done)
            if one is None:
                m.orbit(pc, 0, F.MAX_CYCLES, n)
            else:
                for _ in range(n):
                    one(pc, 0, F.MAX_CYCLES)
            progress.update(n)
    return time.perf_counter() - t


def rates(state, pc, calls, modes=MODES, volatile=()):
    """``{mode: calls a second}`` of ``calls`` calls of ``pc`` from ``state`` per mode."""
    return {m: round(calls / played(state, pc, calls, m, volatile)) for m in modes}


def share(lines):
    """``{part: fraction}`` of the observation's samples in py-spy ``raw`` ``lines``, each part
    of :data:`PARTS` taken by its first frame from the root, the rest ``other``."""
    got = collections.Counter()
    for line in lines:
        stack, _, count = line.rstrip().rpartition(" ")
        frames = stack.split(";")
        if not stack or not any(OBSERVED in f for f in frames):
            continue
        part = next(
            (p for f in frames for p, marks in PARTS if any(m in f for m in marks)),
            "other",
        )
        got[part] += int(count)
    total = sum(got.values())
    return {p: got[p] / total for p, _ in PARTS + (("other", None),)} if total else {}


def spy(pyspy, sid, calls, song, out):
    """Record ``calls`` observed calls of song ``song`` of ``sid`` with ``pyspy`` into ``out``
    (py-spy ``raw``); the observation's :func:`share` of it."""
    cmd = [pyspy, "record", "--native", "--format", "raw", "--rate", "250", "-o", str(out)]
    cmd += ["--", sys.executable, __file__, str(sid), "--calls", str(calls), "--song", str(song)]
    subprocess.run(cmd + ["--only", "observe"], check=True)
    return share(pathlib.Path(out).read_text(encoding="utf-8").splitlines())


def main(argv=None):
    """Print the calls a second per mode, or the observation's share per part of a profile."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("sid", nargs="?", help="a PSID file")
    ap.add_argument("--calls", type=int, default=200_000, help="calls played per mode")
    ap.add_argument("--song", type=int, default=0, help="the song's start state")
    ap.add_argument("--only", nargs="+", choices=MODES, default=MODES, help="the modes played")
    ap.add_argument("--spy", help="py-spy, to profile the observation natively")
    ap.add_argument("--profile", help="the py-spy raw profile written (or read, with --share)")
    ap.add_argument("--share", action="store_true", help="the share per part of --profile")
    args = ap.parse_args(argv)
    if args.share:
        got = share(pathlib.Path(args.profile).read_text(encoding="utf-8").splitlines())
    elif args.spy:
        got = spy(args.spy, args.sid, args.calls, args.song, args.profile)
    else:
        # pylint: disable-next=import-outside-toplevel
        from reference_facts import states_of, volatile

        play, states = states_of(args.sid)
        got = rates(states[args.song], play, args.calls, args.only, volatile())
    print(json.dumps(got), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
