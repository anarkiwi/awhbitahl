"""Reference facts of PSID files by ``runfacts.certify``, each pickled once.

python tools/reference_facts.py OUT_DIR SID... [--jobs N]
"""

import argparse
import os
import pathlib
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm import tqdm


def states_of(path):
    """``(play, states)`` of the PSID at ``path``: its play entry and each song's start image."""
    sys.path.insert(0, os.environ["GI"] + "/tools")
    # pylint: disable-next=import-outside-toplevel,import-error
    from sidtrace import psid_parts

    # pylint: disable-next=import-outside-toplevel,import-error
    from transliterate import song_states

    psid = pathlib.Path(path).read_bytes()
    return psid_parts(psid)[2], [bytes(s.memory) for s in song_states(psid)]


def volatile():
    """The C64's volatile ranges as the lift gives them."""
    # pylint: disable-next=import-outside-toplevel,import-error
    from vagrant_moses.memmap import VOLATILE

    return VOLATILE


def reference(path, out):
    """Certify ``path`` by the existing routes and pickle ``{"facts", "seconds"}`` to ``out``."""
    # pylint: disable-next=import-outside-toplevel
    from awhbitahl import runfacts as R

    play, states = states_of(path)
    t = time.perf_counter()
    try:
        got = {"facts": R.certify(states, play, volatile())}
    except R.Unproven as e:
        got = {"facts": None, "unproven": str(e)}
    got["seconds"] = time.perf_counter() - t
    with open(out, "wb") as f:
        pickle.dump(got, f)
    return path, got["seconds"]


def main(argv=None):
    """Run the references not yet in ``OUT_DIR``."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("sids", nargs="+")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [(p, out / (pathlib.Path(p).stem + ".pkl")) for p in args.sids]
    todo = [(p, o) for p, o in todo if not o.exists()]
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(reference, p, o) for p, o in todo]
        for job in tqdm(as_completed(jobs), total=len(jobs), desc="reference", unit="sid"):
            path, seconds = job.result()
            tqdm.write(f"{path}: {seconds:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
