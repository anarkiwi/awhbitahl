"""Compare :mod:`awhbitahl.provenance` with another implementation of init's runs.

``provenance_compare.py [--against MOD] [--cases] [SID...] [--images DIR] [--volatile LO-HI]``:
the test programs and each SID's songs (image ``DIR/<stem>.bin``, else zeros), one JSON line
each of the runs, start states, I/O, stored addresses and byte tags that differ; 1 if any does.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

from awhbitahl import provenance

#: The C64's I/O window, volatile to init.
IO = ((0xD000, 0xE000),)
#: The fields of an init's runs compared.
FIELDS = ("labels", "states", "io", "free", "kept", "image", "writes", "stored")


def ranges(specs):
    """``[(lo, hi)]`` of hex ``LO-HI`` range specs."""
    return [tuple(int(x, 16) for x in r.split("-")) for r in specs]


def psid(data):
    """``(image, init, songs)`` of PSID bytes ``data``: the payload at its load address over
    64 KiB of zeros."""
    off = int.from_bytes(data[6:8], "big")
    load, init = int.from_bytes(data[8:10], "big"), int.from_bytes(data[10:12], "big")
    body = data[off:]
    if load == 0:
        load, body = body[0] | body[1] << 8, body[2:]
    image = bytearray(0x10000)
    image[load : load + len(body)] = body[: 0x10000 - load]
    return bytes(image), init or load, int.from_bytes(data[14:16], "big")


def _plain(v):
    """``v`` as comparable plain data: arrays as lists, sequences elementwise."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _attempt(fn):
    """``fn()``, or ``("raises", message)`` if it raises a RuntimeError."""
    try:
        return fn()
    except RuntimeError as e:
        return ("raises", str(e))


def _raised(r):
    return isinstance(r, tuple) and r[:1] == ("raises",)


def _runs(module, image, pc, accs, volatile, skip):
    """The runs of init by ``module`` as plain fields, its start states included."""
    init = module.run(bytes(image), pc, list(accs), volatile, skip=skip)
    got = {f: _plain(getattr(init, f)) for f in FIELDS}
    got["start states"] = [_plain(list(vars(s).values())) for s in module.states(init)]
    return got


def _tagged(module, image, pc, a, volatile):
    """The byte tags, loaded values, volatile writes and memory of ``module.Run`` of init."""
    r = module.Run(image, volatile).call(pc, a)
    return {"tags": r.tags, "vals": r.vals, "writes": r.writes, "mem": bytes(r.mem)[:0x10000]}


def differences(mine, theirs, what):
    """``[(what, field, first index)]`` where results ``mine`` and ``theirs`` (dicts of
    fields, or ``("raises", message)``) differ, one raising by the messages; both raising is
    equal."""
    if _raised(mine) or _raised(theirs):
        if _raised(mine) and _raised(theirs):
            return []
        return [(what, "raises", [r[1] if _raised(r) else "returned" for r in (mine, theirs)])]
    out = []
    for k, x in mine.items():
        y = theirs[k]
        if x != y:
            at = None
            if isinstance(x, (list, bytes)):
                at = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            out.append((what, k, at))
    return out


def compare(other, image, pc, accs, volatile, skip=False):
    """``(differences, ran)`` between :mod:`awhbitahl.provenance` and module ``other`` for
    init at ``pc`` on ``image`` with each of ``accs`` over ``volatile``: the runs with their
    start states and the byte tags of each value of ``A`` that returned, and those values."""
    mine, theirs = (
        _attempt(lambda m=m: _runs(m, image, pc, accs, volatile, skip)) for m in (provenance, other)
    )
    out = differences(mine, theirs, "runs")
    ran = sorted({a for r in (mine, theirs) if not _raised(r) for a in r["labels"]})
    for a in ran:
        mt, tt = (
            _attempt(lambda m=m, a=a: _tagged(m, image, pc, a, volatile))
            for m in (provenance, other)
        )
        out += differences(mt, tt, f"tags A={a}")
    return out, ran


def cases():
    """``[(name, image, pc, accs, skip, volatile)]``: the test programs (``tests/``) and the
    values of ``A`` they run with."""
    tests = str(Path(__file__).resolve().parent.parent / "tests")
    if tests not in sys.path:
        sys.path.insert(0, tests)
    progs = importlib.import_module("provenance_progs")
    io = [tuple(importlib.import_module("progs").IO)]
    out = []
    for c in progs.CASES:
        img, labels = c.image()
        out.append((c.name, bytes(img), labels["init"], c.accs, c.skip, io))
    return out


def main(argv=None):
    """Print one JSON line per case and tune; 1 if any differs."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sids", nargs="*")
    ap.add_argument("--against", default="deity_informant.initruns")
    ap.add_argument("--cases", action="store_true")
    ap.add_argument("--images", type=Path, help="directory of each SID's init image, <stem>.bin")
    ap.add_argument("--volatile", nargs="+", help="the SIDs' volatile ranges, hex LO-HI")
    args = ap.parse_args(argv)
    other = importlib.import_module(args.against)
    work = cases() if args.cases else []
    volatile = ranges(args.volatile) if args.volatile else list(IO)
    for path in map(Path, args.sids):
        image, init, songs = psid(path.read_bytes())
        if args.images:
            image = (args.images / f"{path.stem}.bin").read_bytes()
        work.append((str(path), image, init, tuple(range(songs)), False, volatile))
    bad = 0
    for name, image, pc, accs, skip, vol in tqdm(work, desc="compare", unit="case"):
        diff, ran = compare(other, image, pc, accs, vol, skip)
        bad += bool(diff)
        print(json.dumps({"case": name, "accs": list(accs), "ran": ran, "differs": diff}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
