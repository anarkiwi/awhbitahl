"""Two facts' elements compared, each difference with its origins where they are kept
(docs/factsources.md#tools-facts_diff-py)."""

import argparse
import json
import pickle
import sys

from awhbitahl.facts import KINDS, Facts, diff
from awhbitahl.factsources import Sources, Unsourced, element
from awhbitahl.synth import Synthesized, join


def _facts(got):
    """The facts a lifter takes of a pickled :class:`Facts` or :class:`Synthesized`."""
    if isinstance(got, Synthesized):
        return join(got.song, got)
    if isinstance(got, Facts):
        return got
    raise ValueError(f"not a Facts or a Synthesized: {type(got).__name__}")


def _sources(got):
    try:
        return Sources(got)
    except Unsourced:
        return None


def _sides(a, b):
    """Sides whose outcome differs, or that one result has and the other not."""
    x = {s[:2]: s.outcome for s in getattr(a, "sides", ())}
    y = {s[:2]: s.outcome for s in getattr(b, "sides", ())}
    return [
        {"side": list(k), "from": x.get(k), "to": y.get(k)}
        for k in sorted(x.keys() | y.keys())
        if x.get(k) != y.get(k)
    ]


def compare(a, b, kinds=(*KINDS, "side")):
    """``{kind: {"added": [...], "removed": [...]}, "sides": [...]}`` of what ``b`` holds and
    ``a`` does not and the reverse, each element a factsources record where its side keeps
    its origins, else ``{"kind", "element"}``; ``a``, ``b`` each a :class:`Facts` or
    :class:`Synthesized`."""
    changed = diff(_facts(a), _facts(b))
    src = {"added": _sources(b), "removed": _sources(a)}
    out = {}
    for kind, got in changed.items():
        if kind not in kinds:
            continue
        out[kind] = {
            how: [
                (
                    src[how].record(kind, k)
                    if src[how]
                    else {"kind": kind, "element": element(kind, k)}
                )
                for k in keys
            ]
            for how, keys in got.items()
        }
    sides = _sides(a, b)
    if sides and "side" in kinds:
        out["sides"] = sides
    return out


def _text(out):
    """Lines for reading: per kind, each change grouped under its pc (its address where it
    has none)."""
    lines = []
    for kind, got in out.items():
        if kind == "sides":
            lines += [
                f"side ${s['side'][0]:04X}->${s['side'][1]:04X}: {s['from']} -> {s['to']}"
                for s in got
            ]
            continue
        for how, sign in (("removed", "-"), ("added", "+")):
            for rec in got[how]:
                el = {k: v for k, v in rec["element"].items() if v is not None}
                where = el.pop("pc", el.get("addr"))
                origins = ", ".join(
                    f"state {o['state']}" if o["origin"] == "song" else f"run {o['run']}"
                    for o in rec.get("origins", ())
                )
                lines.append(
                    f"{sign} ${where:04X} {kind} {el}" + (f" [{origins}]" if origins else "")
                )
    return lines


def main(argv=None):
    """``facts_diff A.pkl B.pkl [--fields ...] [--json] [--check]``."""
    ap = argparse.ArgumentParser(prog="facts_diff", description=__doc__.splitlines()[0])
    ap.add_argument("a", help="a pickled Facts or Synthesized")
    ap.add_argument("b", help="a pickled Facts or Synthesized")
    ap.add_argument("--fields", help=f"comma-separated, of {', '.join(KINDS)}, side")
    ap.add_argument("--json", action="store_true", help="one JSON document")
    ap.add_argument("--check", action="store_true", help="exit 1 where anything differs")
    args = ap.parse_args(argv)
    try:
        kinds = (*KINDS, "side")
        if args.fields is not None:
            kinds = tuple(k.strip() for k in args.fields.split(","))
            bad = sorted(set(kinds) - {*KINDS, "side"})
            if bad:
                raise ValueError(f"no such field {', '.join(bad)}")
        got = []
        for path in (args.a, args.b):
            with open(path, "rb") as f:
                got.append(pickle.load(f))
        out = compare(got[0], got[1], kinds)
    except (OSError, pickle.UnpicklingError, ValueError) as e:
        print(f"facts_diff: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(out))
    else:
        print("\n".join(_text(out)) or "same")
    return 1 if args.check and out else 0
