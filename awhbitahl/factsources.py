"""Where each fact comes from: the start states and synthetic runs that give it.

Elements are keyed per kind and origins named ``sN`` (a start state) or ``rN`` (a synthetic
run) as docs/factsources.md lists them.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict

from .facts import KINDS, MAPPED, Facts, _keyed, elements
from .synth import Synthesized, join, unproven

_NAMES = {
    "executed": ("pc",),
    "edge": ("pc", "to"),
    "access": ("pc", "store", "addr"),
    "slot": ("pc", "store", "i", "addr"),
    "base": ("pc", "store", "i", "base", "y"),
    "cell": ("addr", "value"),
    "fetch": ("addr", "value"),
    "scratch": ("addr",),
    "bank_jump": ("pc", "bank", "addr", "to"),
    "bank_pc": ("pc", "bank"),
    "bank_access": ("pc", "store", "bank", "addr"),
    "bank_fetch": ("addr", "bank", "value"),
    "bank_value": ("pc", "store", "bank", "i", "addr", "value"),
    "bank_base": ("pc", "store", "bank", "i", "addr", "base", "y"),
}
_FIELDS = ("pc", "store", "addr", "value", "to", "i", "base", "y")
_CLAIMS = ("exact", "sampled", "upper-bound")


class Unsourced(ValueError):
    """Facts whose records do not say what each state gives."""


def element(kind, key):
    """The JSON element of ``key`` of ``kind``: its fields named, the rest null."""
    got = dict.fromkeys(_FIELDS)
    got.update((n, bool(v) if n == "store" else int(v)) for n, v in zip(_NAMES[kind], key))
    return got


def _claim(rec):
    """The exactness a song state's record claims of its facts."""
    if "exact" in rec:
        return rec["exact"]["claim"]
    if rec.get("claim") == "sandwich" or not rec.get("closed"):
        return "exact"
    return "upper-bound"


def _entry(rec):
    return {
        "entry": rec.get("entry"),
        "route": rec.get("form"),
        "kind": rec.get("kind"),
        "closed": bool(rec.get("closed", False)),
        "calls": rec.get("calls"),
        "exact": _claim(rec),
        "by": rec.get("exact", {}).get("by"),
    }


def _song(facts):
    """``(origins, {kind: {key: origin ids}})`` of song facts, by start state."""
    states, records = facts.states, facts.certificates
    if not records or not states or len(records) % len(states):
        raise Unsourced("records and per-state facts do not pair up")
    if any("own" not in r for r in records):
        raise Unsourced("a certificate record does not keep what its state gives")
    n, by, origins = len(states), defaultdict(lambda: defaultdict(set)), {}
    for k, rec in enumerate(records):
        oid = f"s{k % n}"
        mine = origins.setdefault(oid, {"origin": "song", "state": str(k % n), "entries": []})
        mine["entries"].append(_entry(rec))
        own = rec["own"]
        for kind in MAPPED:
            for row in own.get(kind, ()):
                by[kind][tuple(row)].add(oid)
        if rec.get("entry") is not None:
            by["executed"][(rec["entry"],)].add(oid)
        for a, b in own["edges"]:
            by["edge"][(a, b)].add(oid)
            by["executed"][(a,)].add(oid)
            by["executed"][(b,)].add(oid)
        for kind, name in (("cell", "cells"), ("fetch", "fetches")):
            for a, vs in own[name].items():
                for v in vs:
                    by[kind][(int(a), v)].add(oid)
        for a in set(own["dead"]) - set(own["live"]):
            by["scratch"][(a,)].add(oid)
    for i, acc in enumerate(states):
        for key in elements(Facts(accesses=acc))["access"]:
            by["access"][key].add(f"s{i}")
    for kind, per, wide in (("slot", facts.state_slots, False), ("base", facts.state_bases, True)):
        for i, placed in enumerate(per or ()):
            for key in _keyed(placed, wide):
                by[kind][key].add(f"s{i}")
    return origins, by


class Sources:
    """The origins of the facts of a song set's :class:`~awhbitahl.facts.Facts` or of a
    :class:`~awhbitahl.synth.Synthesized`; raises :class:`Unsourced` where the records do
    not say what each state gives.

    Attributes:
        facts: the facts answered for: the song facts, or a synth result's joined ones.
        origins: ``{origin id: record}`` (docs/factsources.md).
        by: ``{kind: {key: set of origin ids}}``.
        left_out: of a synth result, ``{pc: addresses}`` of the stores the join leaves out.
    """

    def __init__(self, got):
        syn = got if isinstance(got, Synthesized) else None
        self.song, self.syn = (syn.song if syn else got), syn
        self.origins, self.by = _song(self.song)
        self.left_out = unproven(self.song, syn) if syn else {}
        self.facts = join(self.song, syn) if syn else self.song
        self.have = elements(self.facts)
        for k, run in enumerate(syn.runs if syn else ()):
            if run.facts is None:
                raise Unsourced(f"run {k} does not keep its facts")
            self.origins[f"r{k}"] = self._run(k, run)
            for kind, keys in elements(run.facts).items():
                for key in keys:
                    self.by[kind][key].add(f"r{k}")

    def _run(self, k, run):
        kinds = run.kinds or (None,) * len(run.changed)
        changed = [
            {"loc": loc, "mask": mask, "value": value, "kind": kind, "stores": self.stores(loc)}
            for (loc, mask, value), kind in zip(run.changed, kinds)
        ]
        return {
            "origin": "synthetic",
            "run": k,
            "side": list(run.side),
            "source": str(run.source),
            "call": run.call,
            "round": run.round,
            "regs": list(run.regs),
            "changed": changed,
            "exact": "exact",
        }

    def stores(self, addr):
        """``[{"pc", "origin"}]`` of the stores naming ``addr``: ``song`` certified,
        ``synthetic`` only synthetic runs make it, one ``none`` with ``pc`` null where none
        does."""
        out = [{"pc": pc, "origin": "song"} for pc in _storing(self.song, addr)]
        if self.syn is not None:
            mine = {s["pc"] for s in out}
            more = [pc for pc in _storing(self.syn.facts, addr) if pc not in mine]
            out += [{"pc": pc, "origin": "synthetic"} for pc in more]
        return out or [{"pc": None, "origin": "none"}]

    def record(self, kind, key):
        """The record of element ``key`` of ``kind``: its origins, whether the facts answered
        for hold it, why the join leaves it out, and its origins' strongest claim."""
        ids = sorted(self.by[kind].get(key, ()), key=_order)
        left = None
        if (
            kind in ("access", "bank_access", "bank_value", "bank_base")
            and key[1]
            and key[_NAMES[kind].index("addr")] in self.left_out.get(key[0], ())
            and key not in self.have[kind]
        ):
            left = "unproven store"
        claims = {c for i in ids for c in _claims(self.origins[i])}
        return {
            "kind": kind,
            "element": element(kind, key),
            "origins": [self.origins[i] for i in ids],
            "joined": key in self.have[kind],
            "left_out": left,
            "exact": next((c for c in _CLAIMS if c in claims), None),
        }

    def opened(self, addr):
        """Records of ``addr`` left open: per start state whose record names it under
        ``open``, the reason; none where no record does."""
        out = []
        for i, rec in enumerate(self.song.certificates):
            why = [k for k, v in rec.get("open", {}).items() if addr in v]
            if why:
                out.append({"kind": "open", "addr": addr, "state": i, "why": why})
        return out

    def where(self, kind, match):
        """Records of every element of ``kind`` held or given whose key ``match`` accepts,
        ascending."""
        keys = self.have[kind] | set(self.by[kind])
        return [self.record(kind, k) for k in sorted(keys) if match(k)]

    def sole(self, origin, only=True):
        """Records of the elements ``origin`` gives, with ``only`` those no other gives."""
        if origin not in self.origins:
            raise KeyError(f"no origin {origin}")
        return [
            self.record(kind, key)
            for kind in KINDS
            for key, ids in sorted(self.by[kind].items())
            if origin in ids and (not only or len(ids) == 1)
        ]

    def side(self, branch, target):
        """The record of synth side ``branch -> target``: outcome, why and its runs."""
        got = [s for s in (self.syn.sides if self.syn else ()) if s[:2] == (branch, target)]
        if not got:
            raise KeyError(f"no side ${branch:04X}->${target:04X}")
        runs = [o for o in self.origins.values() if o.get("side") == [branch, target]]
        return {
            "kind": "side",
            "element": {"side": [branch, target]},
            "outcome": got[0].outcome,
            "why": got[0].why,
            "runs": runs,
        }

    def varied(self, addr):
        """Why synth may vary ``addr``: the stores naming it, a synthetic one marked
        ``unproven`` where the join leaves it out, and the runs that changed it."""
        runs = [
            {"run": o["run"], "side": o["side"], **c}
            for o in self.origins.values()
            for c in o.get("changed", ())
            if c["loc"] == addr
        ]
        stores = self.stores(addr)
        for s in stores:
            if s["origin"] == "synthetic":
                s["unproven"] = addr in self.left_out.get(s["pc"], ())
        return {"kind": "varied", "element": {"addr": addr}, "stores": stores, "runs": runs}


def _order(oid):
    return (oid[0] != "s", int(oid[1:]))


def _claims(origin):
    if origin["origin"] == "song":
        return [e["exact"] for e in origin["entries"]]
    return [origin["exact"]]


def _storing(facts, addr):
    return sorted(pc for (pc, store), at in facts.accesses.items() if store and addr in at)


def _num(text):
    text = text.strip().lower()
    if text.startswith("$"):
        return int(text[1:], 16)
    return int(text, 0)


def _parts(text, n, last=None):
    got = text.split(":")
    if not n <= len(got) <= n + (last is not None):
        raise ValueError(f"expected {n} numbers separated by ':' in {text!r}")
    return got


def _ask(src, args):
    """The records answering the query of parsed ``args``."""
    if args.pc is not None:
        pc = _num(args.pc)
        out = src.where("executed", lambda k: k[0] == pc)
        out += src.where("edge", lambda k: pc in k)
        for kind in ("access", "slot", "base", *MAPPED):
            out += src.where(kind, lambda k: k[0] == pc)
        return out
    if args.access is not None:
        got = _parts(args.access, 2, "kind")
        pc, addr = _num(got[0]), _num(got[1])
        stores = {"load": {False}, "store": {True}}.get(got[2] if len(got) > 2 else "", None)
        if len(got) > 2 and stores is None:
            raise ValueError(f"an access is a load or a store, not {got[2]!r}")
        stores = stores or {False, True}
        return [
            row
            for kind in ("access", "bank_access", "bank_value", "bank_base")
            for row in src.where(
                kind,
                lambda k, i=_NAMES[kind].index("addr"): (k[0], k[i]) == (pc, addr)
                and k[1] in stores,
            )
        ]
    if args.edge is not None:
        a, b = (_num(x) for x in _parts(args.edge, 2))
        return src.where("edge", lambda k: k == (a, b))
    if args.cell is not None:
        got = [_num(x) for x in _parts(args.cell, 1, "value")]

        def match(k):
            return k[0] == got[0] and (len(got) == 1 or k[1] == got[1])

        return (
            src.where("cell", match)
            + src.where("fetch", match)
            + src.where("bank_fetch", lambda k: match((k[0], k[2])))
            + src.where("bank_value", lambda k: match(k[4:]))
        ) or src.opened(got[0])
    if args.base is not None:
        pc, base, y = (_num(x) for x in _parts(args.base, 3))
        return src.where("base", lambda k: (k[0], k[3], k[4]) == (pc, base, y)) + src.where(
            "bank_base", lambda k: (k[0], k[5], k[6]) == (pc, base, y)
        )
    if args.side is not None:
        return [src.side(*(_num(x) for x in _parts(args.side, 2)))]
    if args.varied is not None:
        return [src.varied(_num(args.varied))]
    return src.sole(args.origin, only=args.sole)


def _text(rec):
    """One line of a record for reading."""
    if rec["kind"] in ("side", "varied", "open"):
        return json.dumps(rec)
    el = {k: v for k, v in rec["element"].items() if v is not None}
    names = []
    for o in rec["origins"]:
        if o["origin"] == "song":
            routes = ", ".join(e["kind"] or e["route"] for e in o["entries"])
            names.append(f"state {o['state']} ({routes})")
        else:
            ch = " ".join(f"${c['loc']:04X}&{c['mask']:02X}={c['value']:02X}" for c in o["changed"])
            names.append(f"run {o['run']} side ${o['side'][0]:04X}->${o['side'][1]:04X} [{ch}]")
    held = "" if rec["joined"] else " (not held)"
    left = f" left out: {rec['left_out']}" if rec["left_out"] else ""
    return f"{rec['kind']} {el}{held}{left}: {'; '.join(names) or 'no origin'}"


def main(argv=None):
    """``facts_where IN.pkl QUERY [--json]`` (docs/factsources.md)."""
    ap = argparse.ArgumentParser(prog="facts_where", description=__doc__.splitlines()[0])
    ap.add_argument("facts", help="a pickled Facts or Synthesized")
    q = ap.add_mutually_exclusive_group(required=True)
    q.add_argument("--pc")
    q.add_argument("--access", metavar="PC:ADDR[:load|store]")
    q.add_argument("--edge", metavar="A:B")
    q.add_argument("--cell", metavar="ADDR[:VALUE]")
    q.add_argument("--base", metavar="PC:BASE:Y")
    q.add_argument("--side", metavar="BRANCH:TARGET")
    q.add_argument("--varied", metavar="ADDR")
    q.add_argument("--origin", metavar="sN|rN")
    ap.add_argument("--sole", action="store_true", help="with --origin, only what no other gives")
    ap.add_argument("--json", action="store_true", help="one JSON record per line")
    args = ap.parse_args(argv)
    try:
        with open(args.facts, "rb") as f:
            src = Sources(pickle.load(f))
        out = _ask(src, args)
    except (OSError, pickle.UnpicklingError, Unsourced, KeyError, ValueError) as e:
        print(f"facts_where: {e}", file=sys.stderr)
        return 2
    for rec in out:
        print(json.dumps(rec) if args.json else _text(rec))
    return 0
