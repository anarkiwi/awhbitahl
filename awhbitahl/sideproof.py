"""Operand provenance of a frontier side, from its guard and reaching definitions."""

from collections import defaultdict

from cloudchaymber import frontier
from cloudchaymber.flow.lattice import ByteSet
from cloudchaymber.flow.program import Program

from awhbitahl.facts import footprint


def _inputs(program, pc, loc):
    """Loads supplying the register or byte defined at pc, through register copies."""
    pending, seen = [(pc, loc)], set()
    while pending:
        q, dest = pending.pop()
        if (q, dest) in seen:
            continue
        seen.add((q, dest))
        deps = {src for form in program.insn[q] for src in form["defs"].get(dest, ())}
        for src in deps:
            if isinstance(src, int):
                yield q, src
            elif isinstance(src, tuple):
                yield from (
                    (q, a) for i, w, at in program.accesses(q) if not w and i == src[2] for a in at
                )
            else:
                defs = (program.defs[d] for d in program.reach(q, src))
                pending.extend(pair for pair in defs if isinstance(pair[0], int))


def _domain(got, program, a):
    image, _, held, init, song = got.evidence
    if program.device(a):
        return "unbounded", "input", None
    if a in held:
        values = list(ByteSet.values(held[a]))
        return ("bounded" if len(values) < 256 else "unbounded"), "stored", values
    if a in init:
        return "bounded", "init", list(init[a])
    if song[a]:
        return "unbounded", "song data", None
    if a in program.stored or program.stack(a):
        return "unknown", "memory", None
    return "bounded", "fixed", [image[a]]


def _operands(got, program, need):
    stores = defaultdict(list)
    for (pc, write), at in program.f.accesses.items():
        if write:
            for a in at:
                stores[a].append(pc)
    pending = set(_inputs(program, need.branch, "PC"))
    for root in need.roots:
        if root.kind in ("cell", "operand"):
            pending.add((root.pc, root.at))
        elif root.kind == "load":
            pending.update((root.pc, a) for a in program.f.accesses.get((root.pc, False), ()))
    out = {}
    while pending:
        pc, a = pending.pop()
        if (pc, a) in out:
            continue
        domain, kind, values = _domain(got, program, a)
        writers = []
        for q in sorted(stores[a]):
            states = [i for i, acc in enumerate(got.song.states) if a in acc.get((q, True), ())]
            origin = got.provenance("accesses", ((q, True), a))
            dest = next(
                program.loc(q, i, at) for i, write, at in program.accesses(q) if write and a in at
            )
            loads = sorted(set(_inputs(program, q, dest)))
            pending.update(loads)
            writers.append({"pc": q, "origin": origin, "states": states, "loads": loads})
        out[pc, a] = {
            "pc": pc,
            "addr": a,
            "domain": domain,
            "kind": kind,
            "values": values,
            "stores": writers,
        }
    return [out[k] for k in sorted(out)]


def explain_side(got, pc, target, facts):
    side = next((s for s in got.sides if s[:2] == (pc, target)), None)
    if side is None:
        raise KeyError((pc, target))
    if not got.evidence:
        raise ValueError("missing synthesis evidence")
    image, entry, *_ = got.evidence
    need = frontier.need(image, facts.executed, facts.edges, side, fetches=facts.fetches)
    program = Program(facts, [image], [entry], got.volatile, *footprint(facts, image)[1:])
    scopes = [
        {"state": i, "calls": r["calls"], "scope": r.get("scope"), "closed": r.get("closed")}
        for i, r in enumerate(got.song.certificates)
    ]
    return {
        "branch": pc,
        "target": target,
        "outcome": side.outcome,
        "why": side.why,
        "conditions": need.conditions,
        "operands": _operands(got, program, need),
        "scope": scopes,
        "tried": side.tried,
    }
