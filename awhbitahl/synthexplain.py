"""Why a frontier side of :func:`awhbitahl.synth.synth` ends as it does: what decides it, the
bytes on its chain the domain varies or excludes, the operands its condition reads with their
domains and stores, the candidates tried grouped by what refused them, the certificates' call
scope, and a classification (docs/synth.md, *Explaining a side*)."""

from collections import defaultdict
from typing import NamedTuple

from cloudchaymber import frontier
from cloudchaymber.flow.lattice import ByteSet
from cloudchaymber.flow.program import Program
from cloudchaymber.isa import OPCODES

from awhbitahl.facts import footprint
from awhbitahl.layout import TAINT_REGS
from awhbitahl.native import REG

__all__ = [
    "CLASSES",
    "Evidence",
    "Explanation",
    "changes_text",
    "explain",
    "loc_name",
    "record",
]

#: How a side that is not closed ends.
CLASSES = ("unreachable", "unread", "no situation", "no candidate", "refused")
GROUPS = 32
#: The operands an :class:`Explanation`'s text shows at most.
OPERANDS = 8


class Evidence(NamedTuple):
    """What :func:`explain` reads of a synth beside its sides: the image, the entry, the
    stored bits ``held``, the init-only values, the song data mask's bytes, and each side
    not closed's :class:`Explanation` (``records``)."""

    image: bytes
    pc: int
    held: dict
    init: dict
    song: bytes
    records: dict


class Explanation(NamedTuple):
    """Why ``side`` ends as ``outcome``: ``kind`` one of :data:`CLASSES` (else ``outcome``),
    ``why``, ``decides``, its chain (``path``, ``roots``), its bytes ``varies`` and ``excluded``
    ``((address, reason), ...)``, ``situations``, ``tiers`` (``(tier, proposed)``),
    ``candidates`` ``((locations, refusal, count, example), ...)``, ``needs``; ``conditions``
    the chain's flag conditions, ``operands`` the bytes they read (:func:`operands`),
    ``scope`` each certificate's call scope, ``tried`` the search's counts, and a closing
    run's ``admitted`` stores and ``overreads``. ``record[name]`` is ``record.name``."""

    side: tuple
    outcome: str
    kind: str
    why: str
    decides: str = ""
    path: tuple = ()
    roots: tuple = ()
    varies: tuple = ()
    excluded: tuple = ()
    situations: int = 0
    tiers: tuple = ()
    candidates: tuple = ()
    needs: tuple = ()
    conditions: tuple = ()
    operands: tuple = ()
    scope: tuple = ()
    tried: dict = None
    admitted: tuple = ()
    overreads: tuple = ()

    def __getitem__(self, key):
        return getattr(self, key) if isinstance(key, str) else tuple.__getitem__(self, key)

    @property
    def branch(self):
        return self.side[0]

    @property
    def target(self):
        return self.side[1]

    def __str__(self):
        b, t = self.side
        lines = [f"${b:04X}->${t:04X} {self.outcome} ({self.kind}): {self.why}"]
        if self.decides:
            lines.append(f"  decided by {self.decides}")
        if self.path:
            lines.append("  chain " + " ".join(f"${q:04X}" for q in self.path))
        for kind, at, pc, uses in self.roots:
            at = f"${at:04X}" if isinstance(at, int) else at
            lines.append(f"  root {kind} {at} at ${pc:04X} ({'/'.join(uses)})")
        for name, rows in (("varies", self.varies), ("excluded", self.excluded)):
            if rows:
                lines.append(f"  {name} " + ", ".join(f"${a:04X} {r}" for a, r in rows))
        if self.situations or self.tiers:
            tiers = " ".join(f"{k}:{n}" for k, n in self.tiers)
            lines.append(f"  {self.situations} situations; candidates per tier {tiers or '-'}")
        for locs, refusal, count, example in self.candidates:
            where = " ".join(loc_name(a) for a in locs) or "-"
            lines.append(f"  {count} x {where}: {refusal} (e.g. {changes_text(example)})")
        if self.needs:
            lines.append("  needs " + " ".join(f"${a:04X}" for a in self.needs))
        for o in self.operands[:OPERANDS]:
            lines.append("  " + _operand_text(o))
        if len(self.operands) > OPERANDS:
            lines.append(f"  and {len(self.operands) - OPERANDS} more operands")
        if self.scope:
            lines.append("  scope " + "; ".join(_scope_text(c) for c in self.scope))
        return "\n".join(lines)


def loc_name(loc):
    """A change location as ``$XXXX`` or its register."""
    return f"${loc:04X}" if loc < REG else TAINT_REGS.get(loc, (str(loc), None))[0]


def changes_text(changes):
    """Changes ``((loc, mask, value), ...)`` for reading."""
    return " ".join(f"{loc_name(loc)}&{m:02X}={v:02X}" for loc, m, v in changes) or "-"


def _condition(c):
    pc, name, v = c
    if isinstance(name, int):
        return f"${name:04X}=${v:02X} at ${pc:04X}"
    return f"{name}={v} at ${pc:04X}"


def _decides(image, side, need, targets):
    """What decides ``side``: its dispatch's operand or its branch, with the conditions
    ``need`` gives on its chain."""
    branch, target = side
    conds = "; ".join(_condition(c) for c in getattr(need, "conditions", ()) or ())
    if target in targets.get(branch, ()) and OPCODES[image[branch]][1] != "rel":
        head = f"the dispatch operand ${branch + 1:04X}-${branch + 2:04X} holding ${target:04X}"
    else:
        head = f"the branch {OPCODES[image[branch]][0]} at ${branch:04X}"
    return f"{head}{': ' + conds if conds else ''}"


def _bytes(dom, chain, overwritten):
    """``(varies, excluded)`` of the ``chain`` bytes, each with its reason."""
    varies, excluded = [], []
    for a in sorted(chain):
        kind = dom.kind(a)
        if a in overwritten:
            excluded.append((a, "written before it is read"))
        elif kind in ("song data", "stored"):
            varies.append((a, kind))
        elif kind == "init-only":
            varies.append((a, f"init-only {'/'.join(f'${v:02X}' for v in dom.init[a])}"))
        elif kind in ("dispatch table", "played"):
            excluded.append((a, kind))
        else:
            excluded.append((a, "code" if dom.code[a] else "fixed"))
    return tuple(varies), tuple(excluded)


def _missing(side, dom, varies, excluded, tiers):
    """The tier a reachable side that built no candidate lacks."""
    branch, target = side
    if target in dom.targets.get(branch, ()) and not dict(tiers).get(4, 0):
        return "no selector byte or entry builds the dispatch's target"
    if any(r == "written before it is read" for _, r in excluded):
        return "varies a cell overwritten before it is read"
    if not varies and excluded:
        return "every byte deciding it is excluded: " + ", ".join(
            f"${a:04X} {r}" for a, r in excluded
        )
    return "no tier proposes a change of the bytes that vary (a control-dependent change)"


def record(search, outcome, why, image, chain):
    """The :class:`Explanation` of ``search``'s side (a :class:`awhbitahl.synth._Search`)
    ending ``outcome`` for ``why``; ``chain`` the bytes its chain reads."""
    dom, need, tried = search.ctx.dom, search.need, search.tried
    varies, excluded = _bytes(dom, chain, search.overwritten)
    tiers = tuple(sorted(search.proposed.items()))
    if outcome in ("unreachable", "unread"):
        kind = outcome
    elif not tried["situations"] and not tried["candidates"]:
        kind = "no situation"
    elif not tried["candidates"]:
        kind, why = "no candidate", _missing(search.side, dom, varies, excluded, tiers)
    else:
        kind = "refused"
    groups = sorted(search.groups.items(), key=lambda kv: -kv[1][0])
    return Explanation(
        side=search.side,
        outcome=outcome,
        kind=kind,
        why=why,
        decides=_decides(image, search.side, need, dom.targets),
        path=tuple(getattr(need, "path", ()) or ()),
        roots=tuple(
            (r.kind, r.at, r.pc, tuple(sorted(r.uses))) for r in getattr(need, "roots", ()) or ()
        ),
        varies=varies,
        excluded=excluded,
        situations=tried["situations"],
        tiers=tiers,
        candidates=tuple((locs, refusal, n, ex) for (locs, refusal), (n, ex) in groups),
        needs=tuple(sorted(search.unread)) if outcome == "unread" else (),
    )


def _operand_text(o):
    values = o["values"]
    held = f" {len(values)} values" if values is not None and len(values) > 4 else ""
    if values is not None and len(values) <= 4:
        held = " " + "/".join(f"${v:02X}" for v in values)
    stores = ", ".join(f"${w['pc']:04X} ({w['origin'] or 'unproven'})" for w in o["stores"][:4]) + (
        f" and {len(o['stores']) - 4} more" if len(o["stores"]) > 4 else ""
    )
    return f"operand ${o['addr']:04X} at ${o['pc']:04X}: {o['domain']} {o['kind']}{held}" + (
        f"; stored at {stores}" if stores else ""
    )


def _scope_text(c):
    return f"state {c['state']} calls {c['calls']}" + (
        f" scope {c['scope']}" if c.get("scope") else ""
    )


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


def _domain(evidence, program, a):
    """``(domain, kind, values)`` of byte ``a`` as synth sees it."""
    if program.device(a):
        return "unbounded", "input", None
    if a in evidence.held:
        values = list(ByteSet.values(evidence.held[a]))
        return ("bounded" if len(values) < 256 else "unbounded"), "stored", values
    if a in evidence.init:
        return "bounded", "init", list(evidence.init[a])
    if evidence.song[a]:
        return "unbounded", "song data", None
    if a in program.stored or program.stack(a):
        return "unknown", "memory", None
    return "bounded", "fixed", [evidence.image[a]]


def operands(got, program, need):
    """Per ``(pc, addr)`` load the side's condition reads, through its roots and the stores
    supplying them: its ``domain`` (bounded, unbounded or unknown), ``kind`` (input, stored,
    init, song data, memory or fixed), ``values`` and ``stores`` (each its ``pc``, ``origin``,
    the song ``states`` it runs in and the ``loads`` feeding it)."""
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
        domain, kind, values = _domain(got.evidence, program, a)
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
    return tuple(out[k] for k in sorted(out))


def explain(got, pc, target, facts):
    """The :class:`Explanation` of the side from branch ``pc`` to ``target`` of ``got`` (a
    :class:`awhbitahl.synth.Synthesized`) over ``facts``, the song and synthetic facts joined:
    the search's record, or a closed side's run, with the operands and the call scope."""
    side = next((s for s in got.sides if (s.branch, s.target) == (pc, target)), None)
    if side is None:
        raise KeyError(f"${pc:04X}->${target:04X} is not a frontier side")
    if not got.evidence:
        raise ValueError("missing synthesis evidence")
    ev = got.evidence
    need = frontier.need(ev.image, facts.executed, facts.edges, side, fetches=facts.fetches)
    program = Program(facts, [ev.image], [ev.pc], got.volatile, *footprint(facts, ev.image)[1:])
    scope = tuple(
        {"state": i, "calls": r["calls"], "scope": r.get("scope"), "closed": r.get("closed")}
        for i, r in enumerate(got.song.certificates)
    )
    base = (ev.records or {}).get((pc, target))
    if base is None:
        base = Explanation((pc, target), side.outcome, side.outcome, side.why)
    run = next((r for r in got.runs if r.side == (pc, target)), None)
    return base._replace(
        conditions=need.conditions,
        operands=operands(got, program, need),
        scope=scope,
        tried=dict(side.tried),
        admitted=run.admitted if run is not None else (),
        overreads=getattr(run, "overreads", ()) if run is not None else (),
    )
