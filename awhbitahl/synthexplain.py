"""Why a frontier side of :func:`awhbitahl.synth.synth` ends as it does: what decides it, the
bytes on its chain the domain varies or excludes, the candidates tried grouped by what they
changed and what refused them, and a classification (docs/synth.md, *Explaining a side*)."""

from typing import NamedTuple

from cloudchaymber.isa import OPCODES

from awhbitahl.layout import TAINT_REGS
from awhbitahl.native import REG

__all__ = ["CLASSES", "Explanation", "changes_text", "explain", "loc_name", "record"]

#: How a side that is not closed ends.
CLASSES = ("unreachable", "unread", "no situation", "no candidate", "refused")
GROUPS = 32


class Explanation(NamedTuple):
    """Why ``side`` ends as ``outcome``: ``kind`` one of :data:`CLASSES` (else ``outcome``),
    ``why``, ``decides``, its chain (``path``, ``roots``), its bytes ``varies`` and ``excluded``
    ``((address, reason), ...)``, ``situations``, ``tiers`` (``(tier, proposed)``),
    ``candidates`` ``((locations, refusal, count, example), ...)`` and ``needs``."""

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


def explain(got, side):
    """The :class:`Explanation` of ``side`` (``(branch, target)``) of ``got`` (a
    :class:`awhbitahl.synth.Synthesized`); a closed side's names its run."""
    side = tuple(side)
    found = (got.explained or {}).get(side)
    if found is not None:
        return found
    for s in got.sides:
        if (s.branch, s.target) == side:
            return Explanation(side, s.outcome, s.outcome, s.why)
    raise KeyError(f"${side[0]:04X}->${side[1]:04X} is not a frontier side")
