"""Coverage obligations of a static self-modification analysis
(:func:`cloudchaymber.vsa.smc.analyze`): every write of a code or vector byte, every variant
of a code byte, every interrupt handler and handler chain a run must show, and the code
writes a run made that the analysis did not predict (``docs/coverage.md``)."""

from typing import NamedTuple

from cloudchaymber.flow.graph import LEN

from awhbitahl.coverage.plugin import save_sidecar

__all__ = ["Obligation", "check", "obligation_rows", "obligations", "write_obligations"]


class Obligation(NamedTuple):
    """Something a run must show: ``kind`` ``"def"`` (``writer``'s value at ``cell`` was
    executed, or consumed from a vector), ``"value"`` (``cell`` was executed holding ``value``),
    ``"entry"`` (handler ``value`` was entered through vector ``cell``) or ``"chain"`` (after
    ``writer`` installed it, handler ``value`` was entered through ``cell``); unused fields -1."""

    kind: str
    cell: int
    writer: int
    value: int


def obligations(smc):
    """All-defs obligations for every written code and vector byte, executed-variant
    obligations for code bytes whose writers store constants only, an entry obligation for
    every static interrupt handler and a chain obligation for every handler chain edge."""
    out = []
    for a, cell in sorted(smc.cells.items()):
        out += [Obligation("def", a, w, -1) for w in sorted(cell.writers)]
        if not cell.data_dependent:
            out += [Obligation("value", a, -1, v) for v in sorted(cell.variants)]
    out += [Obligation("entry", v, -1, h) for h, vs in sorted(smc.handlers.items()) for v in vs]
    out += [Obligation("chain", v, src, h) for src, v, h in sorted(smc.chain)]
    return out


def obligation_rows(smc):
    """``(Obligation, rows)``: sidecar rows ``[kind, cell, a, b]`` any of which satisfies it
    (see ``awhbitahl.coverage.report.held``); an image-byte variant also holds when an
    instruction ``b`` covering the cell ran unwritten, and a chain edge from a source that is
    not a handler on its vector when the handler follows no target or any of that vector's."""
    for ob in obligations(smc):
        if ob.kind == "def":
            yield ob, [[0, ob.cell, ob.writer, -1]]
            continue
        if ob.kind == "entry":
            yield ob, [[3, ob.cell, ob.value, -1]]
            continue
        if ob.kind == "chain":
            if ob.cell in smc.handlers.get(ob.writer, ()):
                prev = [ob.writer]
            else:
                prev = [-1] + sorted(h for h, vs in smc.handlers.items() if ob.cell in vs)
            yield ob, [[4, ob.cell, p, ob.value] for p in prev]
            continue
        rows = [[1, ob.cell, ob.value, -1]]
        cell = smc.cells[ob.cell]
        if ob.value == cell.image:
            rows += [[2, ob.cell, ob.value, s] for s, _ in sorted(cell.insns)]
        yield ob, rows


def write_obligations(smc, path, labels=None):
    """Write an obligation listing to ``path`` (one line per obligation, ``labels``
    ``{address: name}`` naming cells) and its ``.jcov`` sidecar for the coverage.py plugin."""
    labels = labels or {}
    text, lines, table = [], [], []
    for n, (ob, rows) in enumerate(obligation_rows(smc), 1):
        cell = smc.cells.get(ob.cell)
        what = {
            "def": "written by $%04X" % ob.writer,
            "value": "executed as $%02X" % ob.value,
            "entry": "enters $%04X" % ob.value,
            "chain": "$%04X installs $%04X" % (ob.writer, ob.value),
        }[ob.kind]
        kind = "/".join(sorted(cell.classes)) if ob.kind in ("def", "value") else ob.kind
        text.append("$%04X  %-16s %-5s %s" % (ob.cell, labels.get(ob.cell, ""), kind, what))
        lines.append([n, ob.cell])
        table += [[n] + r for r in rows]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")
    arcs = [[-n, n] for n, _ in lines] + [[n, -n] for n, _ in lines]
    save_sidecar(path, lines=lines, arcs=arcs, transitions=[], obligations=table)
    return path


def check(smc, cov):
    """Dynamic writes to static code and vector bytes that ``smc`` did not predict:
    ``("writer", pc, cell)`` for a writer outside W(cell), ``("value", pc, cell, byte)``
    outside Var(cell)."""
    code = {
        (pc + k) & 0xFFFF for pc, ops in smc.starts.items() for op in ops for k in range(LEN[op])
    }
    code.update((v + k) & 0xFFFF for v in smc.vectors for k in (0, 1))
    out = []
    for w, c, _ in sorted(cov.defuse):
        if c in code and (c not in smc.cells or w not in smc.cells[c].writers):
            out.append(("writer", w, c))
    for pc, packed in sorted(cov.variants):
        for i in range(LEN[packed & 0xFF]):
            c, v = (pc + i) & 0xFFFF, (packed >> (8 * i)) & 0xFF
            if c in smc.cells and v not in smc.cells[c].values:
                out.append(("value", pc, c, v))
    return out
