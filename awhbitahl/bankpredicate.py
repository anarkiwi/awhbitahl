"""Find joint RAM edits by propagating domains over a frontier predicate's opcode tables."""

from collections import defaultdict

import numpy as np
from cloudchaymber import frontier
from cloudchaymber.flow import semantics
from cloudchaymber.flow.graph import store_bytes
from cloudchaymber.isa import ILLEGAL_OPCODES, length


def _factor(node, args, domains):
    """Intersect each incident domain with its support in one opcode output table."""
    table = semantics.table(node.op, node.out)
    if table is None:
        return None
    variables = list(dict.fromkeys(a for a in args if a in domains))
    grid = dict(zip(variables, np.ix_(*(domains[a] for a in variables))))
    values = table[tuple(grid.get(a, a) for a in args)] if args else table.item()
    allowed = np.zeros(256, bool)
    allowed[domains[node]] = True
    valid = allowed[values]
    if not np.any(valid):
        return False
    domains[node] = np.unique(np.asarray(values)[valid])
    for i, a in enumerate(variables):
        axes = tuple(j for j in range(len(variables)) if j != i)
        domains[a] = domains[a][np.any(valid, axis=axes)]
    return True


def _propagate(nodes, domains):
    """Prune unsupported values until a pass removes none."""
    size = sum(map(len, domains.values()))
    while True:
        for node, args in nodes:
            status = _factor(node, args, domains)
            if not status:
                return status
        left = sum(map(len, domains.values()))
        if size == left:
            return True
        size = left


def _bind(need, reads):
    addresses = []
    for root in need.roots:
        if "value" not in root.uses:
            continue
        if root.kind == "cell":
            addresses.append(root.at)
        elif root.kind == "load" and len(reads.get(root.pc, ())) == 1:
            addresses.extend(reads[root.pc])
        else:
            return (), f"unresolved {root.kind} input at ${root.pc:04X}"
    return tuple(addresses), ""


def _connected(need, guards, reads):
    """The branch and all earlier guards sharing an input, including transitively."""
    at, reason = _bind(need, reads)
    if not at:
        return [], reason
    linked = [(need, at)]
    cells = set(at)
    pending = [(g, _bind(g, reads)[0]) for g in guards]
    while pending:
        remaining = []
        for g, addrs in pending:
            if cells.isdisjoint(addrs):
                remaining.append((g, addrs))
            else:
                linked.append((g, addrs))
                cells.update(addrs)
        if len(remaining) == len(pending):
            break
        pending = remaining
    return linked, ""


def _constraints(linked, domains):
    masks = defaultdict(int)
    nodes = []
    tests = []
    for need, addresses in linked:
        rows = need.relation
        if rows is None:
            a = addresses[0]
            masks[a] |= int(need.mask[0])
            vals = domains.setdefault((a,), np.arange(256))
            allowed = np.zeros(len(vals), bool)
            for mask, value in need.cubes:
                allowed |= vals & mask == value
            domains[a,] = vals[allowed]
            continue
        names = {root: (a,) for root, a in zip(rows.roots, addresses, strict=True)}
        for root, (a,) in names.items():
            masks[a] |= int(root.mask) & 255
        for node in rows.nodes:
            domains[node] = np.arange(semantics.SIZE[node.out]) if node.mask else np.array([0])
            if node.mask:
                nodes.append((node, tuple(names.get(x, x) for x in node.args)))
        for ways in rows.tests:
            if len(ways) != 1:
                return None, None, None
            tests.extend((names.get(n, n), v) for n, v in ways[0])
    return masks, nodes, tests


def joint(need, guards, reads, editable, image):
    """Propagate common RAM axes through the branch and preceding guards."""
    linked, reason = _connected(need, guards, reads)
    if not linked:
        return (), reason
    domains = {}
    masks, nodes, tests = _constraints(linked, domains)
    if masks is None:
        return (), "alternative patched targets"
    active = []
    for a, mask in masks.items():
        old = image[a]
        if a not in editable:
            mask = 0
        if mask:
            active.append((a, mask))
        values = domains.get((a,), np.arange(256))
        domains[a,] = values[(values & (255 ^ mask)) == (old & (255 ^ mask))]
        if not domains[a,].size:
            return (), "incompatible joint input domains"
    if not active:
        return (), "inputs fixed by code, mapping, init or play stores"
    for node, value in tests:
        if node not in domains:
            if node != value:
                return (), "fixed condition"
            continue
        domains[node] = domains[node][domains[node] == value]
        if not domains[node].size:
            return (), "fixed condition"
    edits = []
    for a, mask in active:
        status = _propagate(nodes, domains)
        if status is None:
            return (), "no exact opcode table"
        if not status:
            return (), "incompatible joint input domains"
        vals = domains[a,]
        v = image[a] if image[a] in vals else int(vals[0])
        domains[a,] = np.array([v])
        if v != image[a]:
            edits.append((a, mask, v))
    if not edits or not _propagate(nodes, domains):
        return (), "no joint proposal from this entry"
    return tuple(edits), ""


def unreachable(image, entry, mapped, sources, variable, machine):
    """Prove untaken sides only on a closed, immutable, single-entry control graph.

    All data and entry registers remain unknown. Any code fetched through
    a window, possible stack control edit or unresolved transfer vetoes this
    proof. A failed witness is never evidence for it.
    """
    if mapped.bank_jumps:
        return {}, "indirect jump"
    if any(len(vs) != 1 for vs in mapped.fetches.values()):
        return {}, "varying code bytes"
    starts = set(frontier.unrun(image, entry, ()))
    if not mapped.executed <= starts:
        return {}, "execution outside the decoded graph"
    code = set()
    for pc in starts:
        op = image[pc]
        info = semantics.role(op)
        if op in ILLEGAL_OPCODES or info.ctrl[0] not in ("next", "br", "jmp", "rts"):
            return {}, f"unmodelled control at ${pc:04X}"
        if op != 0x60 and ("SP" in info.writes or info.stores and info.mode in ("indx", "indy")):
            return {}, f"stack or indirect write at ${pc:04X}"
        code.update((pc + i) & 65535 for i in range(length(op)))
    if variable.intersection(code) or any(a < 2 or 0x100 <= a < 0x200 for a in code):
        return {}, "editable or CPU-managed instruction bytes"
    mask = np.zeros(65536, bool)
    mask[list(starts)] = True
    writes = store_bytes(np.frombuffer(image, np.uint8), mask)
    if writes[0x100:0x200].any() or writes[list(code)].any():
        return {}, "possible stack or code store"
    for windows in (machine.io, machine.roms):
        for (_, lo), window in windows.items():
            n = window if isinstance(window, int) else len(window)
            if any(lo <= a < lo + n for a in code):
                return {}, f"instructions in mapped window at ${lo:04X}"
    if any(image[a] != state[a] for _, state in sources for a in code):
        return {}, "entry images disagree on instruction bytes"
    proof = frontier.unreachable_static(
        image, starts, [entry], edges=mapped.edges, volatile=[(0, 65536)]
    )
    return proof, "flag range permits the side"
