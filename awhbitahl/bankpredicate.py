"""Find joint RAM edits by propagating domains over a frontier predicate's opcode tables."""

import numpy as np
from cloudchaymber.flow import semantics


def _factor(node, domains):
    """Intersect each incident domain with its support in one opcode output table."""
    table = semantics.table(node.op, node.out)
    if table is None:
        return None
    variables = list(dict.fromkeys(a for a in node.args if a in domains))
    grid = dict(zip(variables, np.ix_(*(domains[a] for a in variables))))
    values = table[tuple(grid.get(a, a) for a in node.args)] if node.args else table.item()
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
        for node in nodes:
            status = _factor(node, domains)
            if not status:
                return status
        left = sum(map(len, domains.values()))
        if size == left:
            return True
        size = left


def joint(rows, addresses, editable, image):
    """One supported assignment, preferring the entry byte, or an explicit open reason.

    Restricting a shared input can empty a previously supported domain. Such a
    conflict leaves this proposal open. The mapped call decides acceptance.
    """
    domains = {}
    active = []
    for root, a in zip(rows.roots, addresses, strict=True):
        old = image[a]
        mask = root.mask & 255
        if a in editable and mask:
            active.append((root, a))
            values = np.arange(256)
            domains[root] = values[(values & (255 ^ mask)) == (old & (255 ^ mask))]
        else:
            domains[root] = np.array([old])
    if not active:
        return (), "all predicate roots fixed"
    nodes = [n for n in rows.nodes if n.mask]
    for node in rows.nodes:
        domains[node] = np.arange(semantics.SIZE[node.out]) if node.mask else np.array([0])
    for ways in rows.tests:
        if len(ways) != 1:
            return (), "alternative patched targets"
        for node, value in ways[0]:
            if node not in domains:
                if node != value:
                    return (), "fixed condition"
                continue
            domains[node] = domains[node][domains[node] == value]
            if not domains[node].size:
                return (), "fixed condition"
    edits = []
    for root, a in active:
        status = _propagate(nodes, domains)
        if status is None:
            return (), "no exact opcode table"
        if not status:
            return (), "incompatible joint input domains"
        vals = domains[root]
        v = image[a] if image[a] in vals else int(vals[0])
        domains[root] = np.array([v])
        if v != image[a]:
            edits.append((a, int(root.mask) & 255, v))
    if not edits or not _propagate(nodes, domains):
        return (), "no joint proposal from this entry"
    return tuple(edits), ""
