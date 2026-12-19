"""What the segments of a call need of the memory and registers before them, and the opcode
tables the native runs note fetches and slots by (docs/planned.md)."""

import collections

from awhbitahl import components as C
from awhbitahl.native import REG


def needs(per_segment, sinks=None):
    """``(masks, entry)`` of per-segment learner results (a list of results per segment, in
    call order): ``{cell: bits}`` of the memory some control transfer, address or ``sinks``
    cell of a later call depends on, and per segment ``{loc: bits}`` its runs' such entry
    bits, to a fixed point; a segment's end values need what any later one or call needs."""
    facts = []
    for results in per_segment:
        sites, deps = collections.Counter(), collections.defaultdict(list)
        for r in results:
            si, de = C.bit_facts(r)
            for loc, b in si.items():
                sites[loc] |= b
            for dst, d in de.items():
                deps[dst].extend(d)
        facts.append((sites, deps))
    n = len(facts)
    entry = [collections.Counter() for _ in range(n)]
    masks = collections.Counter(sinks or {})
    grew = True
    while grew:
        grew = False
        for s in reversed(range(n)):
            later = collections.Counter(masks)
            for t in range(s + 1, n):
                for loc, b in entry[t].items():
                    later[loc] |= b
            sites, deps = facts[s]
            got = collections.Counter(sites)
            for dst, need in later.items():
                for src, rows in deps.get(dst, ()):
                    got[src] |= C.through(rows, need)
            for loc, b in got.items():
                if b & ~entry[s][loc]:
                    entry[s][loc] |= b
                    grew = True
                if loc < REG and b & ~masks[loc]:
                    masks[loc] |= b
                    grew = True
    return _nonzero(masks), [_nonzero(e) for e in entry]


def _nonzero(bits):
    """``bits`` (``{loc: bits}``) without its empty entries."""
    return {loc: b for loc, b in bits.items() if b}


def tables():
    """The opcode tables the runs note their fetches and slots by (as the native
    ``compose_units`` takes them)."""
    # pylint: disable-next=import-outside-toplevel,cyclic-import
    from awhbitahl import facts as F

    return (*F.FETCH_TABLES, *F.SLOT_TABLES)
