"""Copies of a closed side's chain: where a frontier side's branch ends the same
instructions as the chain of a side a run closed, at another address, and the locations of
the copy analogous to the closing run's changes (docs/synth.md, *Copies*)."""

from typing import NamedTuple

from cloudchaymber.flow.memory import INDEXED
from cloudchaymber.isa import OPCODES, length

from awhbitahl.native import REG

__all__ = ["Closing", "copy_of", "mapped"]

_NO_DATA = ("imm", "impl", "acc", "rel")


class Closing(NamedTuple):
    """A side a run closed: its chain's instructions (``need``'s ``path``) and the changes."""

    side: tuple
    path: tuple
    changed: tuple


def copy_of(image, closing, side):
    """``(names, span, delta)`` where ``side``'s branch ends a copy of the chain of
    ``closing`` (a :class:`Closing`) ``delta`` bytes on: the longest run of its last
    instructions whose opcodes and branch offsets the instructions ``delta`` on repeat, the
    branch among them, ``names`` the operand addresses of the one mapped to the other's,
    ``span`` the range of the chain's bytes matched; else None."""
    delta = (side[0] - closing.side[0]) & 0xFFFF
    if not delta or (side[1] - side[0]) & 0xFFFF != (closing.side[1] - closing.side[0]) & 0xFFFF:
        return None
    names, low = {}, None
    for p in reversed(closing.path):
        q = (p + delta) & 0xFFFF
        if image[q] != image[p]:
            break
        mode, size = OPCODES[image[p]][1], length(image[p])
        ours = int.from_bytes(bytes(image[(p + k) & 0xFFFF] for k in range(1, size)), "little")
        theirs = int.from_bytes(bytes(image[(q + k) & 0xFFFF] for k in range(1, size)), "little")
        if mode == "rel" and ours != theirs:
            break
        if mode not in _NO_DATA:
            if names.get((mode, ours), theirs) != theirs:
                break
            names[(mode, ours)] = theirs
        low = p
    if low is None:
        return None
    return names, range(low, (closing.path[-1] + 2) & 0xFFFF), delta


def mapped(loc, names, span, delta):
    """The location of a copy (:func:`copy_of`) analogous to ``loc``: a byte an operand of
    the chain names (through an index, the byte at that index; through a pointer, the
    pointer's bytes) the copy's, a byte of the chain's own instructions the copy's, any
    other the same."""
    if loc >= REG:
        return loc
    best = None
    for (mode, at), theirs in names.items():
        wrap = 0xFF if mode.startswith("zp") or mode in ("indx", "indy") else 0xFFFF
        reach = 0x100 if mode in INDEXED else 2 if mode in ("indx", "indy", "ind") else 1
        off = (loc - at) & wrap
        if loc <= wrap and off < reach and (best is None or off < best[0]):
            best = (off, (theirs + off) & wrap)
    if best is not None:
        return best[1]
    return (loc + delta) & 0xFFFF if loc in span else loc
