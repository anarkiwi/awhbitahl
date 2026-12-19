"""The low-level layouts the package shares: the flat address space, the native value
bitsets, access and edge keys, register locations, per-opcode tables and the first repeat
of rows."""

import numpy as np
from cloudchaymber.flow.memory import INDEXED
from cloudchaymber.flow.semantics import REGISTERS as REGISTER_NAMES
from cloudchaymber.isa import OPCODES, RMW_MNEMONICS, STATUS_BITS

from awhbitahl.native import REG, periods_of

__all__ = [
    "FLAG_BITS",
    "INDEXES",
    "NO_DATA",
    "N_ACC",
    "REGISTER_NAMES",
    "ROOT_REGS",
    "STATE_REGS",
    "STATUS_BITS",
    "TAINT_REGS",
    "access_fields",
    "access_key",
    "access_keys",
    "accesses_of",
    "bitsets",
    "byte_sets",
    "edge_key",
    "edges_of",
    "first_repeat",
    "flat",
]

#: Each flag's bit in P, by its lower-case name.
FLAG_BITS = {REGISTER_NAMES[i].lower(): bit for i, bit in STATUS_BITS}
#: The register indices that carry state from one call into the next: X, Y and the flags but B.
STATE_REGS = (1, 2, *(i for i, _ in STATUS_BITS))
#: Location (:data:`~awhbitahl.native.REG` + index) of each of :data:`STATE_REGS` by its name.
ROOT_REGS = {REGISTER_NAMES[i]: REG + i for i in STATE_REGS}
#: Per location of :data:`STATE_REGS`, ``(register, bit of P)`` with lower-case names.
TAINT_REGS = {
    REG + i: ("p", dict(STATUS_BITS)[i]) if i in dict(STATUS_BITS) else (name.lower(), None)
    for i, name in ((i, REGISTER_NAMES[i]) for i in STATE_REGS)
}
#: Addressing modes whose operand names no data byte.
NO_DATA = ("imm", "impl", "acc", "rel")


def flat(image):
    """``image``'s address space as bytes."""
    return bytes(image)[:0x10000]


def bitsets(raw):
    """bool ``[n, 256]``: the rows of the 32-byte little-endian value bitsets ``raw``."""
    return np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little").reshape(-1, 256)


def byte_sets(raw):
    """Per 32-byte value bitset of ``raw``, the set of byte values it holds."""
    return [set(np.flatnonzero(b).tolist()) for b in bitsets(raw)]


def access_key(pc, store, addr):
    """The access key ``pc << 17 | store << 16 | addr`` (ints or integer arrays)."""
    return pc << 17 | store << 16 | addr


def access_fields(keys):
    """``(pc, store, addr)`` of access keys ``keys`` (:func:`access_key`)."""
    return keys >> 17, keys >> 16 & 1, keys & 0xFFFF


def access_keys(accesses):
    """The access keys of ``{(pc, store): addresses}`` ``accesses``, in its order."""
    return [access_key(pc, store, a) for (pc, store), at in accesses.items() for a in at]


def accesses_of(keys):
    """``{(pc, store): frozenset of addresses}`` of integer array ``keys`` (:func:`access_key`)."""
    out = {}
    for q, store, a in zip(*(f.tolist() for f in access_fields(keys))):
        out.setdefault((q, bool(store)), set()).add(a)
    return {k: frozenset(v) for k, v in out.items()}


def edge_key(a, b):
    """The edge key ``a << 16 | b`` (ints or integer arrays)."""
    return a << 16 | b


def edges_of(keys):
    """The ``(a, b)`` pairs of integer array ``keys`` (:func:`edge_key`), in order."""
    return list(zip((keys >> 16).tolist(), (keys & 0xFFFF).tolist()))


def _per_op():
    """Per opcode: the data accesses the native core logs per execution (pointer bytes
    first), and whether its mode indexes or points."""
    n, ix = np.zeros(256, np.int64), np.zeros(256, bool)
    for op in range(256):
        mn, mode = OPCODES[op]
        data = 2 if mn in RMW_MNEMONICS else 1
        if mode in ("indx", "indy"):
            n[op] = 2 + data
        elif mode in ("zp", "zpx", "zpy", "abs", "absx", "absy"):
            n[op] = data
        ix[op] = mode in INDEXED or mode in ("indx", "indy")
    return n, ix


N_ACC, INDEXES = _per_op()


def first_repeat(rows):
    """``(mu, lam)``: the first row ``mu + lam`` of uint8 ``rows`` equal to an earlier row
    ``mu``, or None (:func:`~awhbitahl.native.periods_of` over every column)."""
    rows = np.ascontiguousarray(rows)
    return periods_of(rows, [list(range(rows.shape[1]))])[0][0]
