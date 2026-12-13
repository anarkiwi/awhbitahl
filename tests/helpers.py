"""Helpers shared by the tests: programs assembled into 64 KiB images."""

import numpy as np
from jennings.acme import assemble
from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU

#: The test programs' I/O block: their device registers and inputs live here.
IO = range(0xB000, 0xC000)


def _addrs(addr, size):
    return [(addr + i) & 0xFFFF for i in range(size)]


def assemble_block(asm, mem, statements, org, labels, refs=None):
    """Assemble ``statements`` with ``asm`` into ``mem`` from ``org``: the address after them.
    A ``name:`` statement sets ``labels[name]`` to the next address; with ``refs``, each other
    statement is first formatted by ``str.format_map(refs)``."""
    pc = org
    for st in statements:
        if st.endswith(":"):
            labels[st[:-1]] = pc
            continue
        code = asm.assemble(st if refs is None else st.format_map(refs), pc)
        assert code is not None, st
        mem[pc : pc + len(code)] = code
        pc += len(code)
    return pc


def poke(mem, values):
    """Set ``mem[addr]`` for each ``{"m<hex addr>": value}`` of ``values`` (any one-character
    prefix)."""
    for addr, val in values.items():
        mem[int(addr[1:], 16)] = val


def assemble_image(statements, org=0x0800, **mem):
    """Address-space ``uint8`` memory with ``statements`` assembled from ``org`` and ``m<addr>=value``
    bytes poked: ``(mem, labels)``. A ``name:`` statement labels the next address, and
    ``labels["end"]`` is the address after the code."""
    labels, out = {}, np.zeros(0x10000, np.uint8)
    labels["end"] = assemble_block(Assembler(MPU()), out, statements, org, labels)
    poke(out, mem)
    return out, labels


def image(src, ram=None):
    """Address-space RAM with ``src`` (ACME, ``* = $1000`` prepended) assembled at ``$1000``."""
    out, syms = assemble("* = $1000\n" + src, cpu="6510")
    ram = bytearray(0x10000) if ram is None else bytearray(ram)
    ram[0x1000 : 0x1000 + len(out)] = out
    return ram, syms


#: Two independent counters, of periods 3 and 5, for :func:`image`.
COUNTERS = """
    inc c3
    lda c3
    cmp #3
    bne +
    lda #0
    sta c3
+   dec c5
    bpl +
    lda #4
    sta c5
+   rts
c3 !byte 0
c5 !byte 4
"""
