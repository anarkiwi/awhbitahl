"""Adapt a host's page tables for banked certification."""

from itertools import groupby

from awhbitahl.banked import Map


def from_pages(*, configs, rom, lut=range(8), pull=0x1F, mask=7, dir=0, data=1):
    """Build a Map from page tables (RAM 0, ROM 1, output 2).

    The lookup table maps effective port bits to rows of configs. ROM
    pages read from the same addresses in the supplied image.
    """
    if (dir, data, mask) != (0, 1, 7) or len(lut) != 8:
        raise ValueError("expected a three-bit port at $00/$01")
    rom = bytes(rom)
    if len(rom) != 65536:
        raise ValueError("expected a 64 KiB ROM image")
    roms, io = {}, {}
    for bank, index in enumerate(lut):
        if not 0 <= index < len(configs):
            raise ValueError("invalid bank configuration index")
        row = bytes(configs[index])
        if len(row) != 256 or max(row) > 2 or row[0]:
            raise ValueError("invalid page map")
        start = 0
        for kind, pages in groupby(row):
            end = start + 256 * sum(1 for _ in pages)
            if kind == 1:
                roms[bank, start] = rom[start:end]
            elif kind == 2:
                io[bank, start] = end - start
            start = end
    return Map(roms=roms, io=io, pull=pull)
