"""Exact repeated-call certificates over port-selected memory windows."""

from collections import defaultdict
from dataclasses import dataclass, field

from tqdm import tqdm

from awhbitahl import components, facts
from awhbitahl._native import bank_orbit  # pylint: disable=no-name-in-module


@dataclass(frozen=True)
class Map:
    """ROM bytes and output-only I/O lengths by (effective bank, start address)."""

    roms: dict = field(default_factory=dict)
    io: dict = field(default_factory=dict)
    pull: int = 0x1F


def _group(rows):
    out = defaultdict(set)
    for *key, value in rows:
        out[key[0] if len(key) == 1 else tuple(key)].add(value)
    return {k: frozenset(v) for k, v in out.items()}


def _part(state, pc, volatile, machine, limit, count):
    m = components.machine(state)
    try:
        n, repeat, banks, edges, at, fetches = bank_orbit(
            bytes(m.memory),
            (m.a, m.x, m.y, m.sp, m.p),
            machine.pull,
            pc,
            machine.roms,
            machine.io,
            volatile,
            facts.MAX_CYCLES,
            limit if count is None else count,
            count is None,
        )
    except RuntimeError as exc:
        raise facts.Unproven(f"entry ${pc:04X}: {exc}") from exc
    acc = _group((q, w, a) for q, w, _, a in at)
    return facts.Facts(
        accesses=acc,
        states=(acc,),
        edges=frozenset(edges),
        executed=frozenset(q for q, _ in banks),
        proven={pc: "certificate"},
        certificates=({"entry": pc, "method": "banked", "calls": n, "repeat": repeat},),
        banks=_group(banks),
        bank_accesses=_group(at),
        bank_fetches=_group(fetches),
    )


def certify(states, pc, volatile, machine, limit, calls):
    """Join exact orbits or finite prefixes, preserving bank-specific observations."""
    states = list(states)
    counts = [calls] * len(states) if calls is None or isinstance(calls, int) else list(calls)
    if len(states) != len(counts) or not states:
        raise ValueError("expected one count per start and at least one start")
    volatile = list(volatile)
    return facts.joined(
        _part(state, pc, volatile, machine, limit, count)
        for state, count in tqdm(
            zip(states, counts), total=len(states), desc="banked", unit="state"
        )
    )
