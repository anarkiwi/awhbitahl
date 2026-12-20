"""Exact repeated-call certificates over port-selected memory windows."""

from collections import defaultdict
from dataclasses import dataclass, field

from tqdm import tqdm

from awhbitahl import components, facts
from awhbitahl import trace as traces
from awhbitahl._native import bank_orbit  # pylint: disable=no-name-in-module


@dataclass(frozen=True)
class Map:
    """ROM bytes and output-only I/O lengths by (effective bank, start address)."""

    roms: dict = field(default_factory=dict)
    io: dict = field(default_factory=dict)
    pull: int = 0x1F
    cut: int | None = None


def _group(rows):
    out = defaultdict(set)
    for *key, value in rows:
        out[key[0] if len(key) == 1 else tuple(key)].add(value)
    return {k: frozenset(v) for k, v in out.items()}


def _orbit(
    state,
    pc,
    volatile,
    machine,
    limit,
    count,
    lift=False,
    *,
    max_cycles=facts.MAX_CYCLES,
    trace_calls=None,
):
    m = components.machine(state)
    try:
        return (m.sp - 2) & 255, bank_orbit(
            bytes(m.memory),
            (m.a, m.x, m.y, m.sp, m.p),
            machine.pull,
            pc,
            machine.roms,
            machine.io,
            volatile,
            max_cycles,
            limit if count is None else count,
            count is None,
            lift,
            machine.cut if trace_calls is None else None,
            trace_calls,
        )
    except RuntimeError as exc:
        raise facts.Unproven(f"entry ${pc:04X}: {exc}") from exc


def trace(state, pc, machine, volatile=(), limit=facts.LIMIT):
    """Certify a repeated entry and return the banked lifter's trace fields."""
    sp, result = _orbit(state, pc, list(volatile), machine, limit, None, lift=True)
    _, _, _, banks, edges, accesses, _, heights, ports, writes, *_ = result
    page = _group((q, a) for q, _, _, a in accesses if 0x100 <= a < 0x200)

    def values(rows):
        return {key: sorted(v) for key, v in _group(rows).items()}

    return traces.Facts(
        starts=sorted(_group(banks)),
        edges=sorted(edges),
        heights=values(heights),
        banks=values(banks),
        writes=values(writes),
        entry_port={pc: sorted(map(list, ports))},
        entry_sp={pc: [sp]},
        page1={q: [min(v), max(v)] for q, v in page.items()},
    )


def _part(state, pc, volatile, machine, limit, count):
    _, result = _orbit(state, pc, volatile, machine, limit, count)
    n, repeat, parts, banks, edges, at, fetches, *_ = result
    proof = {"entry": pc, "method": "banked", "calls": n, "repeat": repeat}
    if parts is not None:
        proof.update(method="banked-composed", cut=machine.cut, repeats=list(parts))
    acc = _group((q, w, a) for q, w, _, a in at)
    return facts.Facts(
        accesses=acc,
        states=(acc,),
        edges=frozenset(edges),
        executed=frozenset(q for q, _ in banks),
        proven={pc: "certificate"},
        certificates=(proof,),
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


@dataclass(frozen=True)
class Measurement:
    """A whole-state orbit or prefix and its ordered data accesses per traced call."""

    calls: int
    repeat: int | None
    cycles: int
    accesses: dict
    fetches: dict
    starts: frozenset
    logs: list


def measure(state, pc, machine, limit, max_cycles=facts.MAX_CYCLES, trace_calls=0):
    """Run up to ``limit`` calls, stopping at a repeat. ``calls`` counts completed
    calls. ``repeat`` names the earlier call index, or None at an open prefix.
    Keep the first ``trace_calls`` logs as ``pc << 17 | store << 16 | addr`` keys."""
    _, result = _orbit(
        state, pc, (), machine, limit, None, max_cycles=max_cycles, trace_calls=trace_calls
    )
    n, repeat, _, banks, _, accesses, fetches, _, _, _, cycles, logs = result
    return Measurement(
        n, repeat, cycles, _group(accesses), _group(fetches), frozenset(q for q, _ in banks), logs
    )
