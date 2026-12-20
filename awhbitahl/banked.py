"""Exact repeated-call certificates over port-selected memory windows."""

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field, replace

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


def identity(state, pc, machine, volatile):
    """Identity of the entry, registers, RAM, mapping and independent volatile spans."""
    m = components.machine(state)
    image = hashlib.sha256(bytes(m.memory))
    image.update(bytes((m.x, m.y, m.sp, m.p, machine.pull)))
    image.update(repr((pc, sorted(map(tuple, volatile)), sorted(machine.io.items()))).encode())
    for key, rom in sorted(machine.roms.items()):
        image.update(repr((key, len(rom))).encode())
        image.update(bytes(rom))
    return image.hexdigest()


def window(windows, bank, addr):
    """Whether a banked address is in one of the map's overlay or output ranges."""
    return any(
        b == bank and lo <= addr < lo + (n if isinstance(n, int) else len(n))
        for (b, lo), n in windows.items()
    )


def _operands(rows):
    """The bus byte and indexed pair at each mapped operand and effective address."""
    values, bases = set(), set()
    for pc, store, bank, slot, addr, v, op, base in rows:
        key = (pc, store, bank, slot, addr)
        values.add((*key, v))
        if facts.INDEXES[op] and (facts.N_ACC[op] < 3 or slot >= 2):
            index = addr if facts.POINTS_X[op] else (addr - base) & int(facts.WRAP[op])
            bases.add((*key, base, index))
    return values, bases


def _pairs(bases):
    out = defaultdict(set)
    for *key, base, index in bases:
        out[tuple(key)].add((base, index))
    return {k: frozenset(v) for k, v in out.items()}


def part(state, pc, volatile, machine, limit, count):
    """One banked start state's certificate including its exact mapped provenance."""
    _, result = _orbit(state, pc, volatile, machine, limit, count)
    n, repeat, parts, banks, edges, _, fetches, *_, (_, rows, jumps) = result
    values, bases = _operands(rows)
    at = {(q, w, b, a) for q, w, b, _, a, _ in values}
    proof = {"entry": pc, "method": "banked", "calls": n, "repeat": repeat}
    if parts is not None:
        proof.update(method="banked-composed", cut=machine.cut, repeats=list(parts))
    acc = _group((q, w, a) for q, w, _, a in at)
    fetched = _group((addr, value) for addr, _, value in fetches)
    proof["form"] = "banked"
    proof["start"] = identity(state, pc, machine, volatile)
    proof["own"] = {
        "edges": sorted(edges),
        "fetches": {a: sorted(v) for a, v in fetched.items()},
        "cells": {},
        "live": [],
        "dead": [],
        "bank_pc": sorted(banks),
        "bank_access": sorted(at),
        "bank_fetch": sorted(fetches),
        "bank_value": sorted(values),
        "bank_base": sorted(bases),
        "bank_jump": sorted(jumps),
    }
    return facts.Facts(
        fetches={a: tuple(sorted(v)) for a, v in fetched.items()},
        outputs=frozenset((b, a) for _, w, b, a in at if w and window(machine.io, b, a)),
        accesses=acc,
        states=(acc,),
        edges=frozenset(edges),
        executed=frozenset(q for q, _ in banks),
        proven={pc: "certificate"},
        certificates=(proof,),
        banks=_group(banks),
        bank_accesses=_group(at),
        bank_fetches=_group(fetches),
        bank_values=_group(values),
        bank_bases=_pairs(bases),
        bank_jumps=_group(jumps),
    )


def certify(states, pc, volatile, machine, limit, calls):
    """Join exact orbits or finite prefixes, preserving bank-specific observations."""
    states = list(states)
    counts = [calls] * len(states) if calls is None or isinstance(calls, int) else list(calls)
    if len(states) != len(counts) or not states:
        raise ValueError("expected one count per start and at least one start")
    volatile = list(volatile)
    return facts.joined(
        part(state, pc, volatile, machine, limit, count)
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
    n, repeat, _, banks, _, accesses, fetches, _, _, _, cycles, (logs, _, _) = result
    return Measurement(
        n, repeat, cycles, _group(accesses), _group(fetches), frozenset(q for q, _ in banks), logs
    )


def omitted(song, syn):
    """Synthetic stores without a certified store in that mapping or an output device."""
    held = {(b, a) for (_, w, b), at in song.bank_accesses.items() if w for a in at}
    held.update(syn.outputs)
    return {
        (q, b, a)
        for (q, w, b), at in syn.bank_accesses.items()
        if w
        for a in at
        if (b, a) not in held
    }


def join(song, syn):
    """Join bank-qualified witnesses, projecting only the retained accesses."""
    skip = omitted(song, syn)
    mapped = facts.merge(song.bank_accesses, syn.bank_accesses)
    accesses = [
        (q, w, b, a)
        for (q, w, b), at in mapped.items()
        for a in at
        if not w or (q, b, a) not in skip
    ]

    def retained(left, right):
        if left is None or right is None:
            return None
        return {
            k: vs
            for k, vs in facts.merge(left, right).items()
            if not k[1] or (k[0], k[2], k[4]) not in skip
        }

    fetched = facts.merge(song.bank_fetches, syn.bank_fetches)
    return replace(
        song,
        executed=song.executed | syn.executed,
        edges=song.edges | syn.edges,
        banks=facts.merge(song.banks, syn.banks),
        bank_fetches=fetched,
        bank_jumps=facts.merge(song.bank_jumps or {}, syn.bank_jumps or {}),
        bank_values=retained(song.bank_values, syn.bank_values),
        bank_bases=retained(song.bank_bases, syn.bank_bases),
        bank_accesses=_group(accesses),
        fetches=_group((a, v) for (a, _), vs in fetched.items() for v in vs),
        accesses=_group((q, w, a) for q, w, _, a in accesses),
        outputs=song.outputs | syn.outputs,
    )
