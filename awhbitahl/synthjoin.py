"""The song facts joined with a pass's accepted runs, each run added once, and the part of them
a side's need reads (docs/synth.md, *Fixpoint*)."""

import numpy as np
from cloudchaymber import frontier as FR
from cloudchaymber.isa import OPCODES

from awhbitahl.synthconstant import preceding
from awhbitahl.synthdomain import accesses_of

#: The opcodes that set the decimal flag.
_DECIMAL = frozenset(op for op, (mn, _) in OPCODES.items() if mn == "SED")


class Joined:
    """The ``accesses``, ``executed``, ``edges`` and ``fetches`` of the song facts ``song`` of
    ``image`` with every one of the runs added (:meth:`add`), as synth's frontier and proofs
    take them, and ``before`` the instructions run just before each
    (:func:`~.synthconstant.preceding`)."""

    def __init__(self, song, image):
        self.image = image
        self.accesses, self.fetches = dict(song.accesses), dict(song.fetches)
        self.executed, self.edges = frozenset(song.executed), frozenset(song.edges)
        self.before, self.count = preceding(self.edges), 0
        self._decimal = self._deciding(self.executed)
        self._read = np.zeros(0x10000, bool)
        for at in song.accesses.values():
            self._read[list(at)] = True
        ran = np.fromiter(song.executed, np.int64, len(song.executed))
        for k in range(3):
            self._read[(ran + k) & 0xFFFF] = True

    def add(self, runs):
        """Add the facts of each of ``runs`` past the first :attr:`count`, those added so far. A
        byte the song set reads but does not bound stays unbound in ``fetches``."""
        new, self.count = runs[self.count :], len(runs)
        if not new:
            return
        for got in new:
            for k, at in got.accesses.items():
                self.accesses[k] = self.accesses.get(k, frozenset()) | at
            for a, v in got.fetches.items():
                if a in self.fetches or not self._read[a]:
                    self.fetches[a] = tuple(sorted({*self.fetches.get(a, ()), *v}))
        self.fetches = dict(sorted(self.fetches.items()))
        ran = frozenset().union(*(got.executed for got in new))
        self._decimal |= self._deciding(ran - self.executed)
        self.executed |= ran
        self.take(frozenset().union(*(got.edges for got in new)))

    def _deciding(self, ran):
        """The instructions of ``ran`` that set the decimal flag."""
        return {q for q in ran if self.image[q] in _DECIMAL}

    def take(self, edges):
        """Add ``edges`` alone."""
        self.edges |= edges
        preceding(edges, self.before)

    def needing(self, side):
        """``(executed, edges, fetches)`` as :func:`cloudchaymber.frontier.need` reads them for
        ``side``: the edges into each instruction its chain may hold, back over single
        predecessors; the executed instructions holding a byte one of those names or is made
        of, with those setting the decimal flag; and the values fetched at such bytes."""
        chain, edges, at = set(), set(), side[0]
        while at not in chain:
            chain.add(at)
            into = self.before.get(at, ())
            edges.update((p, at) for p in into)
            if len(into) != 1:
                break
            (at,) = into
        named = {(q + k) & 0xFFFF for q in chain for k in range(3)}
        for q in chain:
            lo, hi = self.image[(q + 1) & 0xFFFF], self.image[(q + 2) & 0xFFFF]
            named |= {lo, (lo + 1) & 0xFF, lo | hi << 8}
        ran = {(a - k) & 0xFFFF for a in named for k in range(3)} & self.executed
        fetched = {a: self.fetches[a] for a in sorted(named & self.fetches.keys())}
        return frozenset(ran | self._decimal), frozenset(edges), fetched


def operands(image, sides, targets):
    """``{(branch, target): ((address, value), ...)}`` of the sides of ``sides`` a patched ``JMP``
    or ``JSR`` of ``targets`` takes: what each byte of its operand holds then."""
    return {
        (q, t): (((q + 1) & 0xFFFF, t & 0xFF), ((q + 2) & 0xFFFF, t >> 8))
        for q, t, *_ in sides
        if t in targets.get(q, ()) and OPCODES[image[q]][1] == "abs"
    }


def _inputs(joined, args):
    """What of ``joined`` and the proofs' arguments ``args`` a kept proof depends on besides what
    every proof of one synth shares; its loads' reads last."""
    fetches = frozenset(args["fetches"].items())
    stored, fixed = frozenset(args["stored"]), frozenset(args["fixed"])
    reads = frozenset(args["reads"].items())
    return joined.executed, joined.edges, fetches, stored, fixed, reads


def held(joined, pc, args, start, targets, memo):
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    """The stored bits (:func:`cloudchaymber.frontier.stored_bits`) of the code of ``joined`` from
    ``pc`` by its reads and writes, the bounds starting from the bits ``start``."""
    writes = accesses_of(joined, True)
    key = ("held", *_inputs(joined, args), frozenset(writes.items()), frozenset(start.items()))
    return memo.solve(
        key,
        lambda: FR.stored_bits(
            joined.image,
            joined.executed,
            joined.edges,
            [pc],
            **args,
            writes=writes,
            start=start,
            targets=targets,
            kept=memo.proofs,
        ),
    )


def unreachable(joined, pc, args, bits, asked, targets, memo):
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    """``{(branch, target): why}``: the sides ``asked`` no path from ``pc`` takes, by
    :func:`cloudchaymber.frontier.unreachable` with the stored bits ``bits``, and those a
    patched ``JMP`` or ``JSR`` would take where an operand byte holds what its stored bits never
    let it: :func:`cloudchaymber.frontier.stored_bits` by the code alone, no certified reads or
    writes taken, so a dominating guard of the table's index bounds it. They hold at least
    the image's byte, so a side asking only for those is left out."""
    only = frozenset(f[:2] for f in asked)
    key = _inputs(joined, args)
    proof = memo.solve(
        ("unreachable", *key, frozenset(bits.items()), only),
        lambda: FR.unreachable(
            joined.image,
            joined.executed,
            joined.edges,
            [pc],
            held=bits,
            **args,
            only=only,
            targets=targets,
            kept=memo.proofs,
        ),
    )
    asks = {
        side: at
        for side, at in operands(joined.image, asked, targets).items()
        if any(a in args["stored"] and joined.image[a] != v for a, v in at)
    }
    if asks:
        bound = memo.solve(
            ("bound", *key[:-1]),
            lambda: FR.stored_bits(
                joined.image,
                joined.executed,
                joined.edges,
                [pc],
                **{**args, "reads": None},
                targets=targets,
                kept=memo.proofs,
            ),
        )
        proof.update(unheld(asks, bound))
    return proof


def unheld(asks, bits):
    """``{side: why}`` of the ``asks`` (:func:`operands`) with a byte whose bits in ``bits`` leave
    out its value."""
    out = {}
    for side, at in asks.items():
        for a, v in at:
            if a in bits and not bits[a] >> v & 1:
                out[side] = f"operand ${a:04X} never holds ${v:02X}"
                break
    return out
