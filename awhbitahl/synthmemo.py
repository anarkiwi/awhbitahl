"""What synth's passes share: each side's search steps, needs and taints, reused in a later
pass only where everything a step read is unchanged (docs/synth.md, *Reuse across passes*).

A pass differs from the one before only in the domain's played-dependent fields; a step
notes each address it asks the domain about, and its taints' run bytes."""

import collections
import copy
import sys
from typing import NamedTuple

import numpy as np

#: The domain fields a pass's played bytes change; the rest must match for any reuse.
PLAYED = ("stored", "held", "song", "init", "fixed", "kept")
#: The bytes of run results :class:`Runs` keeps at most.
RUN_BYTES = 32 << 20
#: The parts of a step's inputs, as :attr:`Memo.misses` names them.
INPUTS = ("need", "closings", "registers")
#: The fields that hold for every pass of one synth.
FIXED = (
    "loaded",
    "written",
    "reach",
    "volatile",
    "storable",
    "targets",
    "constant",
    "code",
    "pointers",
    "owned",
)


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return a is None and b is None or (a is not None and b is not None and np.array_equal(a, b))
    return a == b


def changed(old, new):
    """The addresses whose played-dependent answers differ between domains ``old`` and
    ``new``, or None where a field every pass shares differs (nothing then reused)."""
    if not all(_same(getattr(old, f), getattr(new, f)) for f in FIXED):
        return None
    out = old.song != new.song
    for field in ("stored", "fixed"):
        out[sorted(set(getattr(old, field)) ^ set(getattr(new, field)))] = True
    for field in ("held", "init", "kept"):
        a, b = getattr(old, field) or {}, getattr(new, field) or {}
        out[[k for k in set(a) | set(b) if a.get(k) != b.get(k)]] = True
    return out


def variable(dom):
    """The mask of ``dom``'s variable bytes (:meth:`~awhbitahl.synthdomain.Domain.variable`)."""
    out = np.zeros(0x10000, bool)
    for r in dom.variable():
        out[r.start : r.stop] = True
    return out


def answer(dom, a, query):
    """``dom``'s answer to ``query`` (as :class:`Watched` notes it) of address ``a``."""
    name, *args = query
    if name == "song":
        return bool(dom.song[a])
    if name == "init":
        return a in dom.init
    if name == "values":
        return tuple(dom.values(a, *args))
    return getattr(dom, name)(a, *args)


class _Asked:
    """A played-dependent field whose lookups note the address and answer."""

    def __init__(self, watched, name):
        self.watched, self.name = watched, name

    def __getitem__(self, a):
        if self.name != "song":
            raise TypeError(f"{self.name} is read unwatched")
        return self.watched.ask(a, ("song",))

    def __contains__(self, a):
        return self.watched.ask(a, (self.name,))


class Watched:
    """A :class:`~awhbitahl.synthdomain.Domain` noting each played-dependent answer a search
    asks in ``asked`` (``{address: {query: answer}}``); other uses of those fields raise."""

    def __init__(self, dom, asked):
        self.dom, self.asked = dom, asked

    def __getattr__(self, name):
        if name in PLAYED or name == "variable":
            raise AttributeError(f"{name} is read unwatched")
        return getattr(self.dom, name)

    def ask(self, a, query):
        """``dom``'s answer to ``query`` of ``a``, noted."""
        a = int(a)
        got = answer(self.dom, a, query)
        self.asked.setdefault(a, {})[query] = got
        return got

    @property
    def song(self):
        return _Asked(self, "song")

    @property
    def init(self):
        return _Asked(self, "init")

    def values(self, a, cur, bits):
        return list(self.ask(a, ("values", cur, bits)))

    def holds(self, a, v):
        return self.ask(a, ("holds", v))

    def kind(self, a):
        return self.ask(a, ("kind",))


def signature(src):
    """What a source's situations are made of: its label, and a synthetic call's state."""
    if hasattr(src, "state_regs"):
        return ("call", src.label, bytes(src.mem), tuple(src.state_regs))
    return ("source", src.label)


class Step(NamedTuple):
    """One side's search in one round: its inputs (need, the closings it carries from and
    the entry registers), the sources from ``start`` it searched (``window``, ``accepted``
    where the last gave a run; ``every`` all of them where a closing was carried over them),
    the domain's answers it asked, its taints (``{(source, class): (bytes read, taint)}``),
    what it found, the search after it and the registers it left."""

    inputs: tuple
    start: int
    window: tuple
    accepted: bool
    every: object
    asked: dict
    read: dict
    found: tuple
    after: object
    regs: dict


def run_bytes(_key, got):
    """The bytes of a kept run: its trace and access log."""
    return got[0].nbytes + got[1].nbytes


def _held(obj):
    """The bytes ``obj`` holds alone: a tuple with its items, an integer the interpreter does
    not share."""
    if isinstance(obj, tuple):
        return sys.getsizeof(obj) + sum(map(_held, obj))
    return sys.getsizeof(obj) if isinstance(obj, int) and not -5 <= obj <= 256 else 0


def way_bytes(key, got):
    """The bytes a kept way holds alone: its key with its registers and changes, and its edges
    (the situation its key names is shared)."""
    return sys.getsizeof(key) + _held(key[1:3]) + _held(got)


class Runs:
    """Results by key, the least recently used dropped past ``limit`` bytes as ``weigh``
    counts them (``weigh(key, result)``)."""

    def __init__(self, limit=RUN_BYTES, weigh=run_bytes):
        self.limit, self.size, self.kept = limit, 0, collections.OrderedDict()
        self.hits = self.misses = 0
        self.weigh = weigh

    def get(self, key, compute):
        """``compute()``'s result for ``key``, its arrays read-only."""
        if key in self.kept:
            self.hits += 1
            self.kept.move_to_end(key)
            return self.kept[key]
        self.misses += 1
        got = compute()
        for a in got:
            if isinstance(a, np.ndarray):
                a.flags.writeable = False
        self.kept[key] = got
        self.size += self.weigh(key, got)
        while self.size > self.limit and len(self.kept) > 1:
            self.size -= self.weigh(*self.kept.popitem(last=False))
        return got


class Memo:
    """Steps, needs, taints, runs, ways (:func:`awhbitahl.synth._way`), handlers' stores
    (:func:`awhbitahl.synth._stores_of`), stored bits (``solved``, by their inputs) and the
    ``covers`` of needs alike (:func:`awhbitahl.synth._need`) of one synth, kept from each pass
    for the next."""

    def __init__(self):
        self.runs, self.handlers, self.solved = Runs(), {}, {}
        self.ways = Runs(weigh=way_bytes)
        self.steps, self.next, self.needs, self.taints = {}, {}, {}, {}
        self.dom, self.diff, self.at, self.chained, self.copies = None, None, {}, {}, {}
        self.covers = {}
        self.variable, self.varied = None, None
        self.reused, self.searched, self.misses = [], [], []

    def begin(self, dom):
        """Start a pass over domain ``dom``: the last pass's steps kept where reusable."""
        diff = None if self.dom is None else changed(self.dom, dom)
        mask = variable(dom)
        if diff is None:
            self.steps, self.taints, self.handlers = {}, {}, {}
        else:
            self.steps, self.varied = self.next, mask != self.variable
        self.variable = mask
        self.dom, self.diff, self.next, self.at, self.chained = dom, diff, {}, {}, {}
        self.reused.append(set())
        self.searched.append(set())
        self.misses.append(collections.Counter())

    def need(self, key, compute):
        """The need of ``key`` (its side and what of the code it reads), computed once."""
        if key not in self.needs:
            self.needs[key] = compute()
        return self.needs[key]

    def solve(self, key, compute):
        """A copy of ``compute()``'s proof (a dict: stored bits or unreachable sides) for ``key``,
        solved once."""
        if key not in self.solved:
            self.solved[key] = compute()
        return dict(self.solved[key])

    def copy(self, key, compute):
        """Whether closing ``key[0]`` is copied by side ``key[1]``, computed once."""
        if key not in self.copies:
            self.copies[key] = compute()
        return self.copies[key]

    def reuse(self, side, inputs, sources, retaint):
        """``(step, more)``: the step of ``side`` the last pass took with ``inputs`` over the
        same ``sources`` (signatures) where every earlier step of it was reused and every
        answer and taint it read (``retaint(source, class)`` the taint now) is unchanged,
        ``more`` where it found nothing and ``sources`` has more to search; else
        ``(None, False)``."""
        j = self.at.get(side, 0)
        self.at[side] = j + 1
        prior = self.steps.get(side, ())
        if not self.chained.get(side, True) or j >= len(prior):
            self.misses[-1]["earlier step" if j < len(prior) else "new step"] += 1
            self.chained[side] = False
            return None, False
        step = prior[j]
        why = [n for n, a, b in zip(INPUTS, step.inputs, inputs) if a != b]
        end = step.start + len(step.window)
        if step.every is not None and step.every != sources:
            why.append("carried sources")
        elif sources[step.start : end] != step.window:
            why.append("sources")
        if not why:
            why = self._asked(step, retaint)
        self.chained[side] = not why
        if why:
            self.misses[-1].update(why)
            return None, False
        more = not step.accepted and len(sources) > end
        if more:
            self.misses[-1]["more sources"] += 1
            return step, True
        self.next.setdefault(side, []).append(step)
        self.reused[-1].add(side)
        return step, False

    def _asked(self, step, retaint):
        """Why ``step``'s answers or taints differ now, as a list."""
        for a, queries in step.asked.items():
            if a < 0x10000 and self.diff[a]:
                for q, got in queries.items():
                    if answer(self.dom, a, q) != got:
                        return [f"{q[0]} ${a:04X}"]
        for (sig, cls), (reads, got) in step.read.items():
            if self.varied[reads].any():
                now = retaint(sig, cls)
                if now is None or now.get(step.after.side[0], {}) != got:
                    return ["taint"]
        return []

    def keep(self, side, step):
        """Note ``side``'s step taken this pass."""
        self.chained[side] = False
        self.next.setdefault(side, []).append(step)
        self.searched[-1].add(side)

    def taint(self, key, compute):
        """The taint of situation ``key`` over the variable bytes it reads, computed once."""
        if key not in self.taints:
            self.taints[key] = compute()
        return self.taints[key]


def snapshot(search):
    """A copy of ``search`` sharing its context and need."""
    return copy.deepcopy(search, {id(search.ctx): search.ctx, id(search.need): search.need})


def frozen(regs):
    """Entry registers ``{loc: values}`` as a comparable value."""
    return frozenset((k, frozenset(v)) for k, v in regs.items())
