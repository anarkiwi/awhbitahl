"""awhbitahl's native drivers over a jennings MPU (:mod:`awhbitahl._native`).

:class:`MPU` is a ``jennings.devices.mpu6502.NativeMPU`` with the orbit and certification
drivers: each runs the MPU's registers and memory layout (``save_state(ram=False)``) over
the memory's own RAM and gives the MPU back the state it leaves (``load_state``), the memory's
hooks running as on the MPU (docs/native.md); everything else is the MPU's own.
"""

from jennings.devices.mpu6502 import Cancel as _JenningsCancel
from jennings.devices.mpu6502 import NativeMPU
from jennings.memory import NativeMemory

from awhbitahl import cost

# pylint: disable-next=import-error,no-name-in-module
from awhbitahl._native import (
    BASE,
    CONST,
    MAX_FORKS,
    MAX_SEGMENTS,
    REG,
)
from awhbitahl._native import Cancel as _Cancel
from awhbitahl._native import (
    Census,
    Core,
    Digraph,
    Inputs,
    Learner,
    Machine,
    Remap,
    Stored,
    Valued,
    follow_units,
    least_period,
    periods_of,
    repeat_of,
)

__all__ = [
    "MPU",
    "Remap",
    "Learner",
    "Census",
    "Digraph",
    "Cancel",
    "Valued",
    "Stored",
    "Inputs",
    "least_period",
    "repeat_of",
    "periods_of",
    "follow_units",
    "machine_of",
    "mpu_of",
    "REG",
    "CONST",
    "BASE",
    "MAX_SEGMENTS",
    "MAX_FORKS",
]


class Cancel:
    """A cancellation scope for threads over the drives of awhbitahl and jennings alike: each
    thread that enters it has every drive it runs asked to stop once :meth:`cancel` is called
    (from any thread), until it leaves."""

    def __init__(self):
        self._scopes = (_Cancel(), _JenningsCancel())

    def enter(self):
        """Put this thread's drives under the scope."""
        for s in self._scopes:
            s.enter()

    def leave(self):
        """Take this thread's drives from under any scope."""
        for s in self._scopes:
            s.leave()

    def cancel(self):
        """Ask every drive of the threads under the scope to stop, now and from now on."""
        for s in self._scopes:
            s.cancel()

    @property
    def cancelled(self):
        """Whether :meth:`cancel` was called."""
        return self._scopes[0].cancelled


def machine_of(machine):
    """The native :class:`Machine` of a ``jennings.machine.Machine`` (its devices, period and
    entry), made once per machine; None for None."""
    if machine is None:
        return None
    got = getattr(machine, "_awhbitahl", None)
    if got is None:
        got = Machine(list(machine.devices), list(machine.period), machine.entry)
        machine._awhbitahl = got
    return got


def mpu_of(state=None):
    """An :class:`MPU` over ``state``: an :class:`MPU` as it is, a ``NativeMPU`` wrapped, a
    new ``NativeMPU`` on a :class:`~jennings.memory.NativeMemory` itself, or on a copy of
    ``state`` (64 KiB of RAM, zeros where None)."""
    if isinstance(state, MPU):
        return state
    if isinstance(state, NativeMPU):
        return MPU(state)
    if not isinstance(state, NativeMemory):
        state = NativeMemory(bytes(0x10000) if state is None else state)
    return MPU(NativeMPU(memory=state))


class MPU:
    """A jennings ``NativeMPU`` with awhbitahl's drivers; any other attribute is the MPU's."""

    _OWN = ("mpu", "_core")

    def __init__(self, mpu):
        object.__setattr__(self, "mpu", mpu)
        object.__setattr__(self, "_core", Core(mpu))

    def __getattr__(self, name):
        return getattr(self.mpu, name)

    def __setattr__(self, name, value):
        if name in self._OWN:
            raise AttributeError(f"{name} is fixed")
        setattr(self.mpu, name, value)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def orbit(
        self,
        pc,
        acc,
        max_cycles,
        limit,
        keep=None,
        volatile=None,
        remap=None,
        cells=None,
        machine=None,
    ):
        """Calls of ``pc`` with ``acc`` repeated natively until a state repeats.

        Each call runs as ``run_to_rts_accesses``; before each, the
        :meth:`~jennings.memory.NativeMemory.digest` of RAM at ``keep`` (default all) is taken
        and the calls end at one seen before, after ``limit`` calls, or after a call that
        loads an address of ``volatile`` (spans as ``keep``), jams, does not return within
        ``max_cycles`` or leaves its frame other than by its own RTS. Returns ``(end, states,
        accesses, edges)``: ``end`` ``"closed"``, ``"open"``, ``"volatile"``, ``"jam"``,
        ``"cycles"``, ``"left"`` or ``"stop"``; ``states`` the
        distinct states; ``accesses`` the distinct access keys
        (``pc << 17 | write << 16 | addr``, ``remap`` applied) and ``edges`` the distinct
        ``pc << 16 | next`` of consecutive instructions within a call, both ascending uint64
        :class:`memoryview`. ``cells``, locations (addresses, :data:`REG` + a register index),
        are the state hashed in place of ``keep``'s RAM. A :class:`~jennings.machine.Machine`
        answers its addresses, its relevant parts' states joining the state (docs/devices.md).
        """
        mach = machine_of(machine)
        end, states, acc_log, edges = self._core.orbit(
            pc, acc, max_cycles, limit, keep, volatile, remap, cells, mach
        )
        cost.ran(self, "orbit", min(states, limit))
        return end, states, memoryview(acc_log).cast("Q"), memoryview(edges).cast("Q")

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def trajectory(self, pc, acc, max_cycles, calls, cells, remap=None):
        """``(stop, rows)``: ``calls`` calls of ``pc`` with ``acc`` (as ``run_to_rts``),
        ``rows`` uint8 ``[calls, len(cells)]`` the values of ``cells`` (as :meth:`orbit` takes
        them) at each call's entry; ``stop`` ``"sp"`` unless the last call ended otherwise."""
        import numpy as np  # pylint: disable=import-outside-toplevel

        cells = list(cells)
        stop, rows = self._core.trajectory(pc, acc, max_cycles, calls, cells or [0], remap)
        cost.ran(self, "trajectory", calls)
        return stop, np.frombuffer(rows, np.uint8).reshape(-1, len(cells) or 1)[:, : len(cells)]

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def fetch_calls(self, pc, acc, max_cycles, calls, mask, held, length, addressing):
        """``(stop, addr, value, operand, held)``: each fetch by ``calls`` calls of ``pc`` (as
        ``run_to_rts``, whatever ends them) of a cell of ``mask`` as an opcode or operand
        byte, as ``awhbitahl.facts.fetches`` gives them (``Core.fetch_calls``)."""
        cost.ran(self, "fetch_calls", calls)
        return self._core.fetch_calls(pc, acc, max_cycles, calls, mask, held, length, addressing)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def slot_calls(self, pc, acc, max_cycles, calls, code, *tables, pairs_only=False, census=None):
        """``(stop, keys, pairs, open)``: the data accesses of ``calls`` calls of ``pc`` (as
        ``run_to_rts``, whatever ends them) placed in their instructions, as
        ``awhbitahl.facts.slots`` takes them (``Core.slot_calls``); with ``pairs_only``
        no slot keys; with a :class:`Census`, the first call of each of its first ``calls``
        classes, restored, from this core's memory as the census started from it."""
        cost.ran(self, "slot_calls", calls)
        return self._core.slot_calls(
            pc, acc, max_cycles, calls, code, *tables, pairs_only=pairs_only, census=census
        )

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def value_calls(self, valued, pc, acc, max_cycles, calls, census=None):
        """Run ``calls`` calls of ``pc`` with ``acc`` (as ``run_to_rts``) seen at once by a
        :class:`Valued`'s fetches and pairs and, where given, added to a :class:`Census` that
        has run as many (``Core.value_calls``); ``"sp"`` unless the last ended otherwise."""
        cost.ran(self, "value_calls", calls)
        return self._core.value_calls(valued, pc, acc, max_cycles, calls, census)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def stored_calls(self, stored, pc, acc, max_cycles, calls, census=None):
        """Run ``calls`` calls of ``pc`` with ``acc`` (as ``run_to_rts``), every value
        their writes store to a byte of a :class:`Stored` added to it and, where given, each
        added to a :class:`Census` that has run as many (``Core.stored_calls``); ``"sp"``
        unless the last ended otherwise."""
        cost.ran(self, "stored_calls", calls)
        return self._core.stored_calls(stored, pc, acc, max_cycles, calls, census)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def class_accesses(self, census, pc, acc, max_cycles, classes):
        """``(stop, accesses, counts)``: the data accesses (as ``run_to_rts_accesses``) of
        the first call of each of the first ``classes`` classes of a :class:`Census`, restored
        from this core's memory as the census started from it, and uint64 counts per call."""
        import numpy as np  # pylint: disable=import-outside-toplevel

        stop, log, counts = self._core.class_accesses(census, pc, acc, max_cycles, classes)
        return stop, np.frombuffer(log, np.uint64), np.frombuffer(counts, np.uint64)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def learn(self, learner, pc, acc, max_cycles, calls, remap=None, census=None):
        """Add ``calls`` calls of ``pc`` with ``acc`` (as ``run_to_rts``) to a
        :class:`Learner`; ``"sp"`` unless the last call ended otherwise. With a :class:`Census`
        of them from this core's state at the learner's first call, each class's first runs."""
        cost.ran(self, "learn", calls)
        return self._core.learn(learner, pc, acc, max_cycles, calls, remap, census)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def census(self, census, pc, acc, max_cycles, calls, remap=None):
        """Add ``calls`` calls of ``pc`` with ``acc`` (as ``run_to_rts``) to a
        :class:`Census`; ``"sp"`` unless the last call ended otherwise."""
        cost.ran(self, "census", calls)
        return self._core.census(census, pc, acc, max_cycles, calls, remap)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def learn_classes(self, learner, census, again, start, stop, pc, acc, max_cycles, remap=None):
        """Each class ``start`` to ``stop`` of a :class:`Census`: its first call restored and
        added to ``learner``, then restored again and added to ``again``; the first class whose
        call ``again`` places in another class, None where none is."""
        return self._core.learn_classes(
            learner, census, again, start, stop, pc, acc, max_cycles, remap
        )

    def restore(self, census, cls):
        """Set the registers and memory to the state the first call of class ``cls`` of a
        :class:`Census` run from this core's memory started from."""
        self._core.restore(census, cls)
        cost.restored(self)
