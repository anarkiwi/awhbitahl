"""Helpers shared by the tests: programs assembled into 64 KiB images."""

import numpy as np
from cloudchaymber.vm import PcodeMPU as MPU
from cloudchaymber.vm import PcodeVM
from jennings.acme import assemble
from jennings.assembler import Assembler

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


def flags(p):
    """The C, Z, I, D, V, N bits of status ``p``."""
    return (p & 1, (p >> 1) & 1, (p >> 2) & 1, (p >> 3) & 1, (p >> 6) & 1, (p >> 7) & 1)


def mk_p(rng):
    """A random status byte (B clear, U set, D clear)."""
    b = rng.integers(0, 2, 6)
    return int(b[0] | (b[1] << 1) | (b[2] << 2) | 0x20 | (b[4] << 6) | (b[5] << 7))


def regs(mpu):
    """``(a, x, y, sp)`` followed by the :func:`flags` of ``mpu``."""
    return (mpu.a, mpu.x, mpu.y, mpu.sp) + flags(mpu.p)


def load_regs(mpu, mem, a, x, y, sp, p, pc):
    """Put ``mem`` and the registers into ``mpu``."""
    mpu.memory[:] = mem
    mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p, mpu.pc = a, x, y, sp, p, pc


class Observed(PcodeVM):
    """A VM logging the addresses it reads and writes in ``log`` as ``(reads, writes)``."""

    __slots__ = ("log",)

    def __init__(self, *args):
        super().__init__(*args)
        self.log = ([], [])

    def _rd(self, addr, sz):
        self.log[0].extend(_addrs(addr, sz))
        return PcodeVM._rd(self, addr, sz)

    def _wr(self, addr, val, sz):
        self.log[1].extend(_addrs(addr, sz))
        PcodeVM._wr(self, addr, val, sz)


def step_observed(mem, state, pc):
    """Step the instruction at ``pc`` of ``mem`` from ``state`` (a, x, y, p, sp) on an
    :class:`Observed` VM: ``(mpu, vm)``."""
    mpu = MPU(memory=bytearray(mem), pc=pc)
    vm = Observed(b"")
    for attr in ("mem", "reg", "uniq", "cycles", "wlog"):
        if hasattr(mpu._vm, attr):
            setattr(vm, attr, getattr(mpu._vm, attr))
    vm.dummies = False
    mpu._vm = vm
    mpu.a, mpu.x, mpu.y, mpu.p, mpu.sp = state
    mpu.step()
    return mpu, vm


def load_program(mpu, statements, org):
    """Assemble ``statements`` into ``mpu``'s memory at ``org``: the address after them."""
    return assemble_block(Assembler(mpu), mpu.memory, statements, org, {})


def build_mpu(statements, org, mpu_class, **mem):
    """A ``mpu_class(pc=org)`` with ``statements`` assembled at ``org`` and ``m<addr>=value``
    bytes poked: ``(mpu, address after the code)``."""
    mpu = mpu_class(pc=org)
    end = load_program(mpu, statements, org)
    poke(mpu.memory, mem)
    return mpu, end


def run_to(mpu, end, limit=1000):
    """Step ``mpu`` until its PC is ``end``."""
    for _ in range(limit):
        if mpu.pc == end:
            return mpu
        mpu.step()
    raise AssertionError("did not reach %04X" % end)


def play_songs(mem, syms, songs=(0, 1), frames=300, mpu_class=None):
    """Each of ``songs`` run on a fresh ``mpu_class`` over ``mem``: ``syms["init"]`` with the
    song in A, then ``frames`` calls of ``syms["play"]``. ``(mpus, union of their coverage)``."""
    from awhbitahl.coverage import (  # pylint: disable=import-outside-toplevel
        CoverageMap,
        CoverageMPU,
        call,
    )

    mpus, cov = [], CoverageMap()
    for song in songs:
        mpu = (mpu_class or CoverageMPU)(memory=mem.tolist())
        call(mpu, syms["init"], a=song)
        for _ in range(frames):
            call(mpu, syms["play"])
        mpus.append(mpu)
        cov |= mpu.cov
    return mpus, cov


def soup(rng):
    """A routine of random instructions over a few cells: counters, indexed tables, stack use,
    subroutines, forward branches and stores into its own operands and opcodes."""
    cells = ["c0", "c1", "c2", "c3"]
    plain = [
        "inc {c}",
        "dec {c}",
        "lda {c}",
        "sta {c}",
        "adc {c}",
        "eor {c}",
        "ldx {c}",
        "ldy {c}",
        "and #{n}",
        "lda t,x",
        "sta t,x",
        "inc t,x",
        "lda t,y",
        "txa",
        "tay",
        "inx",
        "dey",
        "clc",
        "sec",
        "pha\n    lda {c}\n    sta {d}\n    pla",
        "php\n    inc {d}\n    plp",
        "jsr sub{k}",
        "sta imm{k}+1",
        "lda #$02\n    eor flip\n    sta flip",
        "cpx #{n}",
        "asl {c}",
        "rol {d}",
    ]
    lines, skips = [], 0
    for i in range(rng.randrange(8, 30)):
        if rng.random() < 0.2:
            lines.append(
                f"    {rng.choice(['bne', 'beq', 'bcc', 'bcs', 'bpl', 'bmi'])} skip{skips}"
            )
            lines.append(f"    {rng.choice(plain)}")
            lines.append(f"skip{skips}")
            skips += 1
        else:
            lines.append(f"    {rng.choice(plain)}")
        if i % 7 == 3:
            lines.append("    txa\n    and #3\n    tax\n    tya\n    and #3\n    tay")
    lines += ["imm0", "    lda #1", "flip", "    inx", "    rts"]
    for k in (0, 1):
        lines += [f"sub{k}", f"imm{k + 1}", "    lda #2", "    and #3", "    tax"]
        lines += ["    inc t,x", "    jsr leaf" if k else "    nop", "    rts"]
    lines += ["leaf", "    dec c3", "    rts"]
    lines += [f"{c} !byte {rng.randrange(4)}" for c in cells] + ["t !fill 260, 3"]
    src = "\n".join(lines)
    fill = {
        "c": lambda: rng.choice(cells),
        "d": lambda: rng.choice(cells),
        "n": lambda: str(rng.choice([1, 3, 7])),
        "k": lambda: str(rng.randrange(2)),
    }
    for name, pick in fill.items():
        while "{" + name + "}" in src:
            src = src.replace("{" + name + "}", pick(), 1)
    return src.replace("sta imm2+1", "sta imm0+1")
