"""The test routines that outlive the tests of a route: each a play routine assembled at
:data:`PLAY`, with its own image helper."""

import progs as W
from helpers import IO
from helpers import image as _image

#: The entry every routine here is called at.
PLAY = 0x1000
#: The I/O block as the ``(lo, hi)`` volatile spans certification takes.
VOLATILE = ((IO.start, IO.stop),)


def image(src, a=7, b=11):
    """``(ram, labels)`` of routine ``src``, its ``{a}`` and ``{b}`` formatted."""
    return _image(src.format(a=a, b=b)) if "{a}" in src else _image(src)


def short():
    """``(ram, pc)`` of :data:`SHORT`, assembled at :data:`PLAY`."""
    img, labels = W.assemble(SHORT, PLAY)
    return bytes(img), labels["play"]


HEAD = """
    ldx #1
loop inc pos,x
    lda pos,x
    cmp len,x
    bne +
    lda #0
    sta pos,x
+   tay
    lda tab,y
    sta $b400,x
"""

TAIL = """
    dex
    bpl loop
out rts
pos !byte 0, 0
len !byte {a}, {b}
peer !byte 1, 0
skew !byte 0, 0
tab !fill 128, 0
"""

#: Two voices, each stepping its own position through its own length.
VOICES = HEAD + TAIL

#: As :data:`VOICES`, each voice also putting out a table byte at the other's position.
PEER = HEAD + """
    ldy peer,x
    lda pos,y
    cmp #200
    beq out
    tay
    lda tab,y
    sta $b402,x
""" + TAIL

#: As :data:`VOICES`, each voice's own ``skew`` turning over where the other's position is odd.
LEANS = HEAD + """
    ldy peer,x
    lda pos,y
    and #1
    beq +
    lda skew,x
    eor #1
    sta skew,x
+
""" + TAIL

SEGMENT_SCRATCH = """
    ldx #1
loop lda tmp
    sta $b401,x
    inc pos,x
    lda pos,x
    and #3
    sta pos,x
    {leave}
    dex
    bpl loop
    rts
pos !byte 0, 0
tmp !byte {tmp}
"""

STALE = """
    inc p1
    lda p1
    and #1
    beq +
    lda #{first}
    sta tmp
+   nop
v2  lda p1
    and #1
    beq +
    lda #5
    sta tmp
+   nop
v3  lda p1
    and #1
    {skip} +
    lda tmp
    sta $b401
+   {leave}
    rts
p1  !byte 0
tmp !byte {tmp}
"""

READS_IO = HEAD + "    lda $b41b\n    sta $b402,x\n" + TAIL

READS_BACK = HEAD + "    lda $b400,x\n    sta $b402,x\n" + TAIL

WAVERS = """
    ldx n
loop inc pos,x
    dex
    bpl loop
    lda n
    eor #1
    sta n
    rts
n   !byte 0
pos !byte 0, 0
"""

ONCE = """
    lda once
    bne +
    inc once
    rts
+""" + HEAD + TAIL + "once !byte 0\n"

IDLE = """
    inc $02
    lda $02
    sta $b400
    inc lo
    bne +
    inc hi
+   ldx hi
    lda $0400,x
    ldy mod
    lda tab,y
    iny
    cpy #3
    bne +
    ldy #0
+   sty mod
    rts
lo  !byte 0
hi  !byte 0
mod !byte 0
tab !byte 1, 2, 3
"""

#: As :data:`~test_segments.VOICES`, each voice putting out the other's position.
OUTS = HEAD + """
    ldy peer,x
    lda pos,y
    sta $b402,x
""" + TAIL

#: The voice run second turns ``skew`` over where the first's position is odd, and puts out
#: a byte where it is set: it reads a unit before it.
FOLLOWS = HEAD + """
    cpx #0
    bne +
    lda pos+1
    and #1
    beq +
    lda skew
    eor #1
    sta skew
    and #1
    beq +
    sta $b404
+
""" + TAIL

#: As :data:`FOLLOWS`, but the voice run first reading the position of the one run after it.
LEADS = FOLLOWS.replace("cpx #0", "cpx #1").replace("pos+1", "pos").replace("skew\n", "skew+1\n")

#: As :data:`~test_segments.VOICES`, the header stepping the operand of an immediate load.
PATCHES = """
    lda imm+1
    clc
    adc #1
    and #3
    sta imm+1
imm lda #0
    sta $b406
""" + HEAD + TAIL

#: :data:`~test_segments.VOICES` as a subroutine of play: the cut falls inside it, and the
#: last segment returns through the address the first pushed.
CALLED = """
    jsr voices
    sta $b408
    rts
voices
""" + VOICES

#: Voice 1 steps a three-byte counter; voice 0 turns ``skew`` over where the counter's top
#: byte is odd and puts out a byte where ``skew`` is set. Folding the counter's orbit into
#: voice 0's state costs more than :data:`FOLD_FIRST` situations; its link takes two values.
LONG = """
    ldx #1
loop cpx #1
    bne v0
    inc cnt
    bne next
    inc cnt+1
    bne next
    inc cnt+2
    jmp next
v0  lda cnt+2
    and #1
    beq next
    lda skew
    eor #1
    sta skew
    beq next
    sta $b404
next dex
    bpl loop
    rts
cnt !byte 0, 0, 0
skew !byte 0
"""

#: Voice 1 steps a three-byte counter; voice 0 turns ``tog`` over every call and turns
#: ``seen`` over where ``tog``'s low bit and the counter's differ, which no call meets: voice 1
#: steps the counter first, so after voice 0's turn the two bits are equal. Voice 0's exact
#: nodes ``(tog, seen)`` are ``(0, 0)`` and ``(1, 0)``.
PHASED = """
    ldx #1
loop cpx #1
    bne v0
    inc cnt
    bne next
    inc cnt+1
    bne next
    inc cnt+2
    jmp next
v0  lda cnt+2
    and #1
    beq +
    sta $b404
+   lda seen
    beq +
    sta $b405
+   lda tog
    eor #1
    sta tog
    eor cnt
    and #1
    tay
    lda seen
    cpy #0
    beq +
    eor #1
+   sta seen
next dex
    bpl loop
    rts
cnt !byte 0, 0, 0
tog !byte 0
seen !byte 0
"""

PHASED_NODES = {b"\x00\x00", b"\x01\x00"}

#: Voice 1 steps ``cnt`` and ``twin`` alike; voice 0, closed over both with its own phase
#: ``tog``, stores to ``$b406`` only where they differ. Keyed on its phase each link takes
#: every value of its class, so the closure meets ``cnt != twin``, a node no call meets.
TWINS = """
    ldx #1
loop cpx #1
    bne v0
    inc cnt
    inc twin
    jmp next
v0  lda tog
    eor #1
    sta tog
    eor cnt
    and #1
    beq +
    nop
+   lda cnt
    sec
    sbc twin
    sta imm+1
imm lda #0
    sta $b407
    beq next
    sta $b406
next dex
    bpl loop
    rts
cnt !byte 0
twin !byte 0
tog !byte 0
"""

#: :data:`TWINS` without the store: the difference reaches only an operand fetched.
TWINS_FETCH = TWINS.replace("    beq next\n    sta $b406\n", "")

#: Two voices stepping counters of periods 251 and 241 that nothing else reads.
_APART = """    ldx #3
loop cpx #3
    bne v2
    ldy p
    iny
    cpy #251
    bne +
    ldy #0
+   sty p
    jmp next
v2  cpx #2
    bne v1
    ldy q
    iny
    cpy #241
    bne +
    ldy #0
+   sty q
    jmp next
v1  cpx #1
"""


def _slow(src):
    """Routine ``src`` of :data:`TWINS`'s shape beside :data:`_APART`, its counters 16 bits
    wide and a branch on ``cnt``'s top bit: voice 1's state repeats only every 65,536 calls,
    so voice 0 is closed over the counters' low bytes."""
    wide = "    inc cnt\n    bne +\n    inc cnt+1\n+   inc twin\n    bne +\n    inc twin+1\n"
    wide += "+   lda cnt+1\n    bpl +\n    nop\n+\n"
    src = src.replace("    ldx #1\nloop cpx #1\n", _APART).replace(
        "    inc cnt\n    inc twin\n", wide
    )
    return src.replace("cnt !byte 0\ntwin !byte 0\n", "cnt !byte 0, 0\ntwin !byte 0, 0\n") + (
        "p !byte 0\nq !byte 0\n"
    )


#: :data:`TWINS` closed over its links (:func:`_slow`).
TWINS_SLOW = _slow(TWINS)
#: :data:`TWINS_FETCH` closed over its links (:func:`_slow`).
TWINS_FETCH_SLOW = _slow(TWINS_FETCH)

#: A two-voice counter whose state repeats within a few calls.
SHORT = """
play:   INC n
        LDA n
        AND #3
        STA n
        RTS
n:      .byte 0
"""

#: Skydive's shape with tiny periods: three voices (``a`` period 251, a 16-bit header
#: counter ``b``, ``c`` period 134) and a link from ``b``'s top bit into ``c``'s output, so
#: that voice 3 is closed over its link's values, keyed on ``c``'s phase (congruence), and
#: sandwiched.
MINI = """
    ldx #2
loop cpx #2
    bne vb
    ldy a
    iny
    cpy #251
    bne +
    ldy #0
+   sty a
    jmp next
vb  cpx #1
    bne vc
    inc b
    bne +
    inc b+1
+   jmp next
vc  ldy c
    iny
    cpy #134
    bne +
    ldy #0
+   sty c
    lda b+1
    asl
    lda #0
    rol
    sta t
    tya
    eor t
    and #1
    beq +
    sta $b404
+
next dex
    bpl loop
    rts
a !byte 0
b !byte 0, 0
c !byte 0
t !byte 0
"""

TRANSIENT = """
    lda once
    bne +
    inc once
    sta $0400
+   ldx i
    lda tab,x
    inx
    txa
    and #1
    sta i
    rts
once !byte 0
i    !byte 0
tab  !byte 1, 2
"""

IO_STATE = """
    ldx $b400
    lda tab,x
    sta $0400
    inx
    txa
    and #3
    sta $b400
    rts
tab !byte 1, 2, 3, 4
"""

WIDE = """
    inc lo
    bne +
    inc hi
+   ldx hi
    lda $0400,x
    ldy mod
    lda tab,y
    iny
    cpy #3
    bne +
    ldy #0
+   sty mod
    rts
lo  !byte 0
hi  !byte 0
mod !byte 0
tab !byte 1, 2, 3
"""

STALLS = """
    inc n
    lda n
    cmp #200
    bne +
-   jmp -
+   rts
n   !byte 0
"""

PHASED_COVER = """
    lda hi
    cmp #$10
    bcs late
    %s
    jmp count
late
    %s
count
    inc lo
    bne +
    inc hi
+   lda hi
    and #$1f
    sta hi
    rts
lo  !byte 0
hi  !byte 0
"""

LATE_IO = """
    inc $b400
    lda $b400
    cmp #20
    bne +
    lda #1
    sta f
+   lda c
    clc
    adc f
    adc #1
    and #3
    sta c
    tax
    lda tab,x
    rts
c   !byte 0
f   !byte 0
tab !byte 1, 2, 3, 4
"""

#: Beside :data:`_APART`, a voice that steps a 16-bit counter nothing branches on and plays
#: its high byte as an operand it writes and then fetches: every value only by call 65,280.
HIGH_OPERAND = _APART + """    bne next
    inc ctr
    bne +
    inc ctr+1
+   lda ctr+1
    sta imm+1
imm lda #0
    sta $b407
next dex
    bpl loop
    rts
ctr !byte 0, 0
p !byte 0
q !byte 0
"""


def _b_then(then):
    """:data:`MINI` with ``then`` run after its counter voice steps ``b``."""
    return MINI.replace("    inc b+1\n+   jmp next\n", f"    inc b+1\n+{then}    jmp next\n")


#: Two voices each reading a cell the other writes: voice 1 reads the top byte of voice 2's
#: 16-bit counter, which voice 2 reads back through ``t``, so voice 1 is closed over values
#: of that byte that only voice 2's closure finds.
STRAYS = """
    ldx #1
loop cpx #1
    bne vb
    ldy c
    iny
    cpy #134
    bne +
    ldy #0
+   sty c
    lda b+1
    asl
    lda #0
    rol
    sta t
    tya
    eor t
    and #1
    sta t
    beq +
    sta $b404
+   jmp next
vb  inc b
    bne +
    inc b+1
+   lda t
    beq +
    sta $b405
+
next dex
    bpl loop
    rts
b !byte 0, 0
c !byte 0
t !byte 0
"""

#: :data:`MINI` whose counter voice reads voice ``a``'s cell once its top byte reaches $20.
READS_LATE = _b_then("   lda b+1\n    cmp #$20\n    bcc +\n    lda a\n    sta $b405\n+")

#: :data:`MINI` whose counter voice leaves ``k``, which voice ``c`` reads first, at 0 until
#: its top byte reaches $20.
HELD_LATE = (
    _b_then("   lda b+1\n    cmp #$20\n    lda #0\n    rol\n    sta k\n").replace(
        "vc  ldy c\n", "vc  lda k\n    beq +\n    sta $b406\n+   ldy c\n"
    )
    + "k !byte 0\n"
)

#: :data:`MINI` whose voice ``c`` toggles a second cell ``d`` until the counter's top byte
#: reaches $20, then holds it.
CORE_LATE = (
    MINI.replace(
        "+   sty c\n",
        "+   sty c\n    lda b+1\n    cmp #$20\n    bcs +\n    lda d\n    eor #1\n    sta d\n"
        "+   lda d\n    beq +\n    sta $b406\n+   ldy c\n",
    )
    + "d !byte 0\n"
)

#: :data:`MINI` whose voice ``c`` first reads the counter's top byte at call 2048.
LATE_LINK = MINI.replace(
    "+   sty c\n    lda b+1\n",
    "+   sty c\n    lda b+1\n    cmp #8\n    bcs +\n    lda #0\n    beq ++\n+   lda b+1\n++\n",
)

#: Beside :data:`_APART`, a voice that turns its ``lda #1`` into ``ldy #1`` and back each call:
#: two of the opcode's bits differ, and which instruction runs decides what it stores.
SELF_OPCODE = _APART + """    bne next
    lda op
    eor #$09
    sta op
    lda #0
op  lda #1
    sta $b407
next dex
    bpl loop
    rts
p !byte 0
q !byte 0
"""
