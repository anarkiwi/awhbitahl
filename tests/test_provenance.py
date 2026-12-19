"""Init's runs per value of ``A``, the start states they leave and the provenance of the bytes
init writes (:mod:`awhbitahl.provenance`)."""

import crunch_progs as C
import numpy as np
import progs as W
import provenance_progs as P
import pytest
from helpers import poke

from awhbitahl import provenance
from awhbitahl.provenance import State, gather


def _run(src, a=0):
    img, labels = W.assemble(src)
    return img, labels, provenance.Run(img, [W.IO]).call(labels["init"], a)


def test_tags_follow_the_values():
    """A byte copied through the stack keeps its load's tag; arithmetic other than an addition
    chain, decimal mode and a device read are opaque; an immediate is a constant; a byte read
    through a pointer built from a word is named by that word; the memory is init's."""
    img, lab, r = _run(P.TAGS)
    t = r.tags
    w = (None, lab["w"])
    assert t[lab["o_copy"]] == ("L", (None, lab["src"])) and t[lab["o_k"]] is None
    assert all(t[lab[n]] == "X" for n in ("o_inx", "o_asl", "o_and", "o_inc", "o_dec", "o_io"))
    assert t[lab["o_via"]] == ("L", (w, 1))
    assert t[lab["o_lo"]][:3] == ("W", (w,), 0) and t[lab["o_hi"]][:3] == ("W", w, 1)
    ref = bytearray(img)
    provenance.native([W.IO])(ref, lab["init"], 0)
    assert bytes(r.mem)[0x200:0x10000] == bytes(ref)[0x200:]
    assert ref[lab["o_via"]] == 42 and ref[lab["o_k"]] == 5 and ref[lab["o_copy"]] == 7


def test_init_that_never_returns_leaves_nothing():
    """An init that does not return within its budget has no tagged run and no state."""
    img, lab = W.assemble(P.HANG)
    with pytest.raises(RuntimeError, match="did not return"):
        provenance.Run(img, [W.IO]).call(lab["init"], max_steps=1000)
    with pytest.raises(RuntimeError, match="init at"):
        provenance.run(img, lab["init"], [0], [W.IO])
    with pytest.raises(RuntimeError, match=r"A=\$03: did not return"):
        provenance.native([W.IO], max_cycles=1000)(bytearray(img), lab["init"], 3)


def test_runs_skip_the_values_init_never_returns_with():
    """With ``skip``, the runs are those of the values of ``A`` init returns with: below 2
    here, the byte it stores the same on each."""
    img, lab = W.assemble(P.BELOW2)
    st = provenance.run(img, lab["init"], range(4), [W.IO], skip=True)
    assert st.accs == [0, 1] and st.free.tolist() == [0xFB] and not st.same().size
    with pytest.raises(RuntimeError, match="init at"):
        provenance.run(img, lab["init"], range(4), [W.IO])


def test_runs_leave_each_start_state():
    """Each run of init leaves its state (a block copied from its data, the value of ``A``, a
    pointer) over the bytes init stores outside the stack page and I/O, and the volatile
    writes are each run's, in order."""
    img, lab = W.assemble(P.STATES)
    st = provenance.run(img, lab["init"], range(3), [W.IO])
    free = set(st.free.tolist())
    assert free == {0xFB, 0xFC, lab["choice"], *range(lab["buf"], lab["buf"] + 8)}
    assert st.writes[0] == [(0xC018, 0x0F)] and st.writes[1] == [(0xC018, 0x0F), (0xC017, 0x0F)]
    assert st.same().tolist() == [0xFC]
    byk = [(k, img[lab[f"s{k}"] : lab[f"s{k}"] + 8]) for k in range(3)]
    assert all((st.states[k][lab["buf"] : lab["buf"] + 8] == want).all() for k, want in byk)
    assert [st.states[k][lab["choice"]] for k in range(3)] == [0, 1, 2]
    assert (st.image == np.frombuffer(bytes(img), np.uint8)).all()


def test_runs_give_the_reads_with_the_writes():
    """The native machine gives init's volatile reads and writes in order; a machine giving
    ``(addr, value)`` pairs gives writes only."""
    img, lab = W.assemble(P.READ_WRITE)
    img[0xC001] = 7
    st = provenance.run(img, lab["init"], [0], [W.IO])
    assert st.io == [[(0xC001, 7, False), (0xC000, 7, True)]] and st.writes == [[(0xC000, 7)]]

    def pairs(mem, pc, a):
        return [(0xC000, 7)], provenance.native([W.IO])(mem, pc, a)[1]

    st = provenance.run(img, lab["init"], [0], [W.IO], machine=pairs)
    assert st.io == [[(0xC000, 7, True)]] and st.writes == [[(0xC000, 7)]]


def test_carry_chains_name_the_word():
    """A pair set from a word plus a constant by a carry chain is that word's low and high
    byte of one chain, and a read through it is named by the word and the offset; a byte
    pulled back keeps its pushed tag, SP is a constant, a subtraction a chain's low byte."""
    _, lab, r = _run(P.CHAIN)
    w, src = (None, lab["w"]), (None, lab["src"])
    lo, hi = r.tags[0xFB], r.tags[0xFC]
    assert lo[:3] == ("W", (w,), 0) and hi[:3] == ("W", w, 1) and lo[3] == hi[3]
    assert r.tags[lab["o_ptr"]] == ("L", (w, 2)) and r.vals[w] == lab["tgt"] & 0xFF
    assert r.tags[lab["o_pla"]] == ("L", src) and r.tags[lab["o_tsx"]] is None
    assert r.tags[lab["o_sbc"]][:3] == ("W", (src,), 0)


def test_the_bus_has_the_dummy_accesses():
    """An indexed store reads its address before the carry first, a read-modify-write stores
    back the byte it read before its result, and an indexed load reads before the carry only
    where it crosses a page."""
    img, lab = W.assemble(P.BUS)
    img[0xC001] = 7
    st = provenance.run(img, lab["init"], [0], [W.IO])
    assert st.io[0] == [
        (0xC010, 0, False),
        (0xC010, 5, True),
        (0xC010, 5, False),
        (0xC001, 7, False),
        (0xC001, 7, True),
        (0xC001, 8, True),
        (0xC010, 5, False),
        (0xC010, 5, False),
        (0xC010, 5, False),
    ]


def test_stored_holds_every_push():
    """The addresses a run stored hold its own return address, each ``JSR``'s, through code
    init put in place too, and each push, beside the bytes it stored."""
    img, lab = W.assemble(P.PUSHES)
    st = provenance.run(img, lab["init"], [0], [W.IO])
    stored = st.stored[0].tolist()
    assert stored == [0xFB, *range(0x1F7, 0x200), *range(lab["slot"], lab["slot"] + 3)]
    assert st.states[0][lab["slot"]] == 0x20 and st.free.tolist() == [0xFB, *stored[-3:]]


def test_starts_label_each_state_by_its_a():
    """The start states of each value of ``A`` are labelled by it, hold what its run leaves
    and name the bytes it stored; the states' free bytes, their values and the bytes the same
    in each follow; an image added besides frees the bytes where it differs."""
    img, lab = W.assemble(P.STATES)
    got = provenance.starts(img, lab["init"], [W.IO], accs=[2, 0, 2])
    assert [s.label for s in got] == [0, 2]
    assert got[1].memory[lab["choice"]] == 2 and lab["choice"] in got[1].stored
    assert got[1].io == ((0xC018, 0x0F, True),)
    assert provenance.starts(img, lab["init"], [W.IO])[0].label == 0
    with pytest.raises(ValueError, match="at least one"):
        provenance.starts(img, lab["init"], [W.IO], accs=[])
    st = provenance.run(img, lab["init"], range(3), [W.IO])
    assert st.accs == [0, 1, 2] and st.values()[lab["choice"]] == [0, 1, 2]
    assert provenance.states(st) == provenance.starts(img, lab["init"], [W.IO], range(3))


def image(**at):
    """A 64 KiB image, the bytes ``at`` (``a1234=v``) set."""
    out = bytearray(0x10000)
    poke(out, at)
    return bytes(out)


IO = [W.IO]


def test_stored_bytes_are_free_outside_the_stack_and_io():
    """The bytes a run stored are the free ones, but those on the stack page or in a
    volatile range; their values per state are each state's."""
    a = State(0, image(a2000=1, a0150=9), ((0xC000, 5, True),), (0x2000, 0x0150, 0xC000))
    b = State(1, image(a2000=2), (), (0x2000,))
    st = gather(image(), [a, b], IO)
    assert st.free.tolist() == [0x2000] and st.labels == [0, 1]
    assert st.values() == {0x2000: [1, 2]} and st.same().tolist() == []
    assert st.io == [[(0xC000, 5, True)], []]


def test_without_stored_addresses_the_bytes_that_differ_are_free():
    """A state giving no addresses frees the bytes where it differs from the image; a byte
    stored with the image's own value is free only where given."""
    base = image(a3000=7)
    st = gather(base, [State("x", image(a3000=7, a3001=1))], IO)
    assert st.free.tolist() == [0x3001] and st.same().tolist() == [0x3001]
    st = gather(base, [State("x", image(a3000=7, a3001=1), stored=(0x3000, 0x3001))], IO)
    assert st.free.tolist() == [0x3000, 0x3001]


def test_code_states_add_the_bytes_they_change():
    """An extra state shapes the free bytes where it differs from the first, has no label of
    its own and replays nothing."""
    st = gather(image(), [State(0, image(a2000=1), stored=(0x2000,))], IO)
    more = st.with_states([image(a2000=1, a2400=3, a0150=1)])
    assert more.free.tolist() == [0x2000, 0x2400] and more.labels == [0]
    assert len(more.states) == 2 and more.io == [[], []]
    assert st.with_states([]) is st


@pytest.mark.parametrize(
    "states, match",
    [
        ([State(0, bytes(0x10000)), State(0, bytes(0x10000))], "labels repeat"),
        ([State(0, bytes(0x100))], "64 KiB"),
    ],
    ids=["repeated", "short"],
)
def test_malformed_states_are_refused(states, match):
    """Labels name headers, so they must differ; each memory is the whole address space."""
    with pytest.raises(ValueError, match=match):
        gather(image(), states, IO)


def test_mask_is_the_free_bytes():
    """``mask`` marks exactly the free bytes."""
    st = gather(image(), [State(0, image(a2000=1, a2002=1))], IO)
    assert np.flatnonzero(st.mask).tolist() == [0x2000, 0x2002]


def test_eor_tags_name_the_source_and_its_key():
    """A load ``EOR`` a constant is the load with the constant as its key, whichever side
    each is on; a load ``EOR`` a load keeps both; two constants stay a constant; arithmetic on
    an ``EOR`` and an addition with a carry not from a chain are opaque; a copy keeps it."""
    _, lab, r = _run(P.EOR)
    t, src = r.tags, ("L", (None, lab["src"]))
    assert t[lab["o_lc"]] == ("E", src, 0x0F) and t[lab["o_cl"]] == ("E", src, 0xF0)
    assert t[lab["o_ll"]] == ("E", src, ("L", (None, lab["key"])))
    assert t[lab["o_cc"]] is None and t[lab["o_add"]] == "X" and t[lab["o_carry"]] == "X"
    assert t[lab["o_copy"]] == t[lab["o_lc"]] and r.stopped is None
    assert bytes(r.mem)[lab["o_lc"]] == 0x3C ^ 0x0F and bytes(r.mem)[lab["o_ll"]] == 0x3C ^ 0x81


def test_stack_key_stops_at_the_decrypted_code():
    """Stopping at the first instruction the run wrote, the decrypted bytes are each the
    encrypted byte ``EOR`` the key the run pushed and read back off the stack."""
    p = C.stack_key()
    r = provenance.Run(p.image, []).call(p.entry, until=provenance.STAGE)
    assert r.stopped == r.mpu.pc == p.at
    enc = p.labels["enc"]
    assert [r.tags[p.at + i] for i in range(16)] == [
        ("E", ("L", (None, enc + i)), C.STACK_KEY) for i in range(16)
    ]
    assert bytes(r.mem)[p.at : p.at + 16] == p.plain


def test_stops_follow_a_chain_back_to_its_packed_bytes():
    """A decrunch then an in-place decrypt: each stop is the next stage, a pc stops as
    asked, and the decrypted bytes name the packed bytes they came from and the key's."""
    p = C.chain()
    r = provenance.Run(p.image, []).call(p.entry, until=provenance.STAGE)
    packed = p.labels["packed"]
    assert r.stopped == 0xC000 and r.tags[0xC000] == ("L", (None, packed + 1))
    key = r.tags[p.labels["dec"] + 4]
    assert key[0] == "L" and r.vals[key[1]] == C.CHAIN_KEY
    r.go(provenance.STAGE)
    assert r.stopped == 0xC100 and bytes(r.mem)[0xC100:0xC200] == p.plain[0x100:]
    src = r.tags[0xC100]
    assert src[0] == "E" and src[2] == key and packed < src[1][1][1] < packed + 0x200
    r.go(p.labels["spin"])
    assert r.stopped == p.labels["spin"] and r.tags[0xC800][0] == "E"
    with pytest.raises(RuntimeError, match="no stop"):
        r.go(provenance.STAGE, max_steps=1000)
    s = provenance.Run(p.image, []).call(p.entry, until=0xC100)
    assert s.stopped == 0xC100 and s.tags[0xC100] == src
