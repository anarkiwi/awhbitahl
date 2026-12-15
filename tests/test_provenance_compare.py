"""tools/provenance_compare.py: init's runs, start states and byte tags against another
implementation's."""

import json
import sys
import types
from pathlib import Path

import provenance_progs as P

from awhbitahl import provenance

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import provenance_compare as C  # pylint: disable=wrong-import-position


def _variant(**over):
    """A module like :mod:`awhbitahl.provenance` with ``over`` in place of its functions."""
    mod = types.ModuleType("variant")
    mod.run, mod.states, mod.Run = provenance.run, provenance.states, provenance.Run
    for k, v in over.items():
        setattr(mod, k, v)
    return mod


def _case(name):
    return next(c for c in C.cases() if c[0] == name)


def test_identical_implementations_agree_on_every_case():
    """Every test program runs the same twice, those that return tagged; one that never
    returns agrees by raising in both."""
    for name, img, pc, accs, skip, vol in C.cases():
        diff, ran = C.compare(provenance, img, pc, accs, vol, skip)
        assert diff == [], name
        assert ran == {"hang": [], "below2-strict": [], "below2": [0, 1]}.get(name, list(accs))


def test_a_stored_address_or_a_tag_lost_differs():
    """An implementation leaving out a stored address differs in the runs and start states;
    one tagging a byte otherwise differs in that value's tags."""
    _, img, pc, accs, skip, vol = _case("states")

    def run(*a, **kw):
        init = provenance.run(*a, **kw)
        init.stored[1] = init.stored[1][1:]
        return init

    diff, _ = C.compare(_variant(run=run), img, pc, accs, vol, skip)
    assert [d[:2] for d in diff] == [("runs", "stored"), ("runs", "start states")]
    assert diff[0][2] == 1

    class Run(provenance.Run):
        def call(self, pc, a=0, max_steps=10_000_000):
            super().call(pc, a, max_steps)
            self.tags[0xFB] = provenance.X
            return self

    diff, _ = C.compare(_variant(Run=Run), img, pc, accs, vol, skip)
    assert diff == [(f"tags A={a}", "tags", None) for a in accs]


def test_one_side_raising_differs():
    """An implementation raising where the other returns is a difference naming the error."""
    _, img, pc, accs, skip, vol = _case("tags")

    def run(*a, **kw):
        raise RuntimeError("init at $1000 with A=$00: cycles")

    diff, ran = C.compare(_variant(run=run), img, pc, accs, vol, skip)
    assert diff == [("runs", "raises", ["returned", "init at $1000 with A=$00: cycles"])]
    assert ran == [0]


def test_main_prints_each_case_and_tune(tmp_path, capsys, monkeypatch):
    """The command line runs the test programs and each PSID's songs (on a given image, over
    given ranges), one JSON line each, and fails where any differs."""
    img, lab = P.Case("t", P.STATES).image()
    load = 0x1000
    body = bytes(img[load : lab["buf"] + 8])
    head = bytearray(0x7C)
    head[:4] = b"PSID"
    head[6:8] = (0x7C).to_bytes(2, "big")
    head[8:10], head[10:12] = load.to_bytes(2, "big"), lab["init"].to_bytes(2, "big")
    head[14:16] = (3).to_bytes(2, "big")
    sid = tmp_path / "tune.sid"
    sid.write_bytes(bytes(head) + body)
    image, init, songs = C.psid(sid.read_bytes())
    assert image[load : load + len(body)] == body and init == lab["init"] and songs == 3
    (tmp_path / "tune.bin").write_bytes(bytes(img))
    argv = [str(sid), "--images", str(tmp_path), "--volatile", "C000-C100", "--cases"]
    assert C.main([*argv, "--against", "awhbitahl.provenance"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert len(lines) == len(P.CASES) + 1 and not any(x["differs"] for x in lines)
    assert lines[-1]["ran"] == [0, 1, 2]
    assert C.ranges(["C000-C100", "d000-e000"]) == [(0xC000, 0xC100), (0xD000, 0xE000)]

    zero = bytearray(head)
    zero[8:10] = bytes(2)
    image, _, _ = C.psid(bytes(zero) + load.to_bytes(2, "little") + body)
    assert image[load : load + len(body)] == body

    def run(*a, **kw):
        raise RuntimeError("never")

    monkeypatch.setitem(sys.modules, "failing_variant", _variant(run=run))
    assert C.main([str(sid), "--images", str(tmp_path), "--against", "failing_variant"]) == 1
    assert json.loads(capsys.readouterr().out)["differs"][0][:2] == ["runs", "raises"]
