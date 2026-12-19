"""tools/observe_cost.py: the calls a second per mode and the observation's share per part."""

import json
import pathlib
import sys
import types

import fixtures as X
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))

import observe_cost as O  # noqa: E402  pylint: disable=wrong-import-position,import-error

RUN = "<module> (x.py:1);Watched.run (awhbitahl/observe.py:59);"
FRESH = "_RNvMs3_NtC_14awhbitahl_core7plannedNtB5_11Observation5fresh (_native.so)"


def raw(*rows):
    """py-spy raw lines of ``(stack, count)`` rows."""
    return [f"{s} {n}\n" for s, n in rows]


@pytest.fixture(name="voices")
def voices_fixture():
    ram, _ = X.image(X.VOICES)
    return bytes(ram)


def test_share_counts_the_observed_samples_by_the_first_part_marked():
    lines = raw(
        (RUN + "x::Observation>::fresh;x::Observation>::plain", 3),
        (RUN + "x::Observation>::plain", 4),
        (RUN + "x::Columns>::push_hashed", 2),
        (RUN + "malloc", 1),
        ("<module> (x.py:1);other", 90),
        ("", 5),
    )
    got = O.share(lines)
    assert got == {"fresh": 0.3, "first run": 0.4, "hash": 0.2, "other": 0.1}
    assert not O.share(raw(("<module> (x.py:1)", 7)))


def test_share_takes_the_bus_a_leaf_runs_on():
    lines = raw(
        (RUN + "_RINv_7cpu_gen5op_8dINtNt_7compose5WatchINtBO_6Noting (_native.so)", 1),
        (RUN + "_RINv_7cpu_gen5op_8dNtNt_14awhbitahl_core7planned4FastEBP_ (_native.so)", 2),
        (RUN + FRESH, 1),
    )
    assert O.share(lines) == {"fresh": 0.5, "first run": 0.5, "hash": 0, "other": 0}


@pytest.mark.parametrize("mode", O.MODES)
def test_every_mode_plays_the_calls_asked(voices, mode):
    assert O.played(voices, X.PLAY, 70, mode, X.VOLATILE) > 0


def test_rates_are_calls_over_seconds(voices, monkeypatch):
    monkeypatch.setattr(O, "played", lambda state, pc, calls, mode, volatile: calls / 8)
    assert O.rates(voices, X.PLAY, 100, ("run", "orbit")) == {"run": 8, "orbit": 8}


def test_main_rates_a_song_and_shares_a_profile(voices, monkeypatch, tmp_path, capsys):
    fake = types.ModuleType("reference_facts")
    fake.states_of = lambda path: (X.PLAY, [voices]) if path == "v.sid" else None
    fake.volatile = lambda: X.VOLATILE
    monkeypatch.setitem(sys.modules, "reference_facts", fake)
    assert O.main(["v.sid", "--calls", "70", "--only", "run", "accesses"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert set(got) == {"run", "accesses"} and all(v > 0 for v in got.values())
    prof = tmp_path / "p.raw"
    prof.write_text("".join(raw((RUN + "Observation>::run;Observation>::fresh", 1))))
    assert O.main(["--share", "--profile", str(prof)]) == 0
    assert json.loads(capsys.readouterr().out)["fresh"] == 1


def test_spy_records_the_observation_alone(monkeypatch, tmp_path, capsys):
    prof = tmp_path / "p.raw"
    ran = []

    def record(cmd, check):
        ran.append(cmd)
        assert check
        prof.write_text("".join(raw((RUN + "Observation>::run;Observation>::plain", 2))))

    monkeypatch.setattr(O.subprocess, "run", record)
    assert O.main(["s.sid", "--spy", "py-spy", "--profile", str(prof), "--calls", "9"]) == 0
    assert json.loads(capsys.readouterr().out)["first run"] == 1
    (cmd,) = ran
    assert cmd[:3] == ["py-spy", "record", "--native"] and cmd[-2:] == ["--only", "observe"]
    assert cmd[cmd.index("--calls") + 1] == "9" and "s.sid" in cmd
