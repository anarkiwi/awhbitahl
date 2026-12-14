"""The recursive-descent listing CLI: ``awhbitahl dis`` and ``awhbitahl xref``."""

import runpy
from pathlib import Path

import pytest
from jennings.acme import Acme
from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU

from awhbitahl import cli

BIN = Path(__file__).parent / "fixtures" / "sequencer" / "sequencer.bin"
PRG = "%s@1000" % BIN
#: The sequencer loaded with its two entries named.
SEQ = (PRG, "-D", "INIT=1000", "-D", "PLAY=1003")


def _main(capsys, status, *argv):
    assert cli.main([str(a) for a in argv]) == status
    return capsys.readouterr()


def run(capsys, *argv):
    return _main(capsys, 0, *argv).out


def fail(capsys, *argv):
    return _main(capsys, 1, *argv).err


def assemble(org, src):
    return Assembler(MPU()).assemble_program(src, org)[0]


@pytest.fixture
def drive(tmp_path):
    img = bytearray(0x800)
    for org, src in (
        (0x500, "wait: LDA $7C00; AND #$10; BEQ wait; RTS"),
        (
            0x544,
            "JSR $0500; LDA #$08; ORA $7C00; STA $7C00; INC $7C00; JSR $E100;"
            "BIT $7800; BMI out; JMP $E969; out: RTS",
        ),
        (0x600, "JMP $0544"),
    ):
        code = assemble(org, src)
        img[org : org + len(code)] = code
    img[0x5B8:0x5C1] = b"PROTECTED"
    path = tmp_path / "drive.bin"
    path.write_bytes(img)
    return path


@pytest.fixture
def ports(tmp_path):
    """A label file naming the drive dump's buffers and its two ports' registers."""
    path = tmp_path / "ports.lbl"
    names = {"BUF2": 0x500, "BUF3": 0x600, "PORTA_PB": 0x7800, "PORTB_PB": 0x7C00}
    path.write_text("".join("%s = $%04X\n" % kv for kv in names.items()))
    return path


def roundtrip(capsys, *argv):
    src = run(capsys, "dis", *argv, "--source")
    acme = Acme([("out.a", src)], cpu="6510").run()
    return src, acme


def test_dis_follow_named_entries(capsys):
    out = run(capsys, "dis", *SEQ, "-e", "INIT", "-e", "PLAY", "--resolve").splitlines()
    assert out[:3] == [
        "1000  4C 06 10  INIT:  JMP L1006",
        "1003  4C 72 11  PLAY:  JMP L1172",
        "1006  AA        L1006: TAX",
    ]
    assert any(".byte" in line for line in out)
    lean = run(capsys, "dis", PRG, "1000:1006", "-D", "INIT=1000", "--no-bytes").splitlines()
    assert lean[0] == "1000  INIT:  JMP L1006"


def test_dis_follow_drive_dump(capsys, drive, ports):
    out = run(capsys, "dis", drive, "-e", "600", "--labels", ports)
    lines = out.splitlines()
    assert "0600  4C 44 05  BUF3:  JMP L0544" in lines
    assert "0500  AD 00 7C  BUF2:  LDA PORTB_PB" in lines
    assert "0552  20 00 E1         JSR XE100  ; external" in lines
    assert "055A  4C 69 E9         JMP XE969  ; external" in lines
    assert (
        '05B8                   .byte $50,$52,$4F,$54,$45,$43,$54,$45,$44  ; "PROTECTED"' in lines
    )
    assert not any(line.startswith("05B8") and "BVC" in line for line in lines)
    rows = run(capsys, "dis", drive, "-e", "e100").splitlines()
    assert rows[0].startswith("0000 ") and all(".byte" in row for row in rows)
    labels = run(capsys, "dis", drive, "-e", "600", "-D", "rom=e100")
    assert "JSR rom  ; external" in labels
    src, acme = roundtrip(capsys, drive, "-e", "600", "--labels", ports)
    assert '!byte $50,$52,$4F,$54,$45,$43,$54,$45,$44  ; "PROTECTED"' in src
    assert "XE100 = $E100" in src and "PORTB_PB = $7C00" in src and "        STA PORTB_PB" in src
    assert acme.image() == (0, drive.read_bytes())


def test_listing_names_and_inside():
    from awhbitahl.coverage.listing import Listing  # pylint: disable=import-outside-toplevel

    mem = bytearray(0x10000)
    mem[0x1000:0x1007] = assemble(0x1000, "JSR $2000; JMP $1000; RTS")
    mem[0x2000] = 0x60
    whole = Listing.disassemble(mem, [0x1000], names={0x2000: "sub"})
    assert (
        "1000  20 00 20  L1000: JSR sub" in whole.source and "2000  60        sub:" in whole.source
    )
    bounded = Listing.disassemble(mem, [0x1000], inside=[(0x1000, 0x1006)])
    assert bounded.lines[:, 1].tolist() == [0x1000, 0x1003]


def test_xref_from_entries(capsys, drive, ports):
    out = run(
        capsys,
        "xref",
        drive,
        "--range",
        "PORTA_PB:PORTB_PB+10",
        "-e",
        "600",
        "--labels",
        ports,
    )
    assert "0555  read    BIT PORTA_PB" in out and out.count("\n") == 5
    out = run(capsys, "xref", drive, "0500", "e100", "e969", "0544", "055d", "-e", "600")
    assert out.splitlines() == [
        "0505  branch  BEQ $0500",
        "0544  call    JSR $0500",
        "0552  call    JSR XE100",
        "0558  branch  BMI $055d",
        "055A  jump    JMP XE969",
        "0600  jump    JMP $0544",
    ]
    assert "ADDR or --range" in fail(capsys, "xref", drive)


def test_source_roundtrip_by_descent(capsys):
    code = BIN.read_bytes()
    src, acme = roundtrip(capsys, PRG, "-e", "1000", "-e", "1003", "--resolve")
    assert acme.image() == (0x1000, code)
    assert "L1006\n        TAX" in src and "        JMP L1006" in src


def test_module_entry(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["awhbitahl", "dis", PRG, "1000:1006", "-D", "INIT=1000"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(Path(cli.__file__).with_name("__main__.py")), run_name="__main__")
    assert e.value.code == 0 and "INIT:  JMP L1006" in capsys.readouterr().out
