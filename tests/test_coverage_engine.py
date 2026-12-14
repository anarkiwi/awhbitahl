"""The P-Code MPU the coverage tool records in (``cloudchaymber.vm.PcodeMPU``): py65's surface
over every access the engine makes, its tables jennings' MPU's."""

import pytest
from cloudchaymber.vm import PcodeMPU as MPU
from jennings.devices.mpu6502 import MPU as JenningsMPU
from jennings.memory import ObservableMemory


@pytest.mark.parametrize("dummies", [True, False])
def test_bus_dummies_are_the_python_engines_to_clear(dummies):
    """The Python engine also reads the unfixed address of a page-crossing indexed read and
    writes a read-modify-write's operand twice, unless ``bus_dummies`` is cleared."""
    seen = []
    mem = ObservableMemory(subject=bytearray(0x10000))
    mem.subscribe_to_read(range(0x3000, 0x3101), lambda a: seen.append(("r", a)))
    mem.subscribe_to_write(range(0x3000, 0x3101), lambda a, v: seen.append(("w", a)))
    mem[0x1000:0x1006] = [0xBD, 0xFF, 0x30, 0xFE, 0xFF, 0x30]
    mpu = MPU(memory=mem, pc=0x1000)
    mpu.x = 1
    mpu.bus_dummies = dummies
    seen.clear()
    mpu.step()
    mpu.step()
    data = [("r", 0x3100), ("r", 0x3100), ("w", 0x3100)]
    both = [
        ("r", 0x3000),
        ("r", 0x3100),
        ("r", 0x3000),
        ("r", 0x3100),
        ("w", 0x3100),
        ("w", 0x3100),
    ]
    assert mpu.bus_dummies is dummies
    assert seen == (both if dummies else data)


@pytest.mark.parametrize("table", ["disassemble", "cycletime", "extracycles"])
def test_the_tables_are_jennings(table):
    assert list(getattr(MPU, table)) == list(getattr(JenningsMPU, table))


def test_the_instruct_table_names_jennings():
    names = [f.__name__ for f in MPU.instruct]
    assert names == [f.__name__ for f in JenningsMPU.instruct] and len(names) == 256
