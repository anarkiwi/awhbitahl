//! What the answers of the reads of an entry's inputs decide over a number of its calls.

use awhbitahl_core::taint::of_inputs;
use jennings_core::cpu::Cpu;
use jennings_core::run::{AddrSet, Stop};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

/// ``(decided, carried)`` of ``calls`` calls of ``pc`` with ``A = 0`` from the memory image ``ram`` and
/// ``regs`` ``(a, x, y, sp, p)``, each read of the half-open ``inputs`` answering any byte
/// (`awhbitahl_core::taint::of_inputs`): the ``(pc, kind, address, bits)`` whose address of a
/// load (kind 0) or store (1) or whose next instruction (2) depends on those bits of an
/// input's answer, and the memory a value depending on one is stored to. With nothing decided
/// the calls run the same instructions on the same addresses whatever the inputs answer.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn decided(
    py: Python<'_>,
    ram: &[u8],
    regs: (u8, u8, u8, u8, u8),
    pc: u16,
    max_cycles: u64,
    calls: usize,
    inputs: Vec<(u32, u32)>,
) -> PyResult<(Vec<(u16, u8, u16, u8)>, Vec<u16>)> {
    let ram: Box<[u8; 0x10000]> = ram
        .to_vec()
        .into_boxed_slice()
        .try_into()
        .map_err(|_| PyValueError::new_err("ram is 64 KiB"))?;
    let mut set = AddrSet::default();
    for (lo, hi) in inputs {
        set.insert_range(lo, hi);
    }
    let mut cpu = Cpu::new();
    (cpu.a, cpu.x, cpu.y, cpu.sp) = (regs.0, regs.1, regs.2, regs.3);
    cpu.set_p(regs.4);
    let (got, stop) = py.detach(|| of_inputs(cpu, ram, pc, max_cycles, calls, set));
    if stop != Stop::Sp {
        return Err(PyRuntimeError::new_err("a call did not return"));
    }
    let site = |s: &u64| {
        let (at, kind) = ((s >> 28) as u16, (s >> 26 & 3) as u8);
        (at, kind, (s >> 8) as u16, *s as u8)
    };
    Ok((got.bit_sites.iter().map(site).collect(), got.carried))
}
