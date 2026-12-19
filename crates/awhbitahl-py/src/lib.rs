//! `awhbitahl._native`: orbits, certification drivers and their state for Python, over a
//! jennings MPU.
//!
//! A [`Core`] drives its own [`Cpu`] on the registers and memory layout a jennings MPU saves
//! (``NativeMPU.save_state(ram=False)``) over the memory's own RAM, and gives the registers
//! and layout back (``load_state``) after every drive.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use awhbitahl_core::kept::{follow_all, Cycle as KeptCycle, Routine, Unit as KeptUnit};
use awhbitahl_core::{
    cells_digest, cut_calls_given, fetch_calls, memo_orbit, memo_orbit_fibre, orbit, periods,
    slot_calls, stored_calls, trajectory, value_calls, CellSpans, Census, Change, Check, End,
    Fetches, Given, Grain, Graph, Learn, Opcodes, Placed, Segment, Slots, Stored, Valued, BASE,
    CONST, MAX_FORKS, MAX_SEGMENTS, REG,
};
use jennings_core::flat::{Access, Hooks, WATCHES};
use jennings_core::{
    run_to_rts, Accesses, AddrSet, Bus, Cpu, DevBus, FlatBus, FlatMemory, NoHooks, RamBus, Remap,
    Stop, CPU_STATE,
};
use jennings_machine::hooks::{PyHooks, Subs};
use jennings_machine::Devices;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyRange, PyRangeMethods};

thread_local!(static TOKEN: u8 = const { 0 });

/// A flag shared by the threads that entered it ([`PyCancel`]): once raised, every drive those
/// threads run, or start, is asked to stop.
#[derive(Default)]
struct Scope {
    raised: AtomicBool,
    running: Mutex<Vec<usize>>,
}

thread_local!(static SCOPE: RefCell<Option<Arc<Scope>>> = const { RefCell::new(None) });

/// A drive's stop flag registered with this thread's [`Scope`] while it runs.
struct Entered(Option<(Arc<Scope>, usize)>);

impl Entered {
    /// Register `stop` with this thread's scope, if any, raised at once where it is.
    fn new(stop: &AtomicBool) -> Self {
        let scope = SCOPE.with(|s| s.borrow().clone());
        Entered(scope.map(|sc| {
            let at = stop as *const AtomicBool as usize;
            let mut running = sc.running.lock().unwrap_or_else(|e| e.into_inner());
            running.push(at);
            if sc.raised.load(Ordering::Acquire) {
                stop.store(true, Ordering::Relaxed);
            }
            drop(running);
            (sc, at)
        }))
    }
}

impl Drop for Entered {
    fn drop(&mut self) {
        if let Some((sc, at)) = &self.0 {
            let mut running = sc.running.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = running.iter().position(|p| p == at) {
                running.swap_remove(i);
            }
        }
    }
}

/// An address as Python gives it, wrapped to the address space.
fn index(addr: i64) -> u16 {
    (addr & 0xFFFF) as u16
}

fn byte(v: i64) -> PyResult<u8> {
    u8::try_from(v).map_err(|_| PyValueError::new_err("byte must be in range(0, 256)"))
}

/// Bytes from any buffer (bytes, bytearray, memoryview, numpy) or iterable of ints.
fn octets(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        return buf.to_vec(obj.py());
    }
    obj.try_iter()?
        .map(|v| v.and_then(|v| v.extract::<i64>()).and_then(byte))
        .collect()
}

/// One byte per opcode from any buffer or iterable of ints.
fn table(obj: &Bound<'_, PyAny>) -> PyResult<[u8; 256]> {
    octets(obj)?
        .try_into()
        .map_err(|_| PyValueError::new_err("a table has one entry per opcode"))
}

fn addrs(it: &Bound<'_, PyAny>) -> PyResult<Vec<u16>> {
    it.try_iter()?
        .map(|a| a.and_then(|a| a.extract::<i64>()).map(index))
        .collect()
}

/// Half-open spans of a contiguous `range` (wrapped to the address space like [`index`]),
/// or None for a stepped one.
fn range_spans(r: &Bound<'_, PyRange>) -> PyResult<Option<Vec<(u32, u32)>>> {
    let (lo, hi) = (r.start()?, r.stop()?);
    if r.step()? != 1 {
        return Ok(None);
    }
    let n = hi.saturating_sub(lo).clamp(0, 0x10000) as u32;
    let lo = index(lo as i64) as u32;
    Ok(Some(if lo + n <= 0x10000 {
        vec![(lo, lo + n)]
    } else {
        vec![(lo, 0x10000), (0, lo + n - 0x10000)]
    }))
}

/// An address filter as half-open spans: addresses, unit-step `range`s, or an iterable of both.
fn spans(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(u32, u32)>> {
    if let Ok(r) = obj.cast::<PyRange>() {
        if let Some(v) = range_spans(r)? {
            return Ok(v);
        }
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let item = item?;
        match item.cast::<PyRange>() {
            Ok(r) => match range_spans(r)? {
                Some(v) => out.extend(v),
                None => out.extend(addrs(r)?.into_iter().map(|a| (a as u32, a as u32 + 1))),
            },
            Err(_) => {
                let a = index(item.extract::<i64>()?) as u32;
                out.push((a, a + 1));
            }
        }
    }
    Ok(out)
}

/// Bind `$b` to a [`RamBus`] on `$bus`'s memory when it is plain, else to `$bus`, for `$body`.
macro_rules! on_ram {
    ($bus:ident, |$b:ident| $body:expr) => {
        match RamBus::of($bus.mem) {
            Some(mut r) => {
                let $b = &mut r;
                $body
            }
            None => {
                let $b = $bus;
                $body
            }
        }
    };
}

/// The error of a driver that needs plain memory.
fn plain() -> PyErr {
    PyValueError::new_err("this needs a memory with nothing mapped, watched or observed")
}

/// `volatile` as an [`AddrSet`], with a machine less the addresses it answers: its inputs
/// are volatile only in the banks their parts answer in, which the bus tells.
fn volatile_of(
    volatile: Option<&Bound<'_, PyAny>>,
    machine: Option<&Bound<'_, PyMachine>>,
) -> PyResult<AddrSet> {
    let given = volatile.map_or(Ok(vec![]), spans)?;
    if let Some(m) = machine {
        return Ok(m.get().volatile_set(&given, false));
    }
    let mut vol = AddrSet::default();
    for (lo, hi) in given {
        vol.insert_range(lo, hi);
    }
    Ok(vol)
}

fn ending(e: End) -> &'static str {
    match e {
        End::Closed => "closed",
        End::Open => "open",
        End::Volatile => "volatile",
        End::Jam => "jam",
        End::Cycles => "cycles",
        End::Left => "left",
        End::Stopped => "stop",
    }
}

/// The members of `set` ascending, as little-endian uint64.
fn sorted<S: IntoIterator<Item = u64>>(set: S) -> Vec<u8> {
    let mut v: Vec<u64> = set.into_iter().collect();
    v.sort_unstable();
    le(&v)
}

fn le(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|k| k.to_le_bytes()).collect()
}

fn reason(s: Stop) -> &'static str {
    match s {
        Stop::Cycles => "cycles",
        Stop::Pc => "pc",
        Stop::Sp => "sp",
        Stop::Left => "left",
        Stop::Jam => "jam",
        Stop::Stopped => "stop",
        Stop::Idle => "idle",
        Stop::Irq => "irq",
        Stop::Read => "read",
        Stop::Write => "write",
        Stop::Steps => "steps",
    }
}

/// The hooks of the MPU's memory a [`Core`] drives: none for a plain memory, else its
/// Python callbacks (`NativeMemory.hooks`) as jennings runs them.
enum CoreHooks<'a> {
    Plain(NoHooks),
    Py(PyHooks<'a>),
}

impl Hooks for CoreHooks<'_> {
    fn read_hit(&mut self, mem: &FlatMemory, addr: u16, access: Access) -> Option<u8> {
        match self {
            CoreHooks::Plain(h) => h.read_hit(mem, addr, access),
            CoreHooks::Py(h) => h.read_hit(mem, addr, access),
        }
    }

    fn write_hit(&mut self, mem: &FlatMemory, addr: u16, v: u8, access: Access) -> u8 {
        match self {
            CoreHooks::Plain(h) => h.write_hit(mem, addr, v, access),
            CoreHooks::Py(h) => h.write_hit(mem, addr, v, access),
        }
    }

    fn observe_load(&mut self, mem: &FlatMemory, addr: u16) {
        match self {
            CoreHooks::Plain(h) => h.observe_load(mem, addr),
            CoreHooks::Py(h) => h.observe_load(mem, addr),
        }
    }

    fn observe_store(&mut self, mem: &FlatMemory, addr: u16, v: u8) {
        match self {
            CoreHooks::Plain(h) => h.observe_store(mem, addr, v),
            CoreHooks::Py(h) => h.observe_store(mem, addr, v),
        }
    }
}

/// The bus a [`Core`] drives on: the MPU's memory with its hooks.
type CoreBus<'a, 'h> = FlatBus<'a, CoreHooks<'h>>;

/// Devices and the call schedule of a ``jennings.machine.Machine`` (``Machine(devices,
/// period, entry)``), built in this extension.
#[pyclass(module = "awhbitahl._native", name = "Machine", frozen)]
pub struct PyMachine(Devices);

impl Deref for PyMachine {
    type Target = Devices;

    fn deref(&self) -> &Devices {
        &self.0
    }
}

#[pymethods]
impl PyMachine {
    #[new]
    fn new(devices: Vec<Bound<'_, PyAny>>, period: Vec<u64>, entry: u64) -> PyResult<Self> {
        Devices::new(devices, period, entry).map(PyMachine)
    }
}

/// The drivers over a jennings MPU: ``Core(mpu)``, ``mpu`` a
/// ``jennings.devices.mpu6502.NativeMPU`` (``save_state``, ``load_state`` and a memory
/// exporting its RAM as a writable buffer). One drive at a time: another raises RuntimeError.
#[pyclass(module = "awhbitahl._native", name = "Core", frozen)]
pub struct Core {
    mpu: Py<PyAny>,
    stop: AtomicBool,
    held: Mutex<Option<Held>>,
}

/// The memory a [`Core`] drives over the MPU's memory's own RAM, kept between drives.
struct Held {
    memory: Py<PyAny>,
    _ram: PyBuffer<u8>,
    flat: FlatMemory,
}

impl Held {
    fn of(memory: &Bound<'_, PyAny>) -> PyResult<Held> {
        let ram = PyBuffer::<u8>::get(memory)?;
        if ram.readonly() || !ram.is_c_contiguous() || ram.len_bytes() != 0x10000 {
            return Err(PyValueError::new_err(
                "the MPU's memory is not a writable buffer of its RAM",
            ));
        }
        // SAFETY: `_ram` keeps the memory's RAM alive and in place while `flat` lives, and
        // the MPU's own core does not run while a drive holds its state.
        let flat = unsafe { FlatMemory::with_shared_ram(ram.buf_ptr() as *mut u8) };
        Ok(Held {
            memory: memory.clone().unbind(),
            _ram: ram,
            flat,
        })
    }
}

impl Core {
    /// Run `f` on the MPU's state over its memory's own RAM, detached from the interpreter
    /// if `detach`, and give the MPU back its registers and memory layout. Watched and
    /// observed addresses call the memory's callbacks as jennings would; the first exception
    /// stops the run and is raised once the MPU has its state back.
    fn drive<R: Send>(
        &self,
        py: Python<'_>,
        detach: bool,
        f: impl FnOnce(&mut Cpu, &mut CoreBus, &AtomicBool) -> R + Send,
    ) -> PyResult<R> {
        let mpu = self.mpu.bind(py);
        let memory = mpu.getattr("memory")?;
        let mut slot = self
            .held
            .try_lock()
            .map_err(|_| PyRuntimeError::new_err("this core is already driving"))?;
        let held = match slot.take() {
            Some(h) if h.memory.bind(py).is(&memory) => h,
            _ => Held::of(&memory)?,
        };
        let state: Vec<u8> = mpu.call_method1("save_state", (false,))?.extract()?;
        if state.len() < CPU_STATE {
            return Err(PyValueError::new_err("a core state cut short"));
        }
        let mut cpu = Cpu::new();
        cpu.load_state(&state[..CPU_STATE])
            .map_err(PyValueError::new_err)?;
        let mem = &held.flat;
        mem.load_state(&state[CPU_STATE..])
            .map_err(PyValueError::new_err)?;
        let carried = memory.call_method0("hooks")?;
        let subs = if carried.is_none() {
            if mem.watched() {
                mem.load_watches(&[0; WATCHES])
                    .map_err(PyValueError::new_err)?;
            }
            None
        } else {
            Some(Subs::from_py(&carried, mem)?)
        };
        self.stop.store(false, Ordering::Relaxed);
        let _scope = Entered::new(&self.stop);
        let stop = &self.stop;
        let run = move || {
            let mem = &held.flat;
            let mut hooks = match &subs {
                Some(s) => CoreHooks::Py(PyHooks::new(s, Some(stop))),
                None => CoreHooks::Plain(NoHooks),
            };
            let r = f(&mut cpu, &mut mem.bus(&mut hooks), stop);
            mem.set_now(cpu.cycles);
            let mut out = cpu.save_state();
            out.extend(mem.save_state_with(false));
            let err = match &mut hooks {
                CoreHooks::Py(h) => h.take_err(),
                CoreHooks::Plain(_) => None,
            };
            (r, out, err, held)
        };
        let (r, out, err, held) = if detach { py.detach(run) } else { run() };
        *slot = Some(held);
        mpu.call_method1("load_state", (PyBytes::new(py, &out),))?;
        err.map_or(Ok(r), Err)
    }
}

#[pymethods]
impl Core {
    #[new]
    fn new(mpu: Py<PyAny>) -> Self {
        Core {
            mpu,
            stop: AtomicBool::new(false),
            held: Mutex::new(None),
        }
    }

    /// Ask a running drive to stop.
    fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// `calls` calls of `pc` with `acc`, each as `run_to_rts` whatever ends it, and each
    /// fetch by an executed instruction of a cell of `mask` (0/1 per address) as an opcode or
    /// operand byte: `(stop, addr, value, operand, held)`, little-endian uint16 addresses, the
    /// values held then, whether each formed an address or transfer (`addressing` per opcode,
    /// operand bytes counted by `length`), call by call opcodes first; `held` one byte per address of the
    /// cells' values left by their writes, the bytes it was given otherwise.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn fetch_calls<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        mask: &Bound<'py, PyAny>,
        held: &Bound<'py, PyAny>,
        length: &Bound<'py, PyAny>,
        addressing: &Bound<'py, PyAny>,
    ) -> PyResult<(
        &'static str,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    )> {
        let (mask, held) = (octets(mask)?, octets(held)?);
        if mask.len() != 0x10000 || held.len() != 0x10000 {
            return Err(PyValueError::new_err("mask and held are 64 KiB"));
        }
        let ops = Opcodes {
            length: table(length)?,
            addressing: table(addressing)?.map(|v| v != 0),
        };
        let cells = (0..=0xFFFFu16).filter(|&a| mask[a as usize] != 0).collect();
        let mut f = Fetches::new(held, cells, ops);
        let r = self.drive(py, true, |cpu, bus, stop| {
            fetch_calls(cpu, bus, pc, acc as u8, max_cycles, calls, &mut f, || {
                stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed)
            })
        })?;
        let addr: Vec<u8> = f.addr.iter().flat_map(|v| v.to_le_bytes()).collect();
        let operand: Vec<u8> = f.operand.iter().map(|&k| k as u8).collect();
        Ok((
            reason(r),
            PyBytes::new(py, &addr),
            PyBytes::new(py, &f.value),
            PyBytes::new(py, &operand),
            PyBytes::new(py, &f.held),
        ))
    }

    /// The data accesses of the first call of each of the first `classes` classes of `census`,
    /// restored, each as `run_to_rts` whatever ends it: `(stop, accesses, counts)`, the
    /// accesses as `run_to_rts_accesses` gives them, call after call, and uint64 per call.
    fn class_accesses<'py>(
        &self,
        py: Python<'py>,
        census: &Bound<'py, PyCensus>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        classes: usize,
    ) -> PyResult<(&'static str, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let c = census.borrow();
        if classes > c.0.classes() {
            return Err(PyValueError::new_err("the census has fewer classes"));
        }
        let cen: &Census = &c.0;
        let (r, log, counts) = self.drive(py, true, |cpu, bus, stop| {
            let (mut log, mut counts, mut r) = (Vec::new(), Vec::<u64>::new(), Stop::Sp);
            for class in 0..classes {
                cen.restore(class, cpu, |a, v| bus.poke(a, v));
                let mut b = Accesses::new(bus, None);
                r = run_to_rts(cpu, &mut b, pc, acc as u8, None, max_cycles, None, || {
                    stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed)
                });
                counts.push(b.log.len() as u64);
                log.extend_from_slice(&b.log);
                if r != Stop::Sp {
                    break;
                }
            }
            (r, log, counts)
        })?;
        Ok((
            reason(r),
            PyBytes::new(py, &le(&log)),
            PyBytes::new(py, &le(&counts)),
        ))
    }

    /// `calls` calls of `pc` with `acc`, each as `run_to_rts` whatever ends it, each data
    /// access placed in its instruction by the per-opcode `accesses`, `indexes`, `wrap`
    /// (uint16 per opcode) and `points_x`, opcodes read from the whole-address-space `code`: `(stop, keys,
    /// pairs, open)`, ascending distinct little-endian uint64 slot keys `pc << 36 | store << 35
    /// | i << 32 | addr` and pair keys (the address replaced by `base << 16 | index`), and
    /// the PCs whose runs of accesses no fixed count splits, ascending. With `pairs_only` no
    /// slot keys; with `census`, the first call of each of its first `calls` classes, restored.
    #[pyo3(signature = (pc, acc, max_cycles, calls, code, accesses, indexes, wrap, points_x,
        pairs_only=false, census=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn slot_calls<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        code: &Bound<'py, PyAny>,
        accesses: &Bound<'py, PyAny>,
        indexes: &Bound<'py, PyAny>,
        wrap: Vec<u16>,
        points_x: &Bound<'py, PyAny>,
        pairs_only: bool,
        census: Option<&Bound<'py, PyCensus>>,
    ) -> PyResult<(
        &'static str,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Vec<u16>,
    )> {
        let code = octets(code)?;
        if code.len() != 0x10000 {
            return Err(PyValueError::new_err("code is 64 KiB"));
        }
        let t = Slots {
            accesses: table(accesses)?,
            indexes: table(indexes)?.map(|v| v != 0),
            wrap: wrap
                .try_into()
                .map_err(|_| PyValueError::new_err("wrap has one entry per opcode"))?,
            points_x: table(points_x)?.map(|v| v != 0),
        };
        let mut placed = Placed {
            pairs_only,
            ..Placed::default()
        };
        let cen = census.map(|c| c.borrow());
        if cen.as_ref().is_some_and(|c| calls > c.0.classes()) {
            return Err(PyValueError::new_err("the census has fewer classes"));
        }
        let cen = cen.as_ref().map(|c| &c.0);
        let r = self.drive(py, true, |cpu, bus, stop| {
            let mut stopped =
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            let Some(cen) = cen else {
                return slot_calls(
                    cpu,
                    bus,
                    pc,
                    acc as u8,
                    max_cycles,
                    calls,
                    &code,
                    &t,
                    &mut placed,
                    stopped,
                );
            };
            let mut r = Stop::Sp;
            for class in 0..calls {
                cen.restore(class, cpu, |a, v| bus.poke(a, v));
                r = slot_calls(
                    cpu,
                    bus,
                    pc,
                    acc as u8,
                    max_cycles,
                    1,
                    &code,
                    &t,
                    &mut placed,
                    &mut stopped,
                );
                if r != Stop::Sp {
                    break;
                }
            }
            r
        })?;
        Ok((
            reason(r),
            PyBytes::new(py, &sorted(placed.keys)),
            PyBytes::new(py, &sorted(placed.pairs)),
            placed.open.into_iter().collect(),
        ))
    }

    /// `calls` more calls of `pc` with `acc` seen at once by `valued`'s observers
    /// (`awhbitahl_core::value_calls`) and, where given, added to `census`, which must have run
    /// as many calls as `valued`: "sp" unless a call ended otherwise.
    #[pyo3(signature = (valued, pc, acc, max_cycles, calls, census=None))]
    #[allow(clippy::too_many_arguments)]
    fn value_calls<'py>(
        &self,
        py: Python<'py>,
        valued: &Bound<'py, PyValued>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        census: Option<&Bound<'py, PyCensus>>,
    ) -> PyResult<&'static str> {
        let mut v = valued.borrow_mut();
        let val: &mut Valued = &mut v.0;
        let mut cen = census.map(|c| c.borrow_mut());
        if cen.as_ref().is_some_and(|c| c.0.calls() != val.calls) {
            return Err(PyValueError::new_err(
                "the census ran other calls than the observers",
            ));
        }
        let cen: Option<&mut Census> = cen.as_mut().map(|c| &mut c.0);
        let r = self.drive(py, true, |cpu, bus, stop| {
            let stopped = || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            on_ram!(bus, |b| value_calls(
                cpu, b, pc, acc as u8, max_cycles, calls, val, cen, stopped
            ))
        })?;
        Ok(reason(r))
    }

    /// `calls` more calls of `pc` with `acc` (each as `run_to_rts`), every value their writes
    /// store to a byte of `stored` added to it (`awhbitahl_core::stored_calls`), and where given
    /// each added to `census`, which must have run as many calls as `stored`: "sp" unless a
    /// call ended otherwise; with a census, a call that does not return ends the run.
    #[pyo3(signature = (stored, pc, acc, max_cycles, calls, census=None))]
    #[allow(clippy::too_many_arguments)]
    fn stored_calls<'py>(
        &self,
        py: Python<'py>,
        stored: &Bound<'py, PyStored>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        census: Option<&Bound<'py, PyCensus>>,
    ) -> PyResult<&'static str> {
        let mut s = stored.borrow_mut();
        let st: &mut Stored = &mut s.0;
        let mut cen = census.map(|c| c.borrow_mut());
        if cen.as_ref().is_some_and(|c| c.0.calls() != st.calls) {
            return Err(PyValueError::new_err(
                "the census ran other calls than the observer",
            ));
        }
        let cen: Option<&mut Census> = cen.as_mut().map(|c| &mut c.0);
        let r = self.drive(py, true, |cpu, bus, stop| {
            let stopped = || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            on_ram!(bus, |b| stored_calls(
                cpu, b, pc, acc as u8, max_cycles, calls, st, cen, stopped
            ))
        })?;
        Ok(reason(r))
    }

    /// Calls of `pc` with `acc` (each as `run_to_rts`) repeated until the state a call starts
    /// from (the 16-byte `digest` of RAM at `keep`, default all) was seen before, `limit` calls
    /// ran, or a call loads an address of `volatile`, jams, does not return within
    /// `max_cycles` or leaves its frame other than by its own RTS, that call included: `(end,
    /// states, accesses, edges)`, `end` one of "closed", "open", "volatile", "jam", "cycles",
    /// "left", "stop",
    /// `states` the distinct states, `accesses` the distinct keys of the calls' data accesses
    /// (as `run_to_rts_accesses` logs them, `remap` applied) and `edges` the distinct
    /// `pc << 16 | next` of consecutive instructions within a call, both ascending
    /// little-endian uint64. `cells`, locations (addresses, `REG` + a register index), are
    /// the state hashed in place of the RAM at `keep`.
    #[pyo3(signature = (pc, acc, max_cycles, limit, keep=None, volatile=None, remap=None, cells=None, machine=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn orbit<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        limit: usize,
        keep: Option<&Bound<'py, PyAny>>,
        volatile: Option<&Bound<'py, PyAny>>,
        remap: Option<&Bound<'py, PyRemap>>,
        cells: Option<Vec<u32>>,
        machine: Option<&Bound<'py, PyMachine>>,
    ) -> PyResult<(
        &'static str,
        usize,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    )> {
        let keep = keep.map_or(Ok(vec![(0, 0x10000)]), spans)?;
        let cells = cells.map(locations).transpose()?;
        let vol = volatile_of(volatile, machine)?;
        let rm = remap.map(|r| &r.get().0);
        let mut mach = machine.map(|m| m.get().fresh()).transpose()?;
        let o = self.drive(py, true, |cpu, bus, stop| {
            let flat = bus.mem;
            if let Some(m) = mach.as_mut() {
                let mut ram = RamBus::of(flat)?;
                let mut dev = DevBus::new(&mut ram, m);
                return Some(orbit(
                    cpu,
                    &mut dev,
                    pc,
                    acc as u8,
                    max_cycles,
                    limit,
                    rm,
                    &vol,
                    |c, b| match &cells {
                        Some(cl) => cells_digest(c, b, &mut |b, a| b.peek(a), cl),
                        None => flat.digest(keep.iter().copied()),
                    },
                    || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
                ));
            }
            let plain = cells
                .as_deref()
                .filter(|_| flat.plain())
                .map(CellSpans::new);
            Some(on_ram!(bus, |b| orbit(
                cpu,
                b,
                pc,
                acc as u8,
                max_cycles,
                limit,
                rm,
                &vol,
                |c, b| match (&plain, &cells) {
                    (Some(sp), _) => sp.digest(c, flat),
                    (None, Some(cl)) => cells_digest(c, b, &mut |b, a| b.peek(a), cl),
                    (None, None) => flat.digest(keep.iter().copied()),
                },
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
            )))
        })?;
        if let Some(m) = machine {
            m.get().failed()?;
            if mach.as_ref().is_some_and(|f| f.refused) {
                return Err(PyValueError::new_err(
                    "a device wrote memory in leave without JN_WRITES_MEMORY",
                ));
            }
        }
        let o = o.ok_or_else(plain)?;
        Ok((
            ending(o.end),
            o.states,
            PyBytes::new(py, &le(&o.accesses)),
            PyBytes::new(py, &le(&o.edges)),
        ))
    }

    /// `orbit` without emulating what it has seen (`awhbitahl_core::memo_orbit`): the calls
    /// are cut into units at `grain` (0 a whole call, 1 at subroutine entries and returns, 2
    /// also at backward branch targets, 3 also inside units that come to be many), each
    /// memoised on the registers and written memory it reads, and a repeated state is
    /// confirmed by comparing states. `(end, states, accesses, edges, stats)` as `orbit`
    /// gives them, `stats` a dict of `jennings_core::MemoStats`. The memory must have nothing
    /// mapped, watched or observed. `fibre`, addresses, sets those tracked cells apart
    /// (`awhbitahl_core::memo_orbit_fibre`).
    #[pyo3(signature = (pc, acc, max_cycles, limit, keep=None, volatile=None, remap=None, cells=None, grain=3, fibre=None, machine=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn memo_orbit<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        limit: usize,
        keep: Option<&Bound<'py, PyAny>>,
        volatile: Option<&Bound<'py, PyAny>>,
        remap: Option<&Bound<'py, PyRemap>>,
        cells: Option<Vec<u32>>,
        grain: u8,
        fibre: Option<Vec<u16>>,
        machine: Option<&Bound<'py, PyMachine>>,
    ) -> PyResult<(
        &'static str,
        usize,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyDict>,
    )> {
        let grain = match grain {
            0 => Grain::Call,
            1 => Grain::Sub,
            2 => Grain::Loop,
            3 => Grain::Split,
            _ => return Err(PyValueError::new_err("grain is 0, 1, 2 or 3")),
        };
        let (mut kept, mut regs) = (AddrSet::default(), Vec::new());
        match cells.map(locations).transpose()? {
            Some(cl) => {
                for c in cl {
                    if c < REG {
                        kept.insert(c as u16);
                    } else if !regs.contains(&(c - REG)) {
                        regs.push(c - REG);
                    }
                }
            }
            None => {
                for (lo, hi) in keep.map_or(Ok(vec![(0, 0x10000)]), spans)? {
                    kept.insert_range(lo, hi);
                }
            }
        }
        let vol = volatile_of(volatile, machine)?;
        let rm = remap.map(|r| &r.get().0);
        let mut mach = machine.map(|m| m.get().fresh()).transpose()?;
        if mach.is_some() && fibre.as_deref().is_some_and(|f| !f.is_empty()) {
            return Err(PyValueError::new_err("a fibre is refused with a machine"));
        }
        let got = self.drive(py, true, |cpu, bus, stop| {
            let mut ram = RamBus::of(bus.mem)?;
            let (ram, acc) = (&mut ram, acc as u8);
            let stopped = || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            if let Some(m) = mach.as_mut() {
                let mut dev = DevBus::new(ram, m);
                return Some(memo_orbit(
                    cpu, &mut dev, pc, acc, max_cycles, limit, rm, &vol, &kept, &regs, grain,
                    stopped,
                ));
            }
            Some(match fibre.as_deref().unwrap_or_default() {
                [] => memo_orbit(
                    cpu, ram, pc, acc, max_cycles, limit, rm, &vol, &kept, &regs, grain, stopped,
                ),
                apart => memo_orbit_fibre(
                    cpu, ram, pc, acc, max_cycles, limit, rm, &vol, &kept, &regs, grain, apart,
                    stopped,
                ),
            })
        })?;
        if let Some(m) = machine {
            m.get().failed()?;
            if mach.as_ref().is_some_and(|f| f.refused) {
                return Err(PyValueError::new_err(
                    "a device wrote memory in leave without JN_WRITES_MEMORY",
                ));
            }
        }
        let Some((o, st)) = got else {
            return Err(plain());
        };
        let stats = PyDict::new(py);
        for (name, v) in [
            ("calls", st.calls),
            ("hits", st.hits),
            ("misses", st.misses),
            ("steps", st.steps),
            ("entries", st.entries),
            ("live", st.live),
            ("flushes", st.flushes),
            ("splits", st.splits),
            ("raw", st.raw),
            ("dropped", st.dropped),
            ("collisions", st.collisions),
            ("bytes", st.bytes),
            ("tape_period", st.tape_period),
            ("tape_from", st.tape_from),
            ("tape_calls", st.tape_calls),
            ("tape_known", st.tape_known),
            ("tape_learned", st.tape_learned),
            ("tape_failed", st.tape_failed),
            ("tape_limited", st.tape_limited),
            ("tape_passes", st.tape_passes),
            ("tape_retaped", st.tape_retaped),
            ("tape_lost", st.tape_lost),
            ("tape_bytes", st.tape_bytes),
        ] {
            stats.set_item(name, v)?;
        }
        stats.set_item("roots", st.roots)?;
        stats.set_item("fanout", st.fanout)?;
        if let Some(m) = mach {
            let dev = PyDict::new(py);
            dev.set_item("accesses", m.accesses)?;
            dev.set_item("reads", m.reads)?;
            dev.set_item("stolen", m.stolen)?;
            dev.set_item("units", st.device_units)?;
            dev.set_item("relevant", m.relevant())?;
            let entry: Vec<(u8, u8, u8, u8)> =
                st.entry.iter().map(|r| (r[0], r[1], r[2], r[3])).collect();
            dev.set_item("entry", entry)?;
            let driver: Vec<(u32, u32)> = m.driver.iter().map(|k| (k & 0xFFFF, k >> 16)).collect();
            dev.set_item("driver", driver)?;
            stats.set_item("devices", dev)?;
        }
        Ok((
            ending(o.end),
            o.states,
            PyBytes::new(py, &le(&o.accesses)),
            PyBytes::new(py, &le(&o.edges)),
            stats,
        ))
    }

    /// `calls` calls of `pc` with `acc` (each as `run_to_rts`, `remap` applied), after `lead`
    /// calls of it, cut into segments where they arrive at a PC of `cuts`, runs reading a
    /// `free` `(segment, location)` made again with each of its `values`, and runs reading an
    /// address of a `driven` group with each of its `tuples` (`(group, bytes)`), those first
    /// seen where a run ends taken among them where `grow`, at most `forks` runs made again
    /// (0: `MAX_FORKS`) (`awhbitahl_core::cut_calls`). A dict of `stop` ("sp" unless the last call run ended
    /// otherwise), `calls`, `odd` (None or `(call, segment, pc, fork)`), `forks`, per segment
    /// `starts`, `runs` and `cycles`, `entry` (a byte per location), little-endian uint64
    /// `feed` and `stores` (`segment << 32 | loc << 9 | varies << 8 | value`), uint32 `stored`
    /// (the runs storing each of `stores`), `accesses`, `edges`, `fork_accesses`, `fork_edges`
    /// (as `orbit` gives them), `arrivals` (`pc << 32 | n`), and lists `values`
    /// (`(location, value)`), `tuples` (`(group, bytes)`) and `differs` (`(segment, free,
    /// location)`).
    #[pyo3(signature = (pc, acc, max_cycles, calls, cuts, remap=None, lead=0, free=None, values=None, forks=0, driven=None, tuples=None, grow=false))]
    #[allow(clippy::too_many_arguments)]
    fn cut_calls<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        cuts: Vec<u16>,
        remap: Option<&Bound<'py, PyRemap>>,
        lead: usize,
        free: Option<Vec<(usize, u32)>>,
        values: Option<Vec<(u32, u8)>>,
        forks: u64,
        driven: Option<Vec<Vec<u16>>>,
        tuples: Option<Vec<(usize, Vec<u8>)>>,
        grow: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (free, values) = (free.unwrap_or_default(), values.unwrap_or_default());
        let (driven, tuples) = (driven.unwrap_or_default(), tuples.unwrap_or_default());
        locations(free.iter().map(|f| f.1).collect())?;
        locations(values.iter().map(|v| v.0).collect())?;
        let mut cells: Vec<u16> = driven.iter().flatten().copied().collect();
        cells.sort_unstable();
        let n = cells.len();
        cells.dedup();
        if cells.len() != n || driven.iter().any(|g| g.is_empty()) {
            return Err(PyValueError::new_err(
                "a driven group has addresses, none in another group",
            ));
        }
        if free
            .iter()
            .any(|f| cells.binary_search(&(f.1 as u16)).is_ok() && f.1 < REG)
        {
            return Err(PyValueError::new_err("a driven address is not free"));
        }
        if tuples
            .iter()
            .any(|(g, t)| driven.get(*g).is_none_or(|c| c.len() != t.len()))
        {
            return Err(PyValueError::new_err(
                "a tuple is of a driven group, a value per address",
            ));
        }
        if free.iter().any(|f| f.0 >= MAX_SEGMENTS) {
            return Err(PyValueError::new_err(
                "a segment is numbered below MAX_SEGMENTS",
            ));
        }
        let cuts: AddrSet = cuts.into_iter().collect();
        let rm = remap.map(|r| &r.get().0);
        let (cut, stop) = self.drive(py, true, |cpu, bus, stop| {
            on_ram!(bus, |b| cut_calls_given(
                cpu,
                b,
                pc,
                acc as u8,
                max_cycles,
                lead,
                calls,
                &cuts,
                Given {
                    free: &free,
                    values: &values,
                    driven: &driven,
                    tuples: &tuples,
                    grow,
                    forks,
                },
                rm,
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
            ))
        })?;
        let key = |seg: usize, loc: u32, value: Option<u8>| {
            (seg as u64) << 32
                | (loc as u64) << 9
                | (value.is_none() as u64) << 8
                | value.unwrap_or(0) as u64
        };
        let segs = cut.segments.iter().enumerate();
        let feed: Vec<u64> = segs
            .clone()
            .flat_map(|(n, s)| s.feed.iter().map(move |f| key(n, f.loc, f.value)))
            .collect();
        let stores: Vec<u64> = segs
            .flat_map(|(n, s)| s.stores.iter().map(move |f| key(n, f.loc, f.value)))
            .collect();
        let stored = cut.segments.iter().flat_map(|s| &s.stores);
        let stored: Vec<u8> = stored.flat_map(|f| f.runs.to_le_bytes()).collect();
        let arrivals = cut.arrivals.iter();
        let arrivals: Vec<u64> = arrivals
            .map(|&(p, n)| (p as u64) << 32 | n as u64)
            .collect();
        let per = |f: fn(&Segment) -> u64| cut.segments.iter().map(f).collect::<Vec<u64>>();
        let differs = cut.differs.iter().map(|d| (d.segment, d.free, d.loc));
        let d = PyDict::new(py);
        d.set_item("stop", reason(stop))?;
        d.set_item("calls", cut.calls)?;
        d.set_item("odd", cut.odd.map(|o| (o.call, o.segment, o.pc, o.fork)))?;
        d.set_item("forks", cut.forks)?;
        d.set_item("starts", per(|s| s.pc as u64))?;
        d.set_item("runs", per(|s| s.runs as u64))?;
        d.set_item("cycles", per(|s| s.cycles))?;
        d.set_item("entry", PyBytes::new(py, &cut.entry))?;
        d.set_item("feed", PyBytes::new(py, &le(&feed)))?;
        d.set_item("stores", PyBytes::new(py, &le(&stores)))?;
        d.set_item("stored", PyBytes::new(py, &stored))?;
        d.set_item("accesses", PyBytes::new(py, &le(&cut.accesses)))?;
        d.set_item("edges", PyBytes::new(py, &le(&cut.edges)))?;
        d.set_item("fork_accesses", PyBytes::new(py, &le(&cut.fork_accesses)))?;
        d.set_item("fork_edges", PyBytes::new(py, &le(&cut.fork_edges)))?;
        d.set_item("arrivals", PyBytes::new(py, &le(&arrivals)))?;
        d.set_item("values", cut.values)?;
        let tuples = cut.tuples.iter();
        let tuples: Vec<_> = tuples.map(|(g, t)| (*g, PyBytes::new(py, t))).collect();
        d.set_item("tuples", tuples)?;
        d.set_item("differs", differs.collect::<Vec<_>>())?;
        Ok(d)
    }

    /// `calls` calls of `pc` with `acc` (each as `run_to_rts`, `remap` applied), each preceded
    /// by the values of `cells` (locations as `orbit` takes them): `(stop, rows)`, `rows` one
    /// byte per cell per call and `stop` "sp" unless a call ended otherwise (it is the last).
    #[pyo3(signature = (pc, acc, max_cycles, calls, cells, remap=None))]
    #[allow(clippy::too_many_arguments)]
    fn trajectory<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        cells: Vec<u32>,
        remap: Option<&Bound<'py, PyRemap>>,
    ) -> PyResult<(&'static str, Bound<'py, PyBytes>)> {
        let cells = locations(cells)?;
        let rm = remap.map(|r| &r.get().0);
        let mut out = Vec::new();
        let r = self.drive(py, true, |cpu, bus, stop| {
            on_ram!(bus, |b| trajectory(
                cpu,
                b,
                pc,
                acc as u8,
                max_cycles,
                calls,
                &cells,
                rm,
                |b, a| b.peek(a),
                &mut out,
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
            ))
        })?;
        Ok((reason(r), PyBytes::new(py, &out)))
    }

    /// Add `calls` calls of `pc` with `acc` (each as `run_to_rts`, `remap` applied) to
    /// `learner`; "sp" unless a call ended otherwise (it is the last). With a `census` of
    /// those calls from the state this core held at the learner's first call, only each
    /// class's first call runs, from its snapshot (`awhbitahl_core::Learn::run_census`).
    #[pyo3(signature = (learner, pc, acc, max_cycles, calls, remap=None, census=None))]
    #[allow(clippy::too_many_arguments)]
    fn learn<'py>(
        &self,
        py: Python<'py>,
        learner: &Bound<'py, PyLearner>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        remap: Option<&Bound<'py, PyRemap>>,
        census: Option<&Bound<'py, PyCensus>>,
    ) -> PyResult<&'static str> {
        let rm = remap.map(|r| &r.get().0);
        let mut l = learner.borrow_mut();
        let eng: &mut Learn = &mut l.0;
        let cen = census.map(|c| c.borrow());
        if let Some(c) = &cen {
            if eng.calls() as usize + calls > c.0.calls() {
                return Err(PyValueError::new_err("the census ran fewer calls"));
            }
        }
        let cen = cen.as_ref().map(|c| &c.0);
        let r = self.drive(py, true, |cpu, bus, stop| {
            let stopped = || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            on_ram!(bus, |b| match cen {
                Some(c) => eng.run_census(
                    cpu,
                    b,
                    c,
                    pc,
                    acc as u8,
                    max_cycles,
                    calls,
                    rm,
                    |b, a, v| b.poke(a, v),
                    stopped,
                ),
                None => eng.run(cpu, b, pc, acc as u8, max_cycles, calls, rm, stopped),
            })
        })?;
        Ok(reason(r))
    }

    /// Add `calls` calls of `pc` with `acc` (each as `run_to_rts`, `remap` applied) to
    /// `census`; "sp" unless a call ended otherwise (it is the last).
    #[pyo3(signature = (census, pc, acc, max_cycles, calls, remap=None))]
    #[allow(clippy::too_many_arguments)]
    fn census<'py>(
        &self,
        py: Python<'py>,
        census: &Bound<'py, PyCensus>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        remap: Option<&Bound<'py, PyRemap>>,
    ) -> PyResult<&'static str> {
        let rm = remap.map(|r| &r.get().0);
        let mut c = census.borrow_mut();
        let cen: &mut Census = &mut c.0;
        let r = self.drive(py, true, |cpu, bus, stop| {
            on_ram!(bus, |b| cen.run(
                cpu,
                b,
                pc,
                acc as u8,
                max_cycles,
                calls,
                rm,
                |b, a| b.peek(a),
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
            ))
        })?;
        Ok(reason(r))
    }

    /// Run `calls` more calls of `pc` with `acc` (each as `run_to_rts`, `remap` applied) under
    /// the input check `check` (`awhbitahl_core::Check`); "sp" unless the last ended otherwise.
    #[pyo3(signature = (check, pc, acc, max_cycles, calls, remap=None))]
    #[allow(clippy::too_many_arguments)]
    fn check_inputs<'py>(
        &self,
        py: Python<'py>,
        check: &Bound<'py, PyInputs>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        calls: usize,
        remap: Option<&Bound<'py, PyRemap>>,
    ) -> PyResult<&'static str> {
        let rm = remap.map(|r| &r.get().0);
        let mut c = check.borrow_mut();
        let ch: &mut Check = &mut c.0;
        let r = self.drive(py, true, |cpu, bus, stop| {
            on_ram!(bus, |b| ch.run(
                cpu,
                b,
                pc,
                acc as u8,
                max_cycles,
                calls,
                rm,
                || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
            ))
        })?;
        Ok(reason(r))
    }

    /// Set the registers and memory to the state the first call of `census` class `class`
    /// started from.
    fn restore(&self, py: Python<'_>, census: &Bound<'_, PyCensus>, class: usize) -> PyResult<()> {
        let c = census.borrow();
        if class >= c.0.classes() {
            return Err(PyValueError::new_err("the census has no such class"));
        }
        let cen: &Census = &c.0;
        self.drive(py, false, |cpu, bus, _| {
            cen.restore(class, cpu, |a, v| bus.poke(a, v))
        })
    }

    /// For each class of `census` from `start` to `stop`: its first call restored and added to
    /// `learner`, then restored again and added to `again` (as `restore`, `learn` and `census`
    /// one class at a time); the first class whose call `again` places in another class, None
    /// where none is.
    #[pyo3(signature = (learner, census, again, start, stop, pc, acc, max_cycles, remap=None))]
    #[allow(clippy::too_many_arguments)]
    fn learn_classes<'py>(
        &self,
        py: Python<'py>,
        learner: &Bound<'py, PyLearner>,
        census: &Bound<'py, PyCensus>,
        again: &Bound<'py, PyCensus>,
        start: usize,
        stop: usize,
        pc: u16,
        acc: i64,
        max_cycles: u64,
        remap: Option<&Bound<'py, PyRemap>>,
    ) -> PyResult<Option<usize>> {
        let rm = remap.map(|r| &r.get().0);
        let mut l = learner.borrow_mut();
        let eng: &mut Learn = &mut l.0;
        let c = census.borrow();
        let cen: &Census = &c.0;
        if stop > cen.classes() || start > stop {
            return Err(PyValueError::new_err("the census has no such classes"));
        }
        let mut a = again.borrow_mut();
        let ag: &mut Census = &mut a.0;
        self.drive(py, true, |cpu, bus, halt| {
            let stopped = || halt.load(Ordering::Relaxed) && halt.swap(false, Ordering::Relaxed);
            for class in start..stop {
                cen.restore(class, cpu, |x, v| bus.poke(x, v));
                let one = &mut *bus;
                on_ram!(one, |b| eng
                    .run(cpu, b, pc, acc as u8, max_cycles, 1, rm, stopped));
                cen.restore(class, cpu, |x, v| bus.poke(x, v));
                let two = &mut *bus;
                on_ram!(two, |b| ag.run(
                    cpu,
                    b,
                    pc,
                    acc as u8,
                    max_cycles,
                    1,
                    rm,
                    |b, x| b.peek(x),
                    stopped
                ));
                if ag.class(ag.calls() - 1) != Some(class as u32) {
                    return Some(class);
                }
            }
            None
        })
    }
}

/// Per-instruction address redirection for the drivers (`jennings_core::Remap`).
///
/// ``Remap({pc: table}, pointer_opcodes=())``: each ``table`` holds one int32 per address,
/// -1 accessed as it is, -2 reads 0, else the address the read takes its byte from; a
/// redirected write stores nothing. The page-zero pointer bytes of an instruction whose
/// opcode is in ``pointer_opcodes`` (``(zp,X)``: indexed by X) are accessed as they are.
#[pyclass(module = "awhbitahl._native", name = "Remap", frozen)]
pub struct PyRemap(Remap);

#[pymethods]
impl PyRemap {
    #[new]
    #[pyo3(signature = (tables, pointer_opcodes=None))]
    fn new(
        py: Python<'_>,
        tables: HashMap<u16, Bound<'_, PyAny>>,
        pointer_opcodes: Option<Vec<u8>>,
    ) -> PyResult<Self> {
        let mut r = Remap::default();
        for (pc, t) in tables {
            let v = PyBuffer::<i32>::get(&t)?.to_vec(py)?;
            if v.len() != 0x10000 {
                return Err(PyValueError::new_err("a table has 65536 int32 entries"));
            }
            if v.iter().any(|&e| !(-2..0x10000).contains(&e)) {
                return Err(PyValueError::new_err("entries are -2, -1 or an address"));
            }
            r.insert(pc, &v);
        }
        r.set_pointer_opcodes(pointer_opcodes.unwrap_or_default());
        Ok(PyRemap(r))
    }
}

/// Locations checked: addresses below `REG`, then `REG` + a register index below 16.
fn locations(cells: Vec<u32>) -> PyResult<Vec<u32>> {
    if cells.iter().any(|&c| c >= REG + 16) {
        return Err(PyValueError::new_err(
            "locations are addresses or REG + a register index",
        ));
    }
    Ok(cells)
}

/// The dependence of a call's state on the state before it, gathered by `Core.learn`
/// (`awhbitahl_core::Learn`).
///
/// ``Learner(control, written, explicit=False, bits=False)``: ``control`` ``{pc: branches}``,
/// the branches each instruction is directly control dependent on; ``written`` the memory a
/// call may write (addresses and ``range``s), the rest taken as constant; ``explicit`` taints
/// by data alone, a load's value apart from its address, a data load of a constant at ``pc``
/// as ``CONST + pc``; ``bits`` tracks which bits of each source each bit depends on
/// (``Learn::with_bits``).
#[pyclass(module = "awhbitahl._native", name = "Learner")]
pub struct PyLearner(Learn);

#[pymethods]
impl PyLearner {
    #[new]
    #[pyo3(signature = (control, written, explicit=false, bits=false))]
    fn new(
        control: HashMap<u16, Vec<u16>>,
        written: &Bound<'_, PyAny>,
        explicit: bool,
        bits: bool,
    ) -> PyResult<Self> {
        let mut w = AddrSet::default();
        for (lo, hi) in spans(written)? {
            w.insert_range(lo, hi);
        }
        let control: Vec<(u16, Vec<u16>)> = control.into_iter().collect();
        let l = Learn::new(&control, w, explicit);
        Ok(PyLearner(if bits { l.with_bits() } else { l }))
    }

    /// Calls learned from so far.
    #[getter]
    fn calls(&self) -> u32 {
        self.0.calls()
    }

    /// Classes learned from a census, one call of each tainted (reads of memory no call
    /// writes alike).
    #[getter]
    fn classes(&self) -> usize {
        self.0.classes()
    }

    /// ``{"persistent", "deps", "edges", "sites", "stored", "addressed", "gated", "exits",
    /// "written", "registers_read", "registers_written"}`` as little-endian arrays: uint32 locations
    /// read before written by some call and written by some; uint64 ``loc << 32 | src``, the end-of-call ``loc`` depending on
    /// entry ``src`` (``loc`` itself included); uint64 ``pc << 16 | next``; uint64
    /// ``(pc << 2 | kind) << 18 | loc``, ``loc`` tainting a load's (0) or store's (1) address,
    /// where control goes (2) or a data store's byte (3) at ``pc``; explicit only, uint64
    /// ``loc << 32 | src`` over every data store to memory ``loc``, ``src`` tainting its byte,
    /// its address, or the conditions it is stored under; uint16 PCs that ended a call; uint16
    /// addresses some call wrote; uint32 registers ``persistent`` may hold that some call
    /// reads before writing; uint32 registers some call wrote. With ``bits``, ``"bit_sites"``
    /// uint64 ``(pc << 2 | kind) << 26 | loc << 8 | bits``, the bits of ``loc`` tainting a site
    /// of kind 0-2; ``"bit_deps"`` uint64 ``loc << 32 | src`` ascending and ``"bit_rows"`` per key
    /// a uint64 8x8 matrix, row ``i`` the bits of ``src`` bit ``i`` of ``loc`` depends on.
    fn learned<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        learned_dict(py, &self.0.learned())
    }
}

/// The calls of an entry sorted into classes by what a `Learner` sees of each
/// (`awhbitahl_core::Census`), filled by `Core.census`.
///
/// ``Census(cells)``: ``cells`` (locations as `Core.orbit` takes them) recorded at each
/// call's entry.
/// ``Inputs(inputs, volatile, cuts, lead, budget, returns=False)``: the check of the data
/// loads of the addresses ``inputs`` that `Core.check_inputs` runs calls under
/// (`awhbitahl_core::Check`): ``volatile`` the addresses that hold no state, calls after the
/// first ``lead`` cut at ``cuts``, at most ``budget`` runs made again; ``returns`` keeps X, Y
/// and the flags held otherwise at a return apart (`Check::returns`).
#[pyclass(module = "awhbitahl._native", name = "Inputs")]
pub struct PyInputs(Check);

#[pymethods]
impl PyInputs {
    #[new]
    #[pyo3(signature = (inputs, volatile, cuts, lead, budget, returns=false))]
    fn new(
        inputs: Vec<u16>,
        volatile: Vec<u16>,
        cuts: Vec<u16>,
        lead: usize,
        budget: u64,
        returns: bool,
    ) -> Self {
        let (i, v) = (inputs.into_iter().collect(), volatile.into_iter().collect());
        let check = Check::new(i, v, &cuts, lead, budget.min(MAX_FORKS));
        PyInputs(if returns { check.returns() } else { check })
    }

    /// What the calls run so far found: ``calls``, ``reads`` (``(pc, address)``),
    /// ``segments`` (``(pc, address, segment)``), ``depends`` (``(pc, address, call, value,
    /// change, at, to, was, location)``, ``change`` one of "edge", "access", "ends", "read",
    /// "state"), ``reached`` (``(pc, address, volatile)``), ``forks``, ``windows``,
    /// ``alike``, ``exhausted``, ``pending`` (``(pc, address, call, value, registers)``) and
    /// ``live`` (a register mask).
    fn checked<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let got = self.0.checked();
        let depends: Vec<_> = got
            .depends
            .iter()
            .map(|d| {
                let (change, at, to, was, loc) = match d.change {
                    Change::Edge { at, to, was } => ("edge", at, to, was, 0),
                    Change::Access { at } => ("access", at, 0, 0, 0),
                    Change::Ends { at } => ("ends", at, 0, 0, 0),
                    Change::Read { at } => ("read", at, 0, 0, 0),
                    Change::State { loc } => ("state", 0, 0, 0, loc),
                };
                (d.pc, d.addr, d.call, d.value, change, at, to, was, loc)
            })
            .collect();
        let d = PyDict::new(py);
        d.set_item("calls", got.calls)?;
        d.set_item("reads", got.reads)?;
        d.set_item("segments", got.segments)?;
        d.set_item("depends", depends)?;
        d.set_item("reached", got.reached)?;
        d.set_item("forks", got.forks)?;
        d.set_item("windows", got.windows)?;
        d.set_item("alike", got.alike)?;
        d.set_item("exhausted", got.exhausted)?;
        d.set_item("pending", got.pending)?;
        d.set_item("live", got.live)?;
        Ok(d)
    }
}

#[pyclass(module = "awhbitahl._native", name = "Census")]
pub struct PyCensus(Census);

#[pymethods]
impl PyCensus {
    #[new]
    fn new(cells: Vec<u32>) -> PyResult<Self> {
        Ok(PyCensus(Census::new(locations(cells)?)))
    }

    /// Calls run so far.
    #[getter]
    fn calls(&self) -> usize {
        self.0.calls()
    }

    /// Distinct classes of those calls.
    #[getter]
    fn classes(&self) -> usize {
        self.0.classes()
    }

    /// The class of call `call`, None past the calls run.
    fn class_of(&self, call: usize) -> Option<u32> {
        self.0.class(call)
    }

    /// The first call of class `class`, None past the classes seen.
    fn first(&self, class: usize) -> Option<usize> {
        self.0.first(class)
    }

    /// The census of the first `calls` calls (`awhbitahl_core::Census::prefix`): None unless
    /// they end the census or precede a class's first call.
    fn prefix(&self, calls: usize) -> Option<PyCensus> {
        self.0.prefix(calls).map(PyCensus)
    }

    /// One byte per call per cell, cell after cell: the cells at each call's entry.
    fn columns<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.columns.concat())
    }

    /// ``{"edges", "accesses", "exits", "written"}``, each ``(items, calls)`` as little-endian
    /// arrays in order of first sight: uint64 ``pc << 16 | next``, uint64 ``pc << 19 | kind <<
    /// 16 | address`` (an access's kind as `Core.learn` notes it, its address before any
    /// remap), uint16 PCs ending a call and uint16 addresses written, each with the uint32
    /// call it was first seen in.
    fn firsts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let at =
            |v: &mut dyn Iterator<Item = u32>| v.flat_map(u32::to_le_bytes).collect::<Vec<u8>>();
        for (name, e) in [("edges", &self.0.edges), ("accesses", &self.0.accesses)] {
            let keys: Vec<u8> = e.iter().flat_map(|x| x.0.to_le_bytes()).collect();
            let calls = at(&mut e.iter().map(|x| x.1));
            d.set_item(name, (PyBytes::new(py, &keys), PyBytes::new(py, &calls)))?;
        }
        for (name, v) in [("exits", &self.0.exits), ("written", &self.0.written)] {
            let items: Vec<u8> = v.iter().flat_map(|x| x.0.to_le_bytes()).collect();
            let calls = at(&mut v.iter().map(|x| x.1));
            d.set_item(name, (PyBytes::new(py, &items), PyBytes::new(py, &calls)))?;
        }
        Ok(d)
    }
}

/// ``Digraph(n, src, dst)``: the graph of the edges ``src[i] -> dst[i]`` over nodes
/// ``0..n``, condensed to its strongly connected components, numbered sinks first.
#[pyclass(module = "awhbitahl._native", name = "Digraph", frozen)]
pub struct PyDigraph(Graph);

#[pymethods]
impl PyDigraph {
    #[new]
    fn new(py: Python<'_>, n: usize, src: Vec<u32>, dst: Vec<u32>) -> PyResult<Self> {
        if src.len() != dst.len() {
            return Err(PyValueError::new_err("src and dst differ in length"));
        }
        if src.iter().chain(&dst).any(|&v| v as usize >= n) {
            return Err(PyValueError::new_err("a node is out of range"));
        }
        let edges: Vec<(u32, u32)> = src.into_iter().zip(dst).collect();
        Ok(PyDigraph(py.detach(|| Graph::new(n, &edges))))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The component of each node.
    fn components(&self) -> Vec<u32> {
        self.0.components().to_vec()
    }

    /// The nodes of each component, ascending.
    fn members(&self) -> Vec<Vec<u32>> {
        (0..self.0.len())
            .map(|c| self.0.members(c).to_vec())
            .collect()
    }

    /// The components with an edge into component ``c``, ascending.
    fn predecessors(&self, c: usize) -> PyResult<Vec<u32>> {
        match c < self.0.len() {
            true => Ok(self.0.predecessors(c).to_vec()),
            false => Err(PyValueError::new_err("no such component")),
        }
    }

    /// The components no edge leaves, ascending.
    fn sinks(&self) -> Vec<u32> {
        self.0.sinks()
    }

    /// Per list of components in ``seeds``, the nodes of those components and of their
    /// ancestors, ascending.
    fn closed(&self, py: Python<'_>, seeds: Vec<Vec<u32>>) -> PyResult<Vec<Vec<u32>>> {
        if seeds.iter().flatten().any(|&c| c as usize >= self.0.len()) {
            return Err(PyValueError::new_err("no such component"));
        }
        Ok(py.detach(|| seeds.iter().map(|s| self.0.closed(s)).collect()))
    }

    /// The edges on the longest path between components, 0 without components.
    fn longest(&self) -> usize {
        self.0.longest()
    }
}

/// A cancellation scope for threads: each thread that `enter`s it has every drive it runs
/// asked to stop once `cancel` is called (from any thread), until it `leave`s.
#[pyclass(module = "awhbitahl._native", name = "Cancel", frozen)]
pub struct PyCancel(Arc<Scope>);

#[pymethods]
impl PyCancel {
    #[new]
    fn new() -> Self {
        PyCancel(Arc::default())
    }

    /// Put this thread's drives under the scope.
    fn enter(&self) {
        SCOPE.with(|s| *s.borrow_mut() = Some(self.0.clone()));
    }

    /// Take this thread's drives from under any scope.
    fn leave(&self) {
        SCOPE.with(|s| *s.borrow_mut() = None);
    }

    /// Ask every drive of the threads under the scope to stop, now and from now on.
    fn cancel(&self) {
        self.0.raised.store(true, Ordering::Release);
        let running = self.0.running.lock().unwrap_or_else(|e| e.into_inner());
        for &at in running.iter() {
            // SAFETY: a registered flag belongs to a core whose drive is running; the drive
            // removes it, under this lock, before it returns.
            unsafe { &*(at as *const AtomicBool) }.store(true, Ordering::Relaxed);
        }
    }

    /// Whether `cancel` was called.
    #[getter]
    fn cancelled(&self) -> bool {
        self.0.raised.load(Ordering::Acquire)
    }
}

/// The observers of one pass over calls (`awhbitahl_core::Valued`): the fetches of the cells
/// of the whole-address-space `mask` from the whole-address-space `held`, read by `length` and `addressing` as
/// `Core.fetch_calls` reads them, and with `pairs` the pairs placed as `Core.slot_calls`
/// places them.
#[pyclass(module = "awhbitahl._native", name = "Valued")]
pub struct PyValued(Valued);

#[pymethods]
impl PyValued {
    #[new]
    #[pyo3(signature = (mask, held, length, addressing, code, accesses, indexes, wrap, points_x,
        pairs=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        mask: &Bound<'_, PyAny>,
        held: &Bound<'_, PyAny>,
        length: &Bound<'_, PyAny>,
        addressing: &Bound<'_, PyAny>,
        code: &Bound<'_, PyAny>,
        accesses: &Bound<'_, PyAny>,
        indexes: &Bound<'_, PyAny>,
        wrap: Vec<u16>,
        points_x: &Bound<'_, PyAny>,
        pairs: bool,
    ) -> PyResult<Self> {
        let (mask, held, code) = (octets(mask)?, octets(held)?, octets(code)?);
        if mask.len() != 0x10000 || held.len() != 0x10000 || code.len() != 0x10000 {
            return Err(PyValueError::new_err("mask, held and code are 64 KiB"));
        }
        let ops = Opcodes {
            length: table(length)?,
            addressing: table(addressing)?.map(|v| v != 0),
        };
        let t = Slots {
            accesses: table(accesses)?,
            indexes: table(indexes)?.map(|v| v != 0),
            wrap: wrap
                .try_into()
                .map_err(|_| PyValueError::new_err("wrap has one entry per opcode"))?,
            points_x: table(points_x)?.map(|v| v != 0),
        };
        let cells = (0..=0xFFFFu16).filter(|&a| mask[a as usize] != 0).collect();
        Ok(PyValued(Valued::new(held, cells, ops, code, t, pairs)))
    }

    /// Calls seen so far.
    #[getter]
    fn calls(&self) -> usize {
        self.0.calls
    }

    /// Note too, from the next call on, every value the bytes of the whole-address-space `mask` hold,
    /// starting from those of the whole-address-space `start` (as a `Stored` in the same pass).
    fn store(&mut self, mask: &Bound<'_, PyAny>, start: &Bound<'_, PyAny>) -> PyResult<()> {
        self.0.stored = Some(PyStored::new(mask, start)?.0);
        Ok(())
    }

    /// The `Stored.values` of what `store` asked for; None where it was not.
    fn stored<'py>(&self, py: Python<'py>) -> Option<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        self.0.stored.as_ref().map(|s| stored_values(py, s))
    }

    /// `(cells, values, fetched, other)`: the cells ascending as little-endian uint16, per cell
    /// a 32-byte little-endian bitmap of the values it held when fetched, whether it was
    /// fetched and whether some fetch formed no address or transfer, one byte each.
    #[allow(clippy::type_complexity)]
    fn cells<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    ) {
        let s = &self.0.seen;
        let cells: Vec<u8> = s.cells.iter().flat_map(|a| a.to_le_bytes()).collect();
        let values: Vec<u8> = s
            .values
            .iter()
            .flatten()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let flags = |v: &[bool]| v.iter().map(|&b| b as u8).collect::<Vec<u8>>();
        (
            PyBytes::new(py, &cells),
            PyBytes::new(py, &values),
            PyBytes::new(py, &flags(&s.fetched)),
            PyBytes::new(py, &flags(&s.other)),
        )
    }

    /// `(pairs, open)` as `Core.slot_calls` gives them with `pairs_only`.
    fn pairs<'py>(&self, py: Python<'py>) -> (Bound<'py, PyBytes>, Vec<u16>) {
        let p = &self.0.placed;
        (
            PyBytes::new(py, &sorted(p.pairs.iter().copied())),
            p.open.iter().copied().collect(),
        )
    }
}

/// The values the bytes of `mask` (0/1 per address) hold over calls (`awhbitahl_core::Stored`):
/// each byte's value in `start` (a byte per address) and every value `Core.stored_calls` writes.
#[pyclass(module = "awhbitahl._native", name = "Stored")]
pub struct PyStored(Stored);

#[pymethods]
impl PyStored {
    #[new]
    fn new(mask: &Bound<'_, PyAny>, start: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (mask, start) = (octets(mask)?, octets(start)?);
        if mask.len() != 0x10000 || start.len() != 0x10000 {
            return Err(PyValueError::new_err("mask and start are 64 KiB"));
        }
        let cells: AddrSet = (0..=0xFFFFu16).filter(|&a| mask[a as usize] != 0).collect();
        Ok(PyStored(Stored::new(&cells, &start)))
    }

    /// Calls seen so far.
    #[getter]
    fn calls(&self) -> usize {
        self.0.calls
    }

    /// `(cells, values)`: the bytes ascending as little-endian uint16, and per byte a
    /// little-endian bitmap, a bit per value, of the values it has held.
    fn values<'py>(&self, py: Python<'py>) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        stored_values(py, &self.0)
    }
}

/// `Stored.values` of `s`.
fn stored_values<'py>(py: Python<'py>, s: &Stored) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
    let cells: Vec<u8> = s.cells.iter().flat_map(|a| a.to_le_bytes()).collect();
    let values: Vec<u8> = (s.values.iter())
        .flatten()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    (PyBytes::new(py, &cells), PyBytes::new(py, &values))
}

/// ``repeat_of(cols, masks)``: ``(mu, lam)`` of the first row ``mu + lam`` of the equally
/// long contiguous uint8 columns ``cols``, each cut to its byte of ``masks``, equal to an
/// earlier row ``mu``, where every row from ``mu`` on equals the row ``lam`` later; else None.
/// No columns repeat at once: ``(0, 1)``.
#[pyfunction]
fn repeat_of(
    py: Python<'_>,
    cols: Vec<Bound<'_, PyAny>>,
    masks: Vec<u8>,
) -> PyResult<Option<(usize, usize)>> {
    if cols.len() != masks.len() {
        return Err(PyValueError::new_err("one mask per column"));
    }
    let bufs = cols
        .iter()
        .map(PyBuffer::<u8>::get)
        .collect::<PyResult<Vec<_>>>()?;
    if bufs.iter().any(|b| !b.is_c_contiguous()) {
        return Err(PyValueError::new_err(
            "each column is a contiguous uint8 buffer",
        ));
    }
    let n = bufs.first().map_or(0, |b| b.len_bytes());
    if bufs.iter().any(|b| b.len_bytes() != n) {
        return Err(PyValueError::new_err("the columns differ in length"));
    }
    // SAFETY: each buffer keeps its contiguous export alive and unmoved until dropped.
    let data: Vec<&[u8]> = bufs
        .iter()
        .map(|b| unsafe { std::slice::from_raw_parts(b.buf_ptr() as *const u8, n) })
        .collect();
    Ok(py.detach(|| {
        if data.is_empty() {
            return Some((0, 1));
        }
        let at = |c: usize, t: usize| data[c][t] & masks[c];
        let same = |a: usize, b: usize| (0..data.len()).all(|c| at(c, a) == at(c, b));
        let mut first: HashMap<u64, Vec<usize>> = HashMap::new();
        for t in 0..n {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for c in 0..data.len() {
                h = (h ^ at(c, t) as u64).wrapping_mul(0x0100_0000_01B3);
            }
            let seen = first.entry(h).or_default();
            if let Some(&m) = seen.iter().find(|&&m| same(m, t)) {
                let lam = t - m;
                let periodic = (m..n - lam).all(|u| same(u, u + lam));
                return periodic.then_some((m, lam));
            }
            seen.push(t);
        }
        None
    }))
}

/// ``least_period(col)``: the least ``p`` with ``col[:-p] == col[p:]`` of the contiguous uint8
/// buffer ``col``, None where it is more than half its length.
#[pyfunction]
fn least_period(py: Python<'_>, col: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    let buf = PyBuffer::<u8>::get(col)?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("col is a contiguous uint8 buffer"));
    }
    // SAFETY: `buf` keeps the contiguous export alive and unmoved until it is dropped.
    let data = unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, buf.len_bytes()) };
    Ok(py.detach(|| {
        let n = data.len();
        if n == 0 {
            return None;
        }
        let mut pi = vec![0usize; n];
        for i in 1..n {
            let mut k = pi[i - 1];
            while k > 0 && data[i] != data[k] {
                k = pi[k - 1];
            }
            if data[i] == data[k] {
                k += 1;
            }
            pi[i] = k;
        }
        let p = n - pi[n - 1];
        (2 * p <= n).then_some(p)
    }))
}

/// ``periods(rows, subsets)``: per column list of ``subsets``, of the uint8 C- or
/// Fortran-contiguous 2-D buffer ``rows`` on those columns, ``((preperiod, period), t)``: the
/// first row equal there to an earlier one (None if none), and the first ``t`` from the
/// preperiod with rows ``t`` and ``t + period`` equal there and rows ``t + 1`` and
/// ``t + 1 + period`` not (None if none).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn periods_of(
    py: Python<'_>,
    rows: &Bound<'_, PyAny>,
    subsets: Vec<Vec<usize>>,
) -> PyResult<Vec<(Option<(usize, usize)>, Option<usize>)>> {
    let buf = PyBuffer::<u8>::get(rows)?;
    let shape = buf.shape();
    let by_row = shape.len() == 2 && shape[1] > 1 && !buf.is_fortran_contiguous();
    if shape.len() != 2 || !(buf.is_c_contiguous() || buf.is_fortran_contiguous()) {
        return Err(PyValueError::new_err(
            "rows is a contiguous 2-D uint8 array",
        ));
    }
    let (n, width) = (shape[0], shape[1]);
    if subsets.iter().flatten().any(|&c| c >= width) {
        return Err(PyValueError::new_err("a column is out of range"));
    }
    // SAFETY: `buf` keeps the contiguous export alive and unmoved until it is dropped.
    let data = unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, buf.len_bytes()) };
    let got = py.detach(|| {
        let mut owned: Vec<Vec<u8>> = vec![Vec::new(); width];
        if by_row {
            let mut used: Vec<usize> = subsets.iter().flatten().copied().collect();
            used.sort_unstable();
            used.dedup();
            used.iter().for_each(|&c| owned[c] = vec![0; n]);
            for (t, row) in data.chunks_exact(width).enumerate() {
                for &c in &used {
                    owned[c][t] = row[c];
                }
            }
        }
        let cols: Vec<&[u8]> = (0..width)
            .map(|c| match by_row {
                true => &owned[c][..],
                false => &data[c * n..(c + 1) * n],
            })
            .collect();
        periods(&cols, &subsets)
    });
    Ok(got.into_iter().map(|p| (p.first, p.conflict)).collect())
}

/// ``follow_units(ram, regs, pc, acc, max_cycles, cells, rows, kept, tail, period, units,
/// volatile, chain, runs, memo=True)``: per ``(own, context)`` column lists of ``units``,
/// ``(repeated, runs, steps, accesses, edges)`` of following it through the kept cycle of
/// ``rows`` (bytes, ``len(cells)`` per call) from ``ram`` and ``regs`` ``(a, x, y, sp, p)``
/// (``docs/memo.md``), its situations run through a memo or, without ``memo``, each alone.
#[pyfunction]
#[pyo3(signature = (ram, regs, pc, acc, max_cycles, cells, rows, kept, tail, period, units, volatile, chain, runs, memo=true))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn follow_units<'py>(
    py: Python<'py>,
    ram: &[u8],
    regs: (u8, u8, u8, u8, u8),
    pc: u16,
    acc: i64,
    max_cycles: u64,
    cells: Vec<u32>,
    rows: &[u8],
    kept: usize,
    tail: usize,
    period: usize,
    units: Vec<(Vec<usize>, Vec<usize>)>,
    volatile: Vec<(u32, u32)>,
    chain: u64,
    runs: u64,
    memo: bool,
) -> PyResult<Vec<(bool, u64, u64, Bound<'py, PyBytes>, Bound<'py, PyBytes>)>> {
    let width = cells.len();
    let ram: &[u8; 0x10000] = ram
        .try_into()
        .map_err(|_| PyValueError::new_err("ram is 64 KiB"))?;
    let fits = width > 0 && rows.len().is_multiple_of(width) && rows.len() / width > tail + period;
    if !fits || period == 0 || kept > width {
        return Err(PyValueError::new_err("rows do not hold the kept cycle"));
    }
    if units
        .iter()
        .any(|(o, c)| o.iter().chain(c).any(|&i| i >= width))
    {
        return Err(PyValueError::new_err("a column is out of range"));
    }
    let mut cpu = Cpu::new();
    (cpu.a, cpu.x, cpu.y, cpu.sp) = (regs.0, regs.1, regs.2, regs.3);
    cpu.set_p(regs.4);
    let mut vol = AddrSet::default();
    for (lo, hi) in volatile {
        vol.insert_range(lo, hi);
    }
    let units: Vec<KeptUnit> = units
        .into_iter()
        .map(|(own, context)| KeptUnit { own, context })
        .collect();
    let got = py.detach(|| {
        let routine = Routine {
            ram,
            cpu: &cpu,
            cells: &cells,
            pc,
            acc: acc as u8,
            max_cycles,
            volatile: &vol,
        };
        let cycle = KeptCycle {
            rows,
            width,
            kept,
            tail,
            period,
        };
        follow_all(&routine, &cycle, &units, (chain, runs), memo)
    });
    let sorted = |s: awhbitahl_core::kept::Events| {
        let mut v: Vec<u64> = s.into_iter().collect();
        v.sort_unstable();
        v.iter().flat_map(|k| k.to_le_bytes()).collect::<Vec<u8>>()
    };
    Ok(got
        .into_iter()
        .map(|f| {
            let (a, e) = (sorted(f.accesses), sorted(f.edges));
            (
                f.repeated,
                f.runs,
                f.steps,
                PyBytes::new(py, &a),
                PyBytes::new(py, &e),
            )
        })
        .collect())
}

/// A CPU with registers ``(a, x, y, sp, p)``.
fn cpu_of(regs: (u8, u8, u8, u8, u8)) -> Cpu {
    let mut cpu = Cpu::new();
    (cpu.a, cpu.x, cpu.y, cpu.sp) = (regs.0, regs.1, regs.2, regs.3);
    cpu.set_p(regs.4);
    cpu
}

fn addr_set_of(addrs: &[u16]) -> AddrSet {
    let mut set = AddrSet::default();
    for &a in addrs {
        set.insert(a);
    }
    set
}

fn addr_set(spans: &[(u32, u32)]) -> AddrSet {
    let mut set = AddrSet::default();
    for &(lo, hi) in spans {
        set.insert_range(lo, hi);
    }
    set
}

/// A learner's result as ``Learner.learned`` gives it.
fn learned_dict<'py>(
    py: Python<'py>,
    l: &awhbitahl_core::taint::Learned,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let le32: Vec<u8> = l.persistent.iter().flat_map(|v| v.to_le_bytes()).collect();
    let le64 = |v: &[u64]| v.iter().flat_map(|k| k.to_le_bytes()).collect::<Vec<u8>>();
    let le16 = |v: &[u16]| v.iter().flat_map(|k| k.to_le_bytes()).collect::<Vec<u8>>();
    d.set_item("persistent", PyBytes::new(py, &le32))?;
    d.set_item("deps", PyBytes::new(py, &le64(&l.deps)))?;
    d.set_item("edges", PyBytes::new(py, &le64(&l.edges)))?;
    d.set_item("sites", PyBytes::new(py, &le64(&l.sites)))?;
    d.set_item("stored", PyBytes::new(py, &le64(&l.stored)))?;
    d.set_item("addressed", PyBytes::new(py, &le64(&l.addressed)))?;
    d.set_item("gated", PyBytes::new(py, &le64(&l.gated)))?;
    d.set_item("exits", PyBytes::new(py, &le16(&l.exits)))?;
    d.set_item("written", PyBytes::new(py, &le16(&l.written)))?;
    let le32 = |v: &[u32]| v.iter().flat_map(|k| k.to_le_bytes()).collect::<Vec<u8>>();
    d.set_item("registers_read", PyBytes::new(py, &le32(&l.registers_read)))?;
    let regs = le32(&l.registers_written);
    d.set_item("registers_written", PyBytes::new(py, &regs))?;
    d.set_item("bit_sites", PyBytes::new(py, &le64(&l.bit_sites)))?;
    d.set_item("bit_deps", PyBytes::new(py, &le64(&l.bit_deps)))?;
    d.set_item("bit_rows", PyBytes::new(py, &le64(&l.bit_rows)))?;
    Ok(d)
}

type SegArgs = (u16, bool, Option<u16>, Vec<u8>, Vec<(u16, u8)>);
type SituationArgs = (usize, Vec<u8>, Vec<u8>);
type LinkArgs = (
    usize,
    u32,
    u8,
    Option<usize>,
    usize,
    bool,
    Vec<(usize, usize)>,
);
type UnitArgs = (Vec<usize>, Vec<(u32, u8)>, Vec<LinkArgs>, Vec<(u32, u8)>);

/// The segments and units of ``compose_units`` as the core takes them.
fn specs(
    segs: Vec<SegArgs>,
    units: Vec<UnitArgs>,
) -> PyResult<(
    Vec<awhbitahl_core::compose::SegSpec>,
    Vec<awhbitahl_core::compose::UnitSpec>,
)> {
    use awhbitahl_core::compose::{Link, SegSpec, UnitSpec};
    let segs: Vec<SegSpec> = segs
        .into_iter()
        .map(|(start, first, end, regs, stack)| {
            let mut r = [0u8; 16];
            for (i, v) in regs.into_iter().take(16).enumerate() {
                r[i] = v;
            }
            SegSpec {
                start,
                first,
                end,
                regs: r,
                stack,
            }
        })
        .collect();
    let n = units.len();
    let units: Vec<UnitSpec> = units
        .into_iter()
        .map(|(segs, cells, links, exports)| UnitSpec {
            segs,
            cells,
            exports,
            links: links
                .into_iter()
                .map(|(seg, cell, mask, unit, col, next, over)| Link {
                    seg,
                    cell,
                    mask,
                    unit,
                    col,
                    next,
                    over,
                })
                .collect(),
        })
        .collect();
    let width = |u: &UnitSpec| u.cells.len() + 2 * u.exports.len();
    let bad = units.iter().any(|u| {
        u.segs.iter().any(|&s| s >= segs.len())
            || u.links.iter().any(|l| {
                let col = match l.unit {
                    Some(w) => w >= n || l.col >= width(&units[w]),
                    None => l.col >= u.cells.len(),
                };
                l.seg >= segs.len()
                    || col
                    || l.over
                        .iter()
                        .any(|&(w, k)| w >= n || k >= units[w].exports.len())
            })
    });
    if bad {
        return Err(PyValueError::new_err(
            "a unit names a segment, unit, column or export out of range",
        ));
    }
    Ok((segs, units))
}

fn refusal<'py>(
    py: Python<'py>,
    r: awhbitahl_core::compose::Refusal,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("failed", r.failed)?;
    out.set_item("detail", r.detail)?;
    out.set_item("at", r.at)?;
    Ok(out)
}

/// ``(class, unit, node, links, next)`` situation runs as ``compose_units`` gives them.
type TransitionArgs = (u64, usize, Vec<u8>, Vec<u8>, Vec<u8>);

/// None where each of ``every`` (``compose_units``'s, with ``every``) runs again alike on a
/// memory whose writable and stack bytes outside the units' cells, links and segments' stack
/// bytes are changed, else a dict of ``failed`` and ``detail``.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn verify_transitions<'py>(
    py: Python<'py>,
    ram: &[u8],
    regs: (u8, u8, u8, u8, u8),
    pc: u16,
    acc: i64,
    max_cycles: u64,
    cuts: Vec<u16>,
    segs: Vec<SegArgs>,
    units: Vec<UnitArgs>,
    writable: Vec<(u32, u32)>,
    volatile: Vec<(u32, u32)>,
    every: Vec<TransitionArgs>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    use awhbitahl_core::compose::{verify_transitions, Program};
    let ram: &[u8; 0x10000] = ram
        .try_into()
        .map_err(|_| PyValueError::new_err("ram is 64 KiB"))?;
    let cpu = cpu_of(regs);
    let cut = addr_set_of(&cuts);
    let (segs, units) = specs(segs, units)?;
    let (writable, volatile) = (addr_set(&writable), addr_set(&volatile));
    let every: Vec<_> = every
        .into_iter()
        .map(|(k, u, n, l, o)| (k, (u, n, l), o))
        .collect();
    let got = py.detach(|| {
        verify_transitions(
            &Program {
                ram,
                cpu: &cpu,
                pc,
                acc: acc as u8,
                max_cycles,
                cuts: &cut,
                segs: &segs,
                units: &units,
                writable: &writable,
                volatile: &volatile,
                chain: 0,
                folds: None,
            },
            &every,
        )
    });
    match got {
        Err(r) => Ok(Some(refusal(py, r)?)),
        Ok(()) => Ok(None),
    }
}

/// Follow every unit (``awhbitahl_core::compose``) of the calls of ``pc`` from ``ram`` and
/// ``regs``, cut at ``cuts`` into segments ``segs`` (``(start, first, end, regs, stack)``,
/// ``regs`` 16 by ``PcodeVM`` index, ``stack`` ``[(address, value)]``) grouped into ``units`` (``(segments, [(cell, mask)], [(segment,
/// cell, mask, unit or None for its own, column, next, [(unit, export)])], [(cell, mask)]
/// exports)``): a dict of ``failed``, ``detail`` and ``at`` where a
/// run or the composition is refused, else of ``units`` (per unit ``(mu, lam, runs, steps,
/// folded, closed, nodes, moduli, spent)``), ``mu`` and ``lam`` of all their cells together (``lam``
/// 0 where a unit is closed), ``probed`` per unit its cells at each call of ``probes`` (for a
/// closed unit every node it reaches, ascending),
/// ``accesses`` and ``edges`` (uint64 keys), ``cycles`` and ``live`` per segment, ``feed``
/// and ``wrote`` per segment, and ``situations`` ``[(unit, node, links)]``. With ``tables``
/// (``length``, ``addressing``, then the slot tables of ``MPU.slot_calls``) also ``noted``:
/// ``slots``, ``pairs`` (uint64 keys) and ``open`` as ``slot_calls`` places them, ``fetched``
/// (instruction bytes) and ``stored`` (writable bytes), each ``(addresses, 32-byte value
/// bitsets)``, ``kind`` per byte fetched (bit 1 where other than as an operand), and
/// ``early`` (bytes a run loads before storing). With ``every``, ``every`` holds each situation
/// run as ``(class, unit, node, links, next node)``. ``folds``, per unit the upstream units
/// to fold into its state, replaces the choice of them (as ``units``' ``folded`` gives it).
#[pyfunction]
#[pyo3(signature = (ram, regs, pc, acc, max_cycles, cuts, segs, units, writable, volatile, chain, probes=Vec::new(), tables=None, every=false, folds=None))]
#[allow(clippy::too_many_arguments)]
fn compose_units<'py>(
    py: Python<'py>,
    ram: &[u8],
    regs: (u8, u8, u8, u8, u8),
    pc: u16,
    acc: i64,
    max_cycles: u64,
    cuts: Vec<u16>,
    segs: Vec<SegArgs>,
    units: Vec<UnitArgs>,
    writable: Vec<(u32, u32)>,
    volatile: Vec<(u32, u32)>,
    chain: u64,
    probes: Vec<u64>,
    tables: Option<Vec<Bound<'py, PyAny>>>,
    every: bool,
    folds: Option<Vec<Vec<usize>>>,
) -> PyResult<Bound<'py, PyDict>> {
    use awhbitahl_core::compose::{compose_every, Noted, Program};
    let ram: &[u8; 0x10000] = ram
        .try_into()
        .map_err(|_| PyValueError::new_err("ram is 64 KiB"))?;
    let cpu = cpu_of(regs);
    let cut = addr_set_of(&cuts);
    let (segs, units) = specs(segs, units)?;
    let (writable, volatile) = (addr_set(&writable), addr_set(&volatile));
    let noted = match tables {
        None => None,
        Some(t) if t.len() == 6 => {
            let ops = Opcodes {
                length: table(&t[0])?,
                addressing: table(&t[1])?.map(|v| v != 0),
            };
            let slots = Slots {
                accesses: table(&t[2])?,
                indexes: table(&t[3])?.map(|v| v != 0),
                wrap: t[4]
                    .extract::<Vec<u16>>()?
                    .try_into()
                    .map_err(|_| PyValueError::new_err("wrap has one entry per opcode"))?,
                points_x: table(&t[5])?.map(|v| v != 0),
            };
            Some(Noted::new(ops, slots, &writable))
        }
        Some(_) => return Err(PyValueError::new_err("tables are six")),
    };
    let got = py.detach(|| {
        compose_every(
            &Program {
                ram,
                cpu: &cpu,
                pc,
                acc: acc as u8,
                max_cycles,
                cuts: &cut,
                segs: &segs,
                units: &units,
                writable: &writable,
                volatile: &volatile,
                chain,
                folds: folds.as_deref(),
            },
            &probes,
            noted,
            every,
        )
    });
    let c = match got {
        Err(r) => return refusal(py, r),
        Ok(c) => c,
    };
    let out = PyDict::new(py);
    let words = |v: &[u64]| v.iter().flat_map(|k| k.to_le_bytes()).collect::<Vec<u8>>();
    let units: Vec<_> = c
        .units
        .iter()
        .map(|f| {
            (
                f.mu,
                f.lam,
                f.runs,
                f.steps,
                f.folded.clone(),
                f.closed,
                f.nodes,
                f.moduli.clone(),
                f.spent,
            )
        })
        .collect();
    out.set_item("units", units)?;
    out.set_item("mu", c.mu)?;
    out.set_item("lam", c.lam)?;
    let probed: Vec<_> = c.probed.iter().map(|b| PyBytes::new(py, b)).collect();
    out.set_item("probed", probed)?;
    out.set_item("accesses", PyBytes::new(py, &words(&c.accesses)))?;
    out.set_item("edges", PyBytes::new(py, &words(&c.edges)))?;
    out.set_item("cycles", c.cycles)?;
    out.set_item("live", c.live)?;
    out.set_item("feed", c.feed)?;
    out.set_item("wrote", c.wrote)?;
    let sits: Vec<_> = c
        .situations
        .iter()
        .map(|(u, n, l)| (*u, PyBytes::new(py, n), PyBytes::new(py, l)))
        .collect();
    out.set_item("situations", sits)?;
    if every {
        let all: Vec<_> = c
            .every
            .iter()
            .map(|(k, (u, n, l), o)| {
                let b = |v: &[u8]| PyBytes::new(py, v);
                (*k, *u, b(n), b(l), b(o))
            })
            .collect();
        out.set_item("every", all)?;
    }
    out.set_item("exits", c.exits.clone())?;
    if let Some(n) = &c.noted {
        out.set_item("noted", noted_dict(py, n)?)?;
    }
    Ok(out)
}

/// The dict of [`compose_units`]'s ``noted``.
fn noted_dict<'py>(
    py: Python<'py>,
    n: &awhbitahl_core::compose::Noted,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let keys = |set: &awhbitahl_core::taint::FxSet<u64>| {
        let mut v: Vec<u64> = set.iter().copied().collect();
        v.sort_unstable();
        v.iter().flat_map(|k| k.to_le_bytes()).collect::<Vec<u8>>()
    };
    out.set_item("slots", PyBytes::new(py, &keys(&n.placed.keys)))?;
    out.set_item("pairs", PyBytes::new(py, &keys(&n.placed.pairs)))?;
    out.set_item("open", n.placed.open.iter().copied().collect::<Vec<u16>>())?;
    let bits = |v: &[[u64; 4]], at: &[u16]| {
        at.iter()
            .flat_map(|&a| v[a as usize].iter().flat_map(|w| w.to_le_bytes()))
            .collect::<Vec<u8>>()
    };
    let fetched: Vec<u16> = (0..=0xFFFFu16)
        .filter(|&a| n.kind[a as usize] != 0)
        .collect();
    let kinds: Vec<u8> = fetched.iter().map(|&a| n.kind[a as usize]).collect();
    out.set_item(
        "fetched",
        (
            fetched.clone(),
            PyBytes::new(py, &bits(&n.fetched, &fetched)),
        ),
    )?;
    out.set_item("kind", PyBytes::new(py, &kinds))?;
    let stored: Vec<u16> = (0..=0xFFFFu16)
        .filter(|&a| n.stored[a as usize] != [0; 4])
        .collect();
    out.set_item(
        "stored",
        (stored.clone(), PyBytes::new(py, &bits(&n.stored, &stored))),
    )?;
    let early: Vec<u16> = (0..=0xFFFFu16).filter(|&a| n.early[a as usize]).collect();
    out.set_item("early", early)?;
    Ok(out)
}

/// Per segment, a bit-tracking learner's result (as ``Learner.learned``) with ``control``
/// (``{pc: branches}``) over the runs of ``compose_units``'s ``situations``, or where None over
/// ``calls`` calls run whole and cut (``awhbitahl_core::compose::learn_situations``,
/// ``learn_calls``); a refusal's dict where a run is refused.
#[pyfunction]
#[pyo3(signature = (ram, regs, pc, acc, max_cycles, cuts, segs, units, writable, volatile, situations, control, calls=0))]
#[allow(clippy::too_many_arguments)]
fn learn_units<'py>(
    py: Python<'py>,
    ram: &[u8],
    regs: (u8, u8, u8, u8, u8),
    pc: u16,
    acc: i64,
    max_cycles: u64,
    cuts: Vec<u16>,
    segs: Vec<SegArgs>,
    units: Vec<UnitArgs>,
    writable: Vec<(u32, u32)>,
    volatile: Vec<(u32, u32)>,
    situations: Option<Vec<SituationArgs>>,
    control: HashMap<u16, Vec<u16>>,
    calls: usize,
) -> PyResult<Bound<'py, PyAny>> {
    use awhbitahl_core::compose::{learn_calls, learn_situations, Program};
    let ram: &[u8; 0x10000] = ram
        .try_into()
        .map_err(|_| PyValueError::new_err("ram is 64 KiB"))?;
    let cpu = cpu_of(regs);
    let cut = addr_set_of(&cuts);
    let (segs, units) = specs(segs, units)?;
    if situations.iter().flatten().any(|s| s.0 >= units.len()) {
        return Err(PyValueError::new_err(
            "a situation names a unit out of range",
        ));
    }
    let (writable, volatile) = (addr_set(&writable), addr_set(&volatile));
    let control: Vec<(u16, Vec<u16>)> = control.into_iter().collect();
    let got = py.detach(|| {
        let prog = Program {
            ram,
            cpu: &cpu,
            pc,
            acc: acc as u8,
            max_cycles,
            cuts: &cut,
            segs: &segs,
            units: &units,
            writable: &writable,
            volatile: &volatile,
            chain: 0,
            folds: None,
        };
        match &situations {
            Some(sits) => learn_situations(&prog, sits, &control),
            None => learn_calls(&prog, calls, &control),
        }
    });
    match got {
        Err(r) => Ok(refusal(py, r)?.into_any()),
        Ok(ls) => {
            let dicts = ls
                .iter()
                .map(|l| learned_dict(py, l))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, dicts)?.into_any())
        }
    }
}

/// The six opcode tables of ``compose_units`` as a [`Noted`] of every address.
fn noted_of(t: &[Bound<'_, PyAny>]) -> PyResult<awhbitahl_core::compose::Noted> {
    if t.len() != 6 {
        return Err(PyValueError::new_err("tables are six"));
    }
    let ops = Opcodes {
        length: table(&t[0])?,
        addressing: table(&t[1])?.map(|v| v != 0),
    };
    let slots = Slots {
        accesses: table(&t[2])?,
        indexes: table(&t[3])?.map(|v| v != 0),
        wrap: t[4]
            .extract::<Vec<u16>>()?
            .try_into()
            .map_err(|_| PyValueError::new_err("wrap has one entry per opcode"))?,
        points_x: table(&t[5])?.map(|v| v != 0),
    };
    let mut all = AddrSet::default();
    all.insert_range(0, 0x10000);
    Ok(awhbitahl_core::compose::Noted::new(ops, slots, &all))
}

/// ``(tracked, from, columns)`` of core columns: locations, the call each is recorded from
/// and its values.
type ColumnsOut<'py> = (Vec<u32>, Vec<u32>, Vec<Bound<'py, PyBytes>>);

fn columns_out<'py>(py: Python<'py>, c: &awhbitahl_core::planned::Columns) -> ColumnsOut<'py> {
    let cols = c.columns.iter().map(|v| PyBytes::new(py, v)).collect();
    (c.tracked.clone(), c.from.clone(), cols)
}

/// ``(segment, pc, registers, feed)`` of the first run of a class of run.
type ClassOut<'py> = (u32, u16, Bound<'py, PyBytes>, Vec<(u16, u8)>);
/// ``(seg, start, end, pre, post, loose, must, reads, writes)`` of one segment of a unit to
/// close.
type SegPlanArgs = (
    usize,
    u16,
    Option<u16>,
    Vec<(u32, u8)>,
    Vec<(u32, u8)>,
    Vec<(u32, u8, Vec<u8>)>,
    Vec<u32>,
    Vec<u32>,
    Vec<u32>,
);
/// ``(seg, location, mask, values, free)`` of one link of a unit to close.
type LinkPlanArgs = (usize, u32, u8, Vec<u8>, bool);

/// One run of an entry's calls cut into segments, and units closed over it
/// (``awhbitahl_core::planned``): ``ram`` 64 KiB, ``regs`` ``(a, x, y, sp, p)``, ``tables``
/// as ``compose_units`` takes them, the first ``look`` calls run whole.
#[pyclass(module = "awhbitahl._native", name = "Observation")]
pub struct PyObservation(awhbitahl_core::planned::Observation);

#[pymethods]
impl PyObservation {
    #[new]
    #[pyo3(signature = (ram, regs, pc, acc, max_cycles, tables, look=64))]
    fn new(
        ram: &[u8],
        regs: (u8, u8, u8, u8, u8),
        pc: u16,
        acc: i64,
        max_cycles: u64,
        tables: Vec<Bound<'_, PyAny>>,
        look: u32,
    ) -> PyResult<Self> {
        let ram: Box<[u8; 0x10000]> = ram
            .to_vec()
            .into_boxed_slice()
            .try_into()
            .map_err(|_| PyValueError::new_err("ram is 64 KiB"))?;
        let noted = noted_of(&tables)?;
        Ok(PyObservation(awhbitahl_core::planned::Observation::new(
            ram,
            cpu_of(regs),
            pc,
            acc as u8,
            max_cycles,
            look,
            noted,
        )))
    }

    /// Run ``calls`` more calls; raises ``RuntimeError`` where one does not return.
    fn run(&mut self, py: Python<'_>, calls: usize) -> PyResult<()> {
        py.detach(|| self.0.run(calls))
            .map_err(PyRuntimeError::new_err)
    }

    #[getter]
    fn calls(&self) -> u32 {
        self.0.calls
    }

    /// Bytes no state hash covers: each address in ``skip``.
    fn skip(&mut self, skip: Vec<u16>) {
        self.0.skip(&skip);
    }

    /// ``(earlier, later)`` calls whose entries' states hashed alike, or None.
    #[getter]
    fn repeat(&self) -> Option<(u32, u32)> {
        self.0.repeat()
    }

    /// Meet a repeat of the state hash again from call ``from_`` on, its hash cut to ``mask``.
    #[pyo3(signature = (from_, mask=u64::MAX))]
    fn hint_from(&mut self, from_: u32, mask: u64) {
        self.0.hint_from(from_, mask);
    }

    /// The situations every closure ran, those of a refused one included.
    #[getter]
    fn situations(&self) -> u64 {
        self.0.situations
    }

    /// The PC the calls are cut at, None where none was found.
    #[getter]
    fn cut(&self) -> Option<u16> {
        self.0.cut
    }

    /// The memory as the calls run so far leave it.
    fn ram<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.state().0[..])
    }

    /// ``(shapes, shape)``: the sequences of cut arrivals the calls took, and per call the
    /// number of its own as little-endian uint16.
    fn shapes<'py>(&self, py: Python<'py>) -> (Vec<Vec<u16>>, Bound<'py, PyBytes>) {
        let per: Vec<u8> = self.0.shape.iter().flat_map(|s| s.to_le_bytes()).collect();
        (self.0.shapes(), PyBytes::new(py, &per))
    }

    /// The locations any segment reads before writing that some run writes, at each call's
    /// entry: ``(locations, from, columns)``.
    fn at_call<'py>(&self, py: Python<'py>) -> ColumnsOut<'py> {
        columns_out(py, &self.0.at_call)
    }

    /// Per segment, in call order, a dict: ``read`` and ``wrote`` (locations some run read
    /// before writing and wrote), ``must`` (those every run wrote), ``classes``, ``starts``,
    /// ``ends`` (a cut PC, -1 for the return) and ``at_start`` (as ``at_call``, at its starts).
    fn segments<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let sorted = |s: &awhbitahl_core::taint::FxSet<u32>| {
            let mut v: Vec<u32> = s.iter().copied().collect();
            v.sort_unstable();
            v
        };
        let mut out = Vec::new();
        for seg in &self.0.segs {
            let d = PyDict::new(py);
            d.set_item("read", sorted(&seg.read))?;
            d.set_item("wrote", sorted(&seg.wrote))?;
            d.set_item("must", seg.must.as_ref().map(sorted).unwrap_or_default())?;
            d.set_item("classes", seg.classes())?;
            let mut starts: Vec<u16> = seg.starts.iter().copied().collect();
            starts.sort_unstable();
            d.set_item("starts", starts)?;
            let mut ends: Vec<i32> = seg.ends.iter().copied().collect();
            ends.sort_unstable();
            d.set_item("ends", ends)?;
            d.set_item("at_start", columns_out(py, &seg.at_start))?;
            out.push(d);
        }
        Ok(out)
    }

    /// ``{"accesses", "edges", "written"}`` as ``(items, calls)`` in order of first sight
    /// (uint64 access keys ``pc << 17 | store << 16 | address``, uint64 ``pc << 16 | next``,
    /// uint32 locations; uint32 calls), and ``"exits"``.
    fn firsts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let pair = |v: &[(u64, u32)]| {
            let items: Vec<u8> = v.iter().flat_map(|e| e.0.to_le_bytes()).collect();
            let calls: Vec<u8> = v.iter().flat_map(|e| e.1.to_le_bytes()).collect();
            (PyBytes::new(py, &items), PyBytes::new(py, &calls))
        };
        out.set_item("accesses", pair(&self.0.accesses))?;
        out.set_item("edges", pair(&self.0.edges))?;
        let w = &self.0.written_at;
        let items: Vec<u8> = w.iter().flat_map(|e| e.0.to_le_bytes()).collect();
        let calls: Vec<u8> = w.iter().flat_map(|e| e.1.to_le_bytes()).collect();
        out.set_item(
            "written",
            (PyBytes::new(py, &items), PyBytes::new(py, &calls)),
        )?;
        let mut exits: Vec<u16> = self.0.exits.iter().copied().collect();
        exits.sort_unstable();
        out.set_item("exits", exits)?;
        Ok(out)
    }

    /// What the runs showed beside, as ``compose_units``'s ``noted``, with ``"loaded"``: the
    /// addresses some call loads before storing them.
    fn noted<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = noted_dict(py, &self.0.noted)?;
        let early = &self.0.early;
        let loaded: Vec<u16> = (0..=0xFFFFu16).filter(|&a| early[a as usize]).collect();
        out.set_item("loaded", loaded)?;
        Ok(out)
    }

    /// ``(stored, fetched)`` as ``noted()`` gives them, of the same addresses, holding what the
    /// calls alone stored and fetched; None before a unit is closed.
    fn real<'py>(&self, py: Python<'py>) -> Option<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let (stored, fetched) = self.0.real()?;
        let n = &self.0.noted;
        let bits = |v: &[[u64; 4]], keep: &dyn Fn(usize) -> bool| {
            (0..0x10000usize)
                .filter(|&a| keep(a))
                .flat_map(|a| v[a].iter().flat_map(|w| w.to_le_bytes()))
                .collect::<Vec<u8>>()
        };
        Some((
            PyBytes::new(py, &bits(stored, &|a| n.stored[a] != [0; 4])),
            PyBytes::new(py, &bits(fetched, &|a| n.kind[a] != 0)),
        ))
    }

    /// ``(segment, pc, registers, feed)`` of the first run of each class of run, calls' and
    /// situations': ``feed`` the ``(address, value)`` it read before writing that the image
    /// holds otherwise, enough to run it again.
    fn classes<'py>(&self, py: Python<'py>) -> Vec<ClassOut<'py>> {
        let all = self.0.classes.iter();
        all.map(|c| (c.seg, c.pc, PyBytes::new(py, &c.regs), c.feed.clone()))
            .collect()
    }

    /// ``(stored, fetched, classes)``: the values and classes of run that situations hold and
    /// no call has made.
    fn claimed(&self) -> (u64, u64, u64) {
        self.0.claimed()
    }

    /// Per segment, a bit-tracking learner's result (as ``Learner.learned``) over one run of
    /// each class, ``rounds`` times, with ``control`` (``{pc: branches}``); ``hold`` takes
    /// each run's registers as constants.
    #[pyo3(signature = (control, hold, rounds=2))]
    fn learn<'py>(
        &self,
        py: Python<'py>,
        control: HashMap<u16, Vec<u16>>,
        hold: bool,
        rounds: usize,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let control: Vec<(u16, Vec<u16>)> = control.into_iter().collect();
        let got = py.detach(|| self.0.learn(&control, hold, rounds));
        got.iter().map(|l| learned_dict(py, l)).collect()
    }

    /// Close one unit from the state the calls leave: ``segs`` and ``links`` as
    /// ``awhbitahl_core::planned::SegPlan`` and ``LinkPlan`` hold them, ``core`` and ``rest``
    /// ``(address, mask)``, ``rows`` the core's values per phase over ``lam`` phases. A dict
    /// of its counts, or of ``failed``, ``detail`` and ``at`` where a run is refused.
    #[pyo3(signature = (segs, core, lam, rows, rest, links, variable, limit, witnesses=1 << 16))]
    #[allow(clippy::too_many_arguments)]
    fn close<'py>(
        &mut self,
        py: Python<'py>,
        segs: Vec<SegPlanArgs>,
        core: Vec<(u16, u8)>,
        lam: u64,
        rows: &[u8],
        rest: Vec<(u16, u8)>,
        links: Vec<LinkPlanArgs>,
        variable: Vec<u32>,
        limit: u64,
        witnesses: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        use awhbitahl_core::planned::{LinkPlan, SegPlan, UnitPlan};
        let unit = UnitPlan {
            segs: segs
                .into_iter()
                .map(
                    |(seg, start, end, pre, post, loose, must, reads, writes)| SegPlan {
                        seg,
                        start,
                        end,
                        pre,
                        post,
                        loose,
                        must,
                        reads,
                        writes,
                    },
                )
                .collect(),
            core,
            lam,
            rows: rows.to_vec(),
            rest,
            links: links
                .into_iter()
                .map(|(seg, loc, mask, values, free)| LinkPlan {
                    seg,
                    loc,
                    mask,
                    values,
                    free,
                })
                .collect(),
            variable,
            limit,
            witnesses,
        };
        let c = match py.detach(|| self.0.close(&unit)) {
            Err(r) => return refusal(py, r),
            Ok(c) => c,
        };
        let out = PyDict::new(py);
        out.set_item("nodes", c.nodes)?;
        out.set_item("situations", c.situations)?;
        out.set_item("classes", c.classes)?;
        out.set_item("witnesses", c.witnesses)?;
        out.set_item("laps", c.laps)?;
        out.set_item("unreached", c.unreached)?;
        out.set_item("unreached_nodes", c.unreached_nodes)?;
        out.set_item("start_reached", c.start_reached)?;
        out.set_item("only_classes", c.only_classes)?;
        out.set_item("only_stored", c.only_stored)?;
        out.set_item("only_fetched", c.only_fetched)?;
        out.set_item("real_stored", c.real_stored)?;
        out.set_item("strays", c.strays)?;
        out.set_item("refused", c.failed)?;
        out.set_item("pruned", c.pruned)?;
        Ok(out)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Core>()?;
    m.add_class::<PyMachine>()?;
    m.add_class::<PyRemap>()?;
    m.add_class::<PyLearner>()?;
    m.add_class::<PyCensus>()?;
    m.add_class::<PyCancel>()?;
    m.add_class::<PyValued>()?;
    m.add_class::<PyStored>()?;
    m.add_class::<PyInputs>()?;
    m.add_class::<PyDigraph>()?;
    m.add_class::<PyObservation>()?;
    m.add_function(wrap_pyfunction!(periods_of, m)?)?;
    m.add_function(wrap_pyfunction!(least_period, m)?)?;
    m.add_function(wrap_pyfunction!(repeat_of, m)?)?;
    m.add_function(wrap_pyfunction!(follow_units, m)?)?;
    m.add_function(wrap_pyfunction!(compose_units, m)?)?;
    m.add_function(wrap_pyfunction!(verify_transitions, m)?)?;
    m.add_function(wrap_pyfunction!(learn_units, m)?)?;
    m.add("REG", REG)?;
    m.add("CONST", CONST)?;
    m.add("BASE", BASE)?;
    m.add("MAX_SEGMENTS", MAX_SEGMENTS)?;
    m.add("MAX_FORKS", MAX_FORKS)?;
    Ok(())
}
