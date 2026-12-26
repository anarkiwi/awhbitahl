//! `awhbitahl._native`: orbits, certification drivers and their state for Python, over a
//! jennings MPU.
//!
//! A [`Core`] drives its own [`Cpu`] on the registers and memory layout a jennings MPU saves
//! (``NativeMPU.save_state(ram=False)``) over the memory's own RAM, and gives the registers
//! and layout back (``load_state``) after every drive.

mod banked;
mod inputs;
mod pages;
mod search;
mod split;
mod watch;

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use awhbitahl_core::{
    call_edges, cells_digest, orbit, periods, slot_calls, stored_calls, trajectory, value_calls,
    CellSpans, Census, End, Graph, Learn, Opcodes, Placed, Slots, Stored, Valued, CONST, REG,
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
use pyo3::types::{PyBytes, PyDict, PyRange, PyRangeMethods};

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

    /// One call of `pc` with `acc` (as `run_to_rts`) on plain memory: `(stop, edges)`, `stop`
    /// "sp" unless it ended otherwise and `edges` the distinct `pc << 16 | next` of its
    /// consecutive instructions, ascending little-endian uint64. A call whose registers and
    /// memory repeat is not run on to `max_cycles`; it ends as if it were
    /// (`awhbitahl_core::call_edges`).
    fn call_edges<'py>(
        &self,
        py: Python<'py>,
        pc: u16,
        acc: i64,
        max_cycles: u64,
    ) -> PyResult<(&'static str, Bound<'py, PyBytes>)> {
        let got = self.drive(py, true, |cpu, bus, stop| {
            let stopped = || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed);
            RamBus::of(bus.mem)
                .map(|mut ram| call_edges(cpu, &mut ram, pc, acc as u8, max_cycles, stopped))
        })?;
        let (stop, edges) = got.ok_or_else(plain)?;
        Ok((reason(stop), PyBytes::new(py, &le(&edges))))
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
            if cells.is_none() && keep == [(0, 0x10000)] {
                if let Some(ram) = RamBus::of(flat) {
                    return Some(orbit(
                        cpu,
                        &mut pages::Pages::new(ram),
                        pc,
                        acc as u8,
                        max_cycles,
                        limit,
                        rm,
                        &vol,
                        |_, b| b.digest(flat),
                        || stop.load(Ordering::Relaxed) && stop.swap(false, Ordering::Relaxed),
                    ));
                }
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
#[pyclass(module = "awhbitahl._native", name = "Census")]
pub struct PyCensus(pub(crate) Census);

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
/// of the whole-address-space `mask` from the whole-address-space `held`, operand bytes
/// counted by `length` and those forming an address or transfer by `addressing`, and with
/// `pairs` the pairs placed as `Core.slot_calls` places them.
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
        let mut first = awhbitahl_core::taint::FxMap::default();
        let mut next = Vec::new();
        for t in 0..n {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for c in 0..data.len() {
                h = (h ^ at(c, t) as u64).wrapping_mul(0x0100_0000_01B3);
            }
            let mut prior = first.insert(h, t);
            next.push(prior);
            while let Some(m) = prior {
                if !same(m, t) {
                    prior = next[m];
                    continue;
                }
                let lam = t - m;
                let periodic = (m..n - lam).all(|u| same(u, u + lam));
                return periodic.then_some((m, lam));
            }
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

/// ``periods_of(rows, subsets, *, workers=1)``: per column list of ``subsets``, of the uint8 C- or
/// Fortran-contiguous 2-D buffer ``rows`` on those columns, ``((preperiod, period), t)``: the
/// first row equal there to an earlier one (None if none), and the first ``t`` from the
/// preperiod with rows ``t`` and ``t + period`` equal there and rows ``t + 1`` and
/// ``t + 1 + period`` not (None if none).
#[pyfunction]
#[pyo3(signature = (rows, subsets, *, workers=1))]
#[allow(clippy::type_complexity)]
fn periods_of(
    py: Python<'_>,
    rows: &Bound<'_, PyAny>,
    subsets: Vec<Vec<usize>>,
    workers: usize,
) -> PyResult<Vec<(Option<(usize, usize)>, Option<usize>)>> {
    if workers == 0 {
        return Err(PyValueError::new_err("workers must be positive"));
    }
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
        if workers == 1 || subsets.len() < 2 {
            return periods(&cols, &subsets);
        }
        let count = workers.min(std::thread::available_parallelism().map_or(1, usize::from));
        std::thread::scope(|scope| {
            let cols = &cols;
            let mut chunks = subsets.chunks(subsets.len().div_ceil(count));
            let first = chunks.next().unwrap();
            let tasks: Vec<_> = chunks
                .map(|part| scope.spawn(move || periods(cols, part)))
                .collect();
            let mut out = periods(cols, first);
            for task in tasks {
                out.extend(task.join().unwrap());
            }
            out
        })
    });
    Ok(got.into_iter().map(|p| (p.first, p.conflict)).collect())
}

/// A CPU with registers ``(a, x, y, sp, p)``.
fn cpu_of(regs: (u8, u8, u8, u8, u8)) -> Cpu {
    let mut cpu = Cpu::new();
    (cpu.a, cpu.x, cpu.y, cpu.sp) = (regs.0, regs.1, regs.2, regs.3);
    cpu.set_p(regs.4);
    cpu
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

/// The dict of an `awhbitahl_core::compose::Noted`: ``slots``, ``pairs`` and ``open``
/// as ``slot_calls`` places them, ``fetched`` and ``kind`` of each fetched byte, ``stored``.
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

/// The six opcode tables (``compose.tables()``) as an `awhbitahl_core::compose::Noted` of every
/// address.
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
/// (``awhbitahl_core::planned``): ``ram`` the full address space, ``regs`` ``(a, x, y, sp, p)``, ``tables``
/// as ``compose.tables()`` gives them, the first ``look`` calls run whole.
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

    /// What the runs showed beside (as `noted_dict` gives it), with ``"loaded"``: the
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
    m.add_function(wrap_pyfunction!(banked::bank_orbit, m)?)?;
    m.add_class::<Core>()?;
    m.add_class::<PyMachine>()?;
    m.add_class::<PyRemap>()?;
    m.add_class::<PyLearner>()?;
    m.add_class::<PyCensus>()?;
    m.add_class::<PyCancel>()?;
    m.add_class::<PyValued>()?;
    m.add_class::<PyStored>()?;
    m.add_class::<PyDigraph>()?;
    m.add_class::<PyObservation>()?;
    search::register(m)?;
    m.add_class::<watch::PyWatch>()?;
    m.add_class::<watch::PyCopies>()?;
    m.add_function(wrap_pyfunction!(inputs::decided, m)?)?;
    m.add_function(wrap_pyfunction!(periods_of, m)?)?;
    m.add_function(wrap_pyfunction!(least_period, m)?)?;
    m.add_function(wrap_pyfunction!(repeat_of, m)?)?;
    m.add("REG", REG)?;
    m.add("CONST", CONST)?;
    Ok(())
}
