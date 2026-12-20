//! Exact joint orbits over a fixed set of ROM overlays and output windows.
use jennings_core::{base_of, run_to_rts, Base, Bus, Cpu, Stop};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Clone, Copy)]
enum Source {
    Ram,
    Rom(u8),
    Output,
}

// PC, store, bank, slot, address, value, opcode, unindexed operand or pointer.
type Operand = (u16, bool, u8, u8, u16, u8, u8, u16);

#[derive(Default)]
struct Operands {
    op: u8,
    bytes: [u8; 2],
    pointer: [u8; 2],
    first: u16,
    slot: u8,
    rows: HashSet<Operand>,
    indirect: Option<u16>,
    jumps: HashSet<(u16, u8, u16, u16)>,
}

impl Operands {
    fn fetch(&mut self, offset: u16, v: u8) {
        if self.indirect.is_some() {
            return;
        }
        match offset {
            0 => {
                self.op = v;
                self.slot = 0;
                self.bytes = [0; 2];
            }
            1 | 2 => {
                self.bytes[offset as usize - 1] = v;
                if self.op == 0x6C && offset == 2 {
                    self.indirect = Some(u16::from_le_bytes(self.bytes));
                }
            }
            _ => {}
        }
    }

    fn record(&mut self, pc: u16, store: bool, bank: u8, addr: u16, value: u8) {
        let i = self.slot;
        if i == 0 {
            self.first = addr;
        }
        let base = if i < 2 {
            self.pointer[i as usize] = value;
            u16::from_le_bytes(self.bytes)
        } else if base_of(self.op) == Base::IndY {
            u16::from_le_bytes(self.pointer)
        } else {
            self.first
        };
        self.rows
            .insert((pc, store, bank, i, addr, value, self.op, base));
        self.slot += 1;
    }
}

struct Memory<'a> {
    initial: &'a [u8],
    ram: Vec<u8>,
    delta: BTreeMap<u16, u8>,
    map: Vec<Source>,
    volatile: Vec<bool>,
    pull: u8,
    lift: bool,
    raw_port: bool,
    split: Option<crate::split::Split>,
    refused: Option<u16>,
    log: Vec<Vec<u64>>,
    tracing: bool,
    operands: Option<Operands>,
    last: Option<u16>,
    entry_sp: u8,
    heights: HashSet<(u16, i16)>,
    ports: HashSet<(u8, u8)>,
    writes: HashSet<(u16, u8)>,
    banks: HashSet<(u16, u8)>,
    edges: HashSet<(u16, u16)>,
    accesses: HashSet<(u16, bool, u8, u16)>,
    fetches: HashSet<(u16, u8, u8)>,
}

impl Memory<'_> {
    fn bank(&self) -> u8 {
        (self.ram[1] | !self.ram[0]) & 7
    }
    fn access(&mut self, a: u16, store: bool, value: u8) {
        let pc = self.last.unwrap();
        let bank = self.bank();
        if let Some(ops) = &mut self.operands {
            ops.record(pc, store, bank, a, value);
        } else {
            self.accesses.insert((pc, store, bank, a));
        }
        if self.tracing {
            let key = (u64::from(pc) << 17) | (u64::from(store) << 16) | u64::from(a);
            self.log.last_mut().unwrap().push(key);
        }
    }
    fn source(&self, a: u16) -> Source {
        self.map[self.bank() as usize * 65536 + a as usize]
    }
}

impl Bus for Memory<'_> {
    fn sync(&mut self, cpu: &Cpu) {
        let bank = self.bank();
        if let Some(ops) = &mut self.operands {
            if let (Some(pc), Some(pointer)) = (self.last, ops.indirect.take()) {
                ops.jumps.insert((pc, bank, pointer, cpu.pc));
            }
            ops.fetch(0, cpu.op);
        }
        if let Some(split) = &mut self.split {
            if !split.sync(cpu, &self.delta) {
                self.split = None;
            }
        }
        if self.lift {
            self.heights
                .insert((cpu.pc, i16::from(cpu.sp) - i16::from(self.entry_sp)));
        }
        self.banks.insert((cpu.pc, bank));
        if let Some(prev) = self.last.replace(cpu.pc) {
            self.edges.insert((prev, cpu.pc));
        }
    }
    fn read(&mut self, a: u16) -> u8 {
        match self.source(a) {
            Source::Rom(v) => return v,
            Source::Output => self.refused = Some(a),
            Source::Ram if self.volatile[a as usize] => self.refused = Some(a),
            Source::Ram => {}
        }
        if let Some(split) = &mut self.split {
            split.touch(a);
        }
        self.raw_port |= a < 2;
        if a == 1 {
            (self.ram[1] & self.ram[0]) | (!self.ram[0] & self.pull)
        } else {
            self.ram[a as usize]
        }
    }
    fn write(&mut self, a: u16, v: u8) {
        if matches!(self.source(a), Source::Output) {
            return;
        }
        if let Some(split) = &mut self.split {
            split.touch(a);
        }
        if self.lift && self.last.is_some() {
            self.writes.insert((a, v));
        }
        self.ram[a as usize] = v;
        if v == self.initial[a as usize] {
            self.delta.remove(&a);
        } else {
            self.delta.insert(a, v);
        }
    }
    fn fetch(&mut self, a: u16) -> u8 {
        let v = self.read(a);
        if let (Some(ops), Some(pc)) = (&mut self.operands, self.last) {
            ops.fetch(a.wrapping_sub(pc), v);
        }
        self.fetches.insert((a, self.bank(), v));
        v
    }
    fn load(&mut self, a: u16) -> u8 {
        let v = self.read(a);
        self.access(a, false, v);
        v
    }
    fn store(&mut self, a: u16, v: u8) {
        self.access(a, true, v);
        self.write(a, v)
    }
}

type ResultSets = (
    usize,
    Option<usize>,
    Option<[usize; 2]>,
    HashSet<(u16, u8)>,
    HashSet<(u16, u16)>,
    HashSet<(u16, bool, u8, u16)>,
    HashSet<(u16, u8, u8)>,
    HashSet<(u16, i16)>,
    HashSet<(u8, u8)>,
    HashSet<(u16, u8)>,
    u64,
    (
        Vec<Vec<u64>>,
        HashSet<Operand>,
        HashSet<(u16, u8, u16, u16)>,
    ),
);
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn bank_orbit(
    image: &[u8],
    regs: (u8, u8, u8, u8, u8),
    pull: u8,
    pc: u16,
    roms: HashMap<(u8, u16), Vec<u8>>,
    io: HashMap<(u8, u16), usize>,
    volatile: Vec<(usize, usize)>,
    cycles: u64,
    limit: usize,
    close: bool,
    lift: bool,
    cut: Option<u16>,
    trace_calls: Option<usize>,
) -> PyResult<ResultSets> {
    if pull & 7 != 7 {
        return Err(PyValueError::new_err("low port inputs must pull high"));
    }
    if image.len() != 65536 {
        return Err(PyValueError::new_err("expected 64 KiB"));
    }
    let mut map = vec![Source::Ram; 8 * 65536];
    for ((bank, start), size, data) in roms
        .into_iter()
        .map(|(k, v)| (k, v.len(), Some(v)))
        .chain(io.into_iter().map(|(k, n)| (k, n, None)))
    {
        if bank >= 8 || start < 2 || size > 65536 - start as usize {
            return Err(PyValueError::new_err("invalid bank window"));
        }
        let lo = bank as usize * 65536 + start as usize;
        for (i, s) in map[lo..lo + size].iter_mut().enumerate() {
            if !matches!(s, Source::Ram) {
                return Err(PyValueError::new_err("overlapping bank windows"));
            }
            *s = data.as_ref().map_or(Source::Output, |v| Source::Rom(v[i]));
        }
    }
    let mut mask = vec![false; 65536];
    for (lo, hi) in volatile {
        mask.get_mut(lo..hi)
            .ok_or_else(|| PyValueError::new_err("invalid volatile range"))?
            .fill(true);
    }
    let mut bus = Memory {
        initial: image,
        ram: image.to_vec(),
        delta: BTreeMap::new(),
        map,
        volatile: mask,
        pull,
        lift,
        raw_port: lift,
        split: cut.filter(|_| close).map(crate::split::Split::new),
        refused: None,
        last: None,
        log: Vec::new(),
        tracing: false,
        operands: (!lift && trace_calls.is_none()).then(Operands::default),
        entry_sp: regs.3.wrapping_sub(2),
        heights: HashSet::new(),
        ports: HashSet::new(),
        writes: HashSet::new(),
        banks: HashSet::new(),
        edges: HashSet::new(),
        accesses: HashSet::new(),
        fetches: HashSet::new(),
    };
    let mut cpu = super::cpu_of(regs);
    let mut seen = HashMap::new();
    for n in 0..=limit {
        let repeat = if close {
            let state = (
                cpu.x,
                cpu.y,
                cpu.sp,
                cpu.p(),
                bus.delta
                    .range(2..)
                    .map(|(&a, &v)| (a, v))
                    .collect::<Vec<_>>(),
                if bus.raw_port {
                    [bus.ram[0], bus.ram[1]]
                } else {
                    [bus.ram[0] & 7, bus.ram[1] & 7]
                },
            );
            let port = [bus.ram[0], bus.ram[1]];
            seen.insert(state, (n, port)).map(|(at, _)| at)
        } else {
            None
        };
        let parts = match &mut bus.split {
            Some(split) if n > 0 => match split.finish(&cpu, &bus.delta, n, cycles) {
                Ok(result) => result,
                Err(()) => {
                    bus.split = None;
                    None
                }
            },
            _ => None,
        };
        if parts.is_some() || repeat.is_some() || ((!close || trace_calls.is_some()) && n == limit)
        {
            let ops = bus.operands.unwrap_or_default();
            return Ok((
                n,
                repeat,
                parts,
                bus.banks,
                bus.edges,
                bus.accesses,
                bus.fetches,
                bus.heights,
                bus.ports,
                bus.writes,
                cpu.cycles,
                (bus.log, ops.rows, ops.jumps),
            ));
        }
        if n == limit {
            break;
        }
        if lift {
            bus.ports.insert((bus.ram[0], bus.ram[1]));
        }
        bus.tracing = n < trace_calls.unwrap_or_default();
        if bus.tracing {
            bus.log.push(Vec::new());
        }
        bus.last = None;
        let raw = bus.raw_port;
        let stop = run_to_rts(&mut cpu, &mut bus, pc, 0, None, cycles, None, || false);
        // A first port read makes the full latches observable for every candidate cycle.
        if !raw && bus.raw_port {
            seen = seen
                .into_iter()
                .map(|(mut key, value)| {
                    key.5 = value.1;
                    (key, value)
                })
                .collect();
        }
        if let Some(a) = bus.refused {
            return Err(PyRuntimeError::new_err(format!(
                "volatile read at ${a:04X}"
            )));
        }
        if stop != Stop::Sp {
            return Err(PyRuntimeError::new_err(format!("call {n} ends {stop:?}")));
        }
    }
    Err(PyRuntimeError::new_err("banked orbit exceeds call limit"))
}
