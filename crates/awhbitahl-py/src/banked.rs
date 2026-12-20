//! Exact joint orbits over a fixed set of ROM overlays and output windows.
use jennings_core::{run_to_rts, Bus, Cpu, Stop};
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
    fn access(&mut self, a: u16, store: bool) {
        let pc = self.last.unwrap();
        self.accesses.insert((pc, store, self.bank(), a));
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
        if let Some(split) = &mut self.split {
            if !split.sync(cpu, &self.delta) {
                self.split = None;
            }
        }
        if self.lift {
            self.heights
                .insert((cpu.pc, i16::from(cpu.sp) - i16::from(self.entry_sp)));
        }
        self.banks.insert((cpu.pc, self.bank()));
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
        self.fetches.insert((a, self.bank(), v));
        v
    }
    fn load(&mut self, a: u16) -> u8 {
        self.access(a, false);
        self.read(a)
    }
    fn store(&mut self, a: u16, v: u8) {
        self.access(a, true);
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
    Vec<Vec<u64>>,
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
                bus.log,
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
