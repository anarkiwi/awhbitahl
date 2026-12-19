//! One observed run of an entry's calls, cut into segments, and units closed over what it
//! showed (`docs/planned.md`).
//!
//! [`Observation::run`] plays calls once: each segment's run is classed by its instructions
//! and accesses, a new class is noted in full, and every run adds the values it stores and
//! the columns of the locations some segment reads before writing. [`Observation::learn`]
//! taints one run of each class. [`Observation::close`] closes one unit from the state the
//! run reached, keyed on its core's phase, and says which of its situations the calls reach.

use crate::compose::{
    enter, refuse, run_segment, Exit, Noted, Noting, Ram, Refusal, Watcher, EARLY, START_REGS,
};
use crate::facts::Placed;
use crate::memo::{regs, set_regs};
use crate::taint::{Fx, FxMap, FxSet, Learn, Learned, Observed, REG};
use jennings_core::access::{access_key, base_of, Accesses, Base};
use jennings_core::bus::Bus;
use jennings_core::cpu::Cpu;
use jennings_core::run::{returned, AddrSet, Stop};

const LOCS: usize = REG as usize + 16;
const SP: u32 = REG + 3;
const JSR: u8 = 0x20;

/// The value location `loc` holds.
#[inline]
fn value(ram: &Ram, cpu: &Cpu, loc: u32) -> u8 {
    if loc >= REG {
        regs(cpu)[(loc - REG) as usize]
    } else {
        ram.0[loc as usize]
    }
}

/// A RAM image that classes a run by its instructions and data accesses, logs each byte
/// written to put it back, and tells [`Noted`] each byte written and each fetch of a byte
/// once written.
struct Fast<'a> {
    ram: &'a mut Ram,
    n: &'a mut Noted,
    hot: &'a mut [bool],
    log: &'a mut Vec<(u16, u8)>,
    floor: Option<&'a mut Floor>,
    /// Whether the run is of a call, not of a situation.
    real: bool,
    extra: &'a mut Vec<(bool, u16, u8)>,
    class: Fx,
    at: u16,
}

/// A hash of the locations tracked at each call's entry, those `skip` holds and the stack
/// pointer aside, and the first call each hash was met at since the locations last changed.
struct Hashed {
    skip: Vec<bool>,
    mask: u64,
    first: FxMap<u64, u32>,
    from: u32,
    repeat: Option<(u32, u32)>,
    armed: bool,
    stop: bool,
}

#[inline(always)]
fn mix(key: u64) -> u64 {
    let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Hashed {
    fn new() -> Self {
        let mut skip = vec![false; LOCS];
        skip[SP as usize] = true;
        Hashed {
            skip,
            mask: u64::MAX,
            first: FxMap::default(),
            from: 0,
            repeat: None,
            armed: false,
            stop: false,
        }
    }

    /// Meet call `call`'s hash `h`: a repeat where an earlier call since `from` had it.
    fn meet(&mut self, h: u64, call: u32) {
        match self.first.entry(h & self.mask) {
            std::collections::hash_map::Entry::Occupied(e) => {
                if self.armed && self.repeat.is_none() && call >= self.from {
                    self.repeat = Some((*e.get(), call));
                    self.stop = true;
                }
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(call);
            }
        }
    }

    /// The locations tracked change from call `call` on: no earlier hash is comparable.
    fn renew(&mut self, call: u32) {
        self.first.clear();
        self.from = self.from.max(call);
    }
}

/// Per byte, a set of values.
pub type Values = [[u64; 4]];

/// The values stores left and fetches met in the calls observed, per byte.
struct Floor {
    stored: Vec<[u64; 4]>,
    fetched: Vec<[u64; 4]>,
}

#[inline(always)]
fn has(bits: &[[u64; 4]], a: usize, v: u8) -> bool {
    bits[a][v as usize >> 6] >> (v & 63) & 1 != 0
}

impl Bus for Fast<'_> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.ram.0[addr as usize]
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.log.push((addr, self.ram.0[addr as usize]));
        self.hot[addr as usize] = true;
        self.n.wrote(addr, v);
        if let Some(f) = self.floor.as_mut() {
            if !has(&f.stored, addr as usize, v) && has(&self.n.stored, addr as usize, v) {
                if self.real {
                    f.stored[addr as usize][v as usize >> 6] |= 1 << (v & 63);
                } else {
                    self.extra.push((true, addr, v));
                }
            }
        }
        self.ram.0[addr as usize] = v;
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.class.add(access_key(self.at, false, addr));
        self.ram.0[addr as usize]
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.class.add(access_key(self.at, true, addr));
        self.write(addr, v)
    }

    #[inline(always)]
    fn sync(&mut self, cpu: &Cpu) {
        let op = self.ram.0[cpu.pc as usize];
        self.at = cpu.pc;
        let mut key = (cpu.pc as u64) << 8 | op as u64;
        if base_of(op) == Base::IndY {
            key |= (cpu.y as u64 | 0x100) << 24;
        }
        for j in 0..self.n.ops.length[op as usize].max(1) as u16 {
            let a = cpu.pc.wrapping_add(j) as usize;
            let v = self.ram.0[a];
            key = key << 8 ^ v as u64;
            if self.hot[a] {
                self.n.fetched[a][v as usize >> 6] |= 1 << (v & 63);
                if let Some(f) = self.floor.as_mut() {
                    if !has(&f.fetched, a, v) {
                        if self.real {
                            f.fetched[a][v as usize >> 6] |= 1 << (v & 63);
                        } else {
                            self.extra.push((false, a as u16, v));
                        }
                    }
                }
            }
        }
        self.class.add(key);
    }
}

/// A RAM image that classes a run by its instructions and its accesses of `written`, and
/// logs each byte written to put it back.
struct Keyed<'a> {
    ram: &'a mut Ram,
    written: &'a AddrSet,
    log: Vec<(u16, u8)>,
    class: Fx,
    at: u16,
}

impl Bus for Keyed<'_> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.ram.0[addr as usize]
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.log.push((addr, self.ram.0[addr as usize]));
        self.ram.0[addr as usize] = v;
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        if self.written.contains(addr) {
            self.class.add(access_key(self.at, false, addr));
        }
        self.ram.0[addr as usize]
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.class.add(access_key(self.at, true, addr));
        self.write(addr, v)
    }

    #[inline(always)]
    fn sync(&mut self, cpu: &Cpu) {
        self.at = cpu.pc;
        let op = self.ram.0[cpu.pc as usize];
        self.class.add((cpu.pc as u64) << 8 | op as u64);
    }
}

/// [`run_segment`] with nothing watched.
fn run_fast<B: Bus>(cpu: &mut Cpu, bus: &mut B, cuts: &AddrSet, base: u8, end: u64) -> Exit {
    let mut first = true;
    loop {
        if cpu.sp >= base {
            return match returned(cpu, base as i32) {
                Stop::Sp => Exit::Return,
                left => Exit::Stop(left),
            };
        }
        if cpu.cycles >= end {
            return Exit::Stop(Stop::Cycles);
        }
        if cpu.jammed {
            return Exit::Stop(Stop::Jam);
        }
        if !first && cuts.contains(cpu.pc) {
            return Exit::Cut(cpu.pc);
        }
        first = false;
        cpu.step(bus);
    }
}

/// What every run of one class of a segment's runs does alike.
#[derive(Default)]
struct Info {
    /// `load << 16 | address` of each data address's first access.
    firsts: Vec<u32>,
    /// The locations read before written and those written, ascending.
    feed: Vec<u32>,
    wrote: Vec<u32>,
    /// Of a whole call looked at, each PC with its arrivals, in order of first arrival.
    arrivals: Vec<(u16, u32)>,
}

/// The first run of a class of a segment's runs: where it started, to run it again.
#[derive(Clone, Debug)]
pub struct Class {
    pub seg: u32,
    pub pc: u16,
    pub regs: [u8; 16],
    /// `(address, value)` of the memory it read before writing that the image holds otherwise.
    pub feed: Vec<(u16, u8)>,
}

/// Columns of locations: per tracked location, its value at each visit from call `from` on.
#[derive(Default)]
pub struct Columns {
    pub tracked: Vec<u32>,
    pub from: Vec<u32>,
    pub columns: Vec<Vec<u8>>,
    at: FxMap<u32, usize>,
}

impl Columns {
    /// Track `loc` from call `from` on; whether it was not tracked.
    fn track(&mut self, loc: u32, from: u32) -> bool {
        if self.at.contains_key(&loc) {
            return false;
        }
        self.at.insert(loc, self.tracked.len());
        self.tracked.push(loc);
        self.from.push(from);
        self.columns.push(Vec::new());
        true
    }

    #[inline]
    fn push(&mut self, ram: &Ram, cpu: &Cpu) {
        for (col, &loc) in self.columns.iter_mut().zip(&self.tracked) {
            col.push(value(ram, cpu, loc));
        }
    }

    /// [`Columns::push`], with the hash of the values pushed but at locations `skip` holds.
    #[inline]
    fn push_hashed(&mut self, ram: &Ram, cpu: &Cpu, skip: &[bool]) -> u64 {
        let mut h = 0;
        for (col, &loc) in self.columns.iter_mut().zip(&self.tracked) {
            let v = value(ram, cpu, loc);
            col.push(v);
            if !skip[loc as usize] {
                h ^= mix((loc as u64) << 8 | v as u64);
            }
        }
        h
    }
}

/// What the runs of the segment at one place of the calls showed.
#[derive(Default)]
pub struct Seg {
    /// The locations some run read before writing, and those some run wrote.
    pub read: FxSet<u32>,
    pub wrote: FxSet<u32>,
    /// The locations every run wrote.
    pub must: Option<FxSet<u32>>,
    /// Class to its number among this segment's classes.
    classes: FxMap<u64, u32>,
    info: Vec<Info>,
    /// The locations read that some run of any segment writes, at each of its starts.
    pub at_start: Columns,
    /// The PCs its runs start at and the exits they take (a cut PC, `-1` for the return).
    pub starts: FxSet<u16>,
    pub ends: FxSet<i32>,
}

impl Seg {
    /// The classes of its runs.
    pub fn classes(&self) -> usize {
        self.info.len()
    }
}

/// What the instruction arrivals of the whole calls looked at show.
#[derive(Default)]
struct Look {
    /// Per PC, the fewest and most arrivals in a call and the calls it arrived in.
    arrivals: FxMap<u16, (u32, u32, u32)>,
    entered: FxSet<u16>,
    order: Vec<u16>,
    calls: u32,
}

/// What a closure's run of a class not seen before noted, kept apart so that only a class
/// some situation the calls reach runs adds it to the facts.
struct Kept {
    seg: u32,
    n: u32,
    accesses: Vec<u64>,
    edges: Vec<u64>,
    exit: Option<u16>,
    log: Vec<u64>,
    bases: Vec<u16>,
    trail: Vec<(u16, u8)>,
}

/// The facts noted when a closure starts.
struct Snapshot {
    placed: Placed,
    fetched: Vec<[u64; 4]>,
    kind: Vec<u8>,
    stored: Vec<[u64; 4]>,
    early: Vec<bool>,
    accesses: usize,
    edges: usize,
    access_seen: FxSet<u64>,
    edge_seen: FxSet<u64>,
    exits: FxSet<u16>,
}

/// One run of an entry's calls and what it showed.
pub struct Observation {
    image: Box<[u8; 0x10000]>,
    ram: Ram,
    cpu: Cpu,
    pc: u16,
    acc: u8,
    max_cycles: u64,
    cuts: AddrSet,
    /// The calls run whole before a cut is chosen, and the cut.
    look: u32,
    seen: Look,
    pub cut: Option<u16>,
    pub calls: u32,
    pub segs: Vec<Seg>,
    /// The locations any segment tracks, at each call's entry.
    pub at_call: Columns,
    shapes: FxMap<Vec<u16>, u16>,
    /// Per call, the number of its sequence of cut arrivals among [`Observation::shapes`].
    pub shape: Vec<u16>,
    written: Vec<bool>,
    /// `(location, call)`: each location written, with the call that first wrote it.
    pub written_at: Vec<(u32, u32)>,
    access_seen: FxSet<u64>,
    edge_seen: FxSet<u64>,
    /// `(access key, call)` and `(edge key, call)` in order of first sight.
    pub accesses: Vec<(u64, u32)>,
    pub edges: Vec<(u64, u32)>,
    pub exits: FxSet<u16>,
    pub noted: Noted,
    hot: Vec<bool>,
    first_at: Vec<u32>,
    /// Per address, whether some call loads it before storing it.
    pub early: Vec<bool>,
    pub classes: Vec<Class>,
    w: Watcher,
    log: Vec<(u16, u8)>,
    floor: Option<Floor>,
    extra: Vec<(bool, u16, u8)>,
    known: Vec<usize>,
    closing: bool,
    /// `(segment, class)` of the classes past `known` that a call ran.
    met: FxSet<(u32, u32)>,
    /// The situations every closure ran, those of a refused one included.
    pub situations: u64,
    kept: Vec<Kept>,
    hashed: Hashed,
    was: Was,
}

/// Per byte, the value it held before the run being noted, where `at` is the run's `stamp`.
struct Was {
    at: Vec<u32>,
    value: Vec<u8>,
    stamp: u32,
}

/// How a run of calls ended early.
pub type Ended = String;

impl Observation {
    /// An observation of the calls of `pc` with `A = acc` from `ram` and `cpu`, the first
    /// `look` run whole; `noted` takes what the runs show.
    pub fn new(
        ram: Box<[u8; 0x10000]>,
        cpu: Cpu,
        pc: u16,
        acc: u8,
        max_cycles: u64,
        look: u32,
        noted: Noted,
    ) -> Self {
        Observation {
            hashed: Hashed::new(),
            was: Was {
                at: vec![0; 0x10000],
                value: vec![0; 0x10000],
                stamp: 0,
            },
            image: ram.clone(),
            ram: Ram(ram),
            cpu,
            pc,
            acc,
            max_cycles,
            cuts: AddrSet::default(),
            look,
            seen: Look::default(),
            cut: None,
            calls: 0,
            segs: Vec::new(),
            at_call: Columns::default(),
            shapes: FxMap::default(),
            shape: Vec::new(),
            written: vec![false; LOCS],
            written_at: Vec::new(),
            access_seen: FxSet::default(),
            edge_seen: FxSet::default(),
            accesses: Vec::new(),
            edges: Vec::new(),
            exits: FxSet::default(),
            noted,
            hot: vec![false; 0x10000],
            first_at: vec![0; 0x10000],
            early: vec![false; 0x10000],
            classes: Vec::new(),
            w: Watcher::new(),
            log: Vec::new(),
            floor: None,
            extra: Vec::new(),
            known: Vec::new(),
            closing: false,
            met: FxSet::default(),
            situations: 0,
            kept: Vec::new(),
        }
    }

    /// The memory and registers as the calls run so far leave them.
    pub fn state(&self) -> (&[u8; 0x10000], &Cpu) {
        (&self.ram.0, &self.cpu)
    }

    /// The sequences of cut arrivals the calls took, by number.
    pub fn shapes(&self) -> Vec<Vec<u16>> {
        let mut out = vec![Vec::new(); self.shapes.len()];
        for (s, &k) in &self.shapes {
            out[k as usize] = s.clone();
        }
        out
    }

    /// Run `calls` more calls, or, once [`Observation::hint_from`] is asked, up to the call
    /// after the first entry whose state's hash an earlier entry had; why the run ended
    /// early, where it did.
    pub fn run(&mut self, calls: usize) -> Result<(), Ended> {
        for _ in 0..calls {
            self.call()?;
            if self.cut.is_none() && self.calls == self.look {
                self.choose();
            }
            if std::mem::take(&mut self.hashed.stop) {
                break;
            }
        }
        Ok(())
    }

    /// Bytes no state hash covers: each address in `skip`.
    pub fn skip(&mut self, skip: &[u16]) {
        for &a in skip {
            self.hashed.skip[a as usize] = true;
        }
        self.hashed.renew(self.calls);
    }

    /// `(earlier, later)` calls whose entries' states hashed alike, the first met from the
    /// call `from` set last on.
    pub fn repeat(&self) -> Option<(u32, u32)> {
        self.hashed.repeat
    }

    /// Meet a repeat of the state hash again, from call `from` on, its hash cut to `mask`.
    pub fn hint_from(&mut self, from: u32, mask: u64) {
        self.hashed.armed = true;
        self.hashed.repeat = None;
        self.hashed.from = from;
        if mask != self.hashed.mask {
            self.hashed.mask = mask;
            self.hashed.first.clear();
        }
    }

    fn call(&mut self) -> Result<(), Ended> {
        let call = self.calls;
        let h = self
            .at_call
            .push_hashed(&self.ram, &self.cpu, &self.hashed.skip);
        self.hashed.meet(h, call);
        let base = self.cpu.sp;
        let end = self.cpu.cycles + self.max_cycles;
        let mut shape = Vec::new();
        let mut k = 0;
        loop {
            if k == self.segs.len() {
                let mut seg = Seg::default();
                seg.at_start.track(SP, call);
                self.segs.push(seg);
            }
            self.segs[k].at_start.push(&self.ram, &self.cpu);
            let before = self.cpu.clone();
            let (exit, class) = self.plain(k == 0, base, end);
            let n = match self.segs[k].classes.get(&class) {
                Some(&n) => n as usize,
                None => self.fresh(k, class, &before, exit, base),
            };
            if self.known.get(k).is_some_and(|&known| n >= known) {
                self.met.insert((k as u32, n as u32));
            }
            for &e in &self.segs[k].info[n].firsts {
                let a = (e & 0xFFFF) as usize;
                if self.first_at[a] != call + 1 {
                    self.first_at[a] = call + 1;
                    self.early[a] |= e >> 16 != 0;
                }
            }
            if call < self.look {
                self.arrived(call, n);
            }
            match exit {
                Exit::Cut(pc) => shape.push(pc),
                Exit::Return => break,
                Exit::Stop(s) => return Err(format!("call {call} ends {s:?}")),
            }
            k += 1;
        }
        let next = self.shapes.len() as u16;
        self.shape.push(*self.shapes.entry(shape).or_insert(next));
        self.calls += 1;
        Ok(())
    }

    /// One run of a segment from the state held, its stores told to [`Noted`] and logged:
    /// how it ended and its class (its instructions, accesses, pointer indexes and end).
    fn plain(&mut self, first: bool, base: u8, end: u64) -> (Exit, u64) {
        self.log.clear();
        let mut fast = Fast {
            ram: &mut self.ram,
            n: &mut self.noted,
            hot: &mut self.hot,
            log: &mut self.log,
            floor: self.floor.as_mut(),
            real: !self.closing,
            extra: &mut self.extra,
            class: Fx::default(),
            at: 0,
        };
        if first {
            for byte in [0x00, 0x01] {
                fast.write(0x100 | self.cpu.sp as u16, byte);
                self.cpu.sp = self.cpu.sp.wrapping_sub(1);
            }
            self.cpu.a = self.acc;
            self.cpu.pc = self.pc;
        }
        let exit = run_fast(&mut self.cpu, &mut fast, &self.cuts, base, end);
        let mut class = fast.class;
        class.add(match exit {
            Exit::Cut(pc) => pc as u64,
            Exit::Return => 0x10000,
            Exit::Stop(_) => 0x10001,
        });
        (exit, class.0)
    }

    /// The run just made, of a class not seen at segment `k`, made again from `before` with
    /// everything watched and noted; its class's number.
    fn fresh(&mut self, k: usize, class: u64, before: &Cpu, exit: Exit, base: u8) -> usize {
        let call = self.calls;
        let after = self.cpu.clone();
        for &(a, old) in self.log.iter().rev() {
            self.ram.0[a as usize] = old;
        }
        self.cpu = before.clone();
        self.noted.stamp += 1;
        self.noted.last = None;
        self.w.start();
        if k == 0 {
            enter(&mut self.cpu, &mut self.ram, &mut self.w, self.pc, self.acc);
        }
        let end = before.cycles + self.max_cycles;
        if self.closing {
            self.noted.trail = Some(Vec::new());
        }
        let (log, bases) = {
            let mut acc = Accesses::with_bases(&mut self.ram, None);
            let mut noting = Noting {
                inner: &mut acc,
                n: &mut self.noted,
            };
            run_segment(
                &mut self.cpu,
                &mut noting,
                &mut self.w,
                &self.cuts,
                base,
                end,
            );
            let n = &mut self.noted;
            n.placed
                .add(&acc.log, &acc.bases, &self.image[..], &n.slots);
            let bases = if self.closing {
                acc.bases.clone()
            } else {
                Vec::new()
            };
            (std::mem::take(&mut acc.log), bases)
        };
        let trail = self.noted.trail.take();
        self.cpu = after;
        self.was.stamp += 1;
        for &(a, old) in &self.log {
            if self.was.at[a as usize] != self.was.stamp {
                self.was.at[a as usize] = self.was.stamp;
                self.was.value[a as usize] = old;
            }
        }
        let was = &self.was;
        let held = |l: u32| {
            if was.at[l as usize] == was.stamp {
                was.value[l as usize]
            } else {
                self.ram.0[l as usize]
            }
        };
        let feed: Vec<(u16, u8)> = self
            .w
            .feed
            .iter()
            .filter(|&&l| l < REG && held(l) != self.image[l as usize])
            .map(|&l| (l as u16, held(l)))
            .collect();
        self.classes.push(Class {
            seg: k as u32,
            pc: before.pc,
            regs: regs(before),
            feed,
        });
        for &key in &self.w.accesses {
            if self.access_seen.insert(key) {
                self.accesses.push((key, call));
            }
        }
        let last = match (exit, self.w.prev) {
            (Exit::Cut(pc), Some(p)) => Some((p as u64) << 16 | pc as u64),
            (Exit::Return, Some(p)) => {
                self.exits.insert(p);
                None
            }
            _ => None,
        };
        for &key in self.w.edges.iter().chain(last.iter()) {
            if self.edge_seen.insert(key) {
                self.edges.push((key, call));
            }
        }
        if let Some(trail) = trail {
            self.kept.push(Kept {
                seg: k as u32,
                n: self.segs[k].info.len() as u32,
                accesses: self.w.accesses.clone(),
                edges: self.w.edges.iter().chain(last.iter()).copied().collect(),
                exit: match (exit, self.w.prev) {
                    (Exit::Return, Some(p)) => Some(p),
                    _ => None,
                },
                log: log.clone(),
                bases,
                trail,
            });
        }
        let mut info = Info::default();
        let mut met = FxSet::default();
        for &key in &log {
            if met.insert(key & 0xFFFF) {
                info.firsts
                    .push(((key >> 16 & 1) as u32 ^ 1) << 16 | (key & 0xFFFF) as u32);
            }
        }
        if call < self.look {
            let mut count: FxMap<u16, u32> = FxMap::default();
            count.insert(self.pc, 1);
            info.arrivals.push((self.pc, 0));
            for &e in &self.w.edges {
                let (src, dst) = ((e >> 16) as u16, e as u16);
                if dst <= src || self.image[src as usize] == JSR {
                    self.seen.entered.insert(dst);
                }
                let c = count.entry(dst).or_insert(0);
                if *c == 0 {
                    info.arrivals.push((dst, 0));
                }
                *c += 1;
            }
            for a in info.arrivals.iter_mut() {
                a.1 = count[&a.0];
            }
        }
        info.feed = self.w.feed.clone();
        info.feed.sort_unstable();
        info.wrote = self.w.wrote.clone();
        if k == 0 && !info.wrote.contains(&SP) {
            info.wrote.push(SP);
        }
        info.wrote.sort_unstable();
        for &loc in &info.wrote {
            if loc < REG && !self.written[loc as usize] {
                self.written[loc as usize] = true;
                self.written_at.push((loc, call));
                for seg in self.segs.iter_mut().filter(|s| s.read.contains(&loc)) {
                    seg.at_start.track(loc, call + 1);
                    if self.at_call.track(loc, call + 1) {
                        self.hashed.renew(call + 1);
                    }
                }
            }
        }
        let seg = &mut self.segs[k];
        seg.starts.insert(before.pc);
        seg.ends.insert(match exit {
            Exit::Cut(pc) => pc as i32,
            _ => -1,
        });
        for &loc in &info.feed {
            if seg.read.insert(loc) && (loc >= REG || self.written[loc as usize]) {
                seg.at_start.track(loc, call + 1);
                if self.at_call.track(loc, call + 1) {
                    self.hashed.renew(call + 1);
                }
            }
        }
        let now: FxSet<u32> = info.wrote.iter().copied().collect();
        seg.must = Some(match seg.must.take() {
            Some(m) => m.intersection(&now).copied().collect(),
            None => now,
        });
        seg.wrote.extend(info.wrote.iter().copied());
        let n = seg.info.len();
        seg.classes.insert(class, n as u32);
        seg.info.push(info);
        n
    }

    /// Count the arrivals of the whole call just run, of class `n`.
    fn arrived(&mut self, call: u32, n: usize) {
        if call < self.look / 2 {
            return;
        }
        let info = &self.segs[0].info[n];
        for &(pc, c) in &info.arrivals {
            let e = self.seen.arrivals.entry(pc).or_insert((c, c, 0));
            *e = (e.0.min(c), e.1.max(c), e.2 + 1);
        }
        self.seen.calls += 1;
        self.seen.order = info.arrivals.iter().map(|a| a.0).collect();
    }

    /// Choose the cut: of the instructions the later calls looked at each arrived at the same
    /// number of times, more than once, by a backward edge or a `JSR`, the one a call
    /// reaches first. The segments seen so far, whole calls, are forgotten.
    fn choose(&mut self) {
        let seen = &self.seen;
        let alike = |pc: &u16| {
            let cuts = seen.entered.contains(pc);
            matches!(seen.arrivals.get(pc), Some(&(lo, hi, n)) if cuts && lo == hi && lo > 1 && n == seen.calls)
        };
        self.cut = seen.order.iter().copied().find(alike);
        if let Some(pc) = self.cut {
            self.cuts.insert(pc);
            self.segs.clear();
            self.classes.clear();
        }
    }

    /// Per segment, a bit-tracking learner of `control` over one run of each class, each
    /// `rounds` times; `hold` takes each run's registers as constants. Of the classes that
    /// run the same instructions and access the same written memory, one is learned.
    pub fn learn(&self, control: &[(u16, Vec<u16>)], hold: bool, rounds: usize) -> Vec<Learned> {
        let mut written = AddrSet::default();
        for &(loc, _) in &self.written_at {
            written.insert(loc as u16);
        }
        let base = self.classes.first().map_or(0, |c| c.regs[3]);
        let one = |seg: usize| {
            let mut l = Learn::new(control, written.clone(), false).with_bits();
            let mut ram = Ram(self.image.clone());
            let mut w = Watcher::new();
            let mut alike: FxSet<u64> = FxSet::default();
            let mut taken: Vec<bool> = Vec::new();
            for round in 0..rounds {
                let mine = self.classes.iter().filter(|c| c.seg as usize == seg);
                for (n, c) in mine.enumerate() {
                    let mut undo: Vec<(u16, u8)> = Vec::new();
                    for &(a, v) in &c.feed {
                        undo.push((a, ram.0[a as usize]));
                        ram.0[a as usize] = v;
                    }
                    let mut cpu = self.cpu.clone();
                    set_regs(&mut cpu, START_REGS, c.regs);
                    cpu.pc = c.pc;
                    cpu.cycles = 0;
                    if round == 0 {
                        let mut keyed = Keyed {
                            ram: &mut ram,
                            written: &written,
                            log: Vec::new(),
                            class: Fx::default(),
                            at: 0,
                        };
                        let mut probe = cpu.clone();
                        if seg == 0 {
                            for byte in [0x00, 0x01] {
                                keyed.write(0x100 | probe.sp as u16, byte);
                                probe.sp = probe.sp.wrapping_sub(1);
                            }
                            probe.a = self.acc;
                            probe.pc = self.pc;
                        }
                        run_fast(&mut probe, &mut keyed, &self.cuts, base, self.max_cycles);
                        let (key, log) = (keyed.class.0, keyed.log);
                        for &(a, old) in log.iter().rev() {
                            ram.0[a as usize] = old;
                        }
                        let fresh = alike.insert(key);
                        taken.push(fresh);
                    }
                    if !taken[n] {
                        for &(a, old) in undo.iter().rev() {
                            ram.0[a as usize] = old;
                        }
                        continue;
                    }
                    w.start();
                    if seg == 0 {
                        enter(&mut cpu, &mut ram, &mut w, self.pc, self.acc);
                    }
                    if hold {
                        l.hold_registers();
                    }
                    let mut ob = Observed {
                        inner: &mut ram,
                        eng: &mut l,
                    };
                    run_segment(&mut cpu, &mut ob, &mut w, &self.cuts, base, self.max_cycles);
                    l.end_call();
                    for &(a, old) in w.log.iter().rev().chain(undo.iter().rev()) {
                        ram.0[a as usize] = old;
                    }
                }
            }
            l.learned()
        };
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..self.segs.len())
                .map(|seg| scope.spawn(move || one(seg)))
                .collect();
            jobs.into_iter()
                .map(|j| j.join().expect("a learner ran"))
                .collect()
        })
    }
}

/// One segment of a unit as its runs are held to what the observation showed.
#[derive(Clone, Debug, Default)]
pub struct SegPlan {
    /// Its place in the call.
    pub seg: usize,
    pub start: u16,
    /// The cut PC its runs end at; None where they return.
    pub end: Option<u16>,
    /// `(location, value)` every start holds: registers (SP among them) and memory.
    pub pre: Vec<(u32, u8)>,
    /// `(location, value)` a run that writes the location must leave.
    pub post: Vec<(u32, u8)>,
    /// `(location, mask, values)` a run that writes the location must leave one of, under
    /// the mask: a run that leaves another is a stray, not a refusal.
    pub loose: Vec<(u32, u8, Vec<u8>)>,
    /// The locations every run writes.
    pub must: Vec<u32>,
    /// The locations other runs write that a run may read before writing, beside the unit's
    /// state, its links and `pre`.
    pub reads: Vec<u32>,
    /// The locations a run may write.
    pub writes: Vec<u32>,
}

/// A location a unit's segment reads that another unit writes: one period of the values it
/// holds at that segment's start, from the call the closure starts at.
#[derive(Clone, Debug, Default)]
pub struct LinkPlan {
    /// The index of the reading segment among the unit's.
    pub seg: usize,
    pub loc: u32,
    pub mask: u8,
    pub values: Vec<u8>,
    /// Whether the values are held in no order: any of them at any call.
    pub free: bool,
}

/// A unit to close: its segments, its core (cells of period `lam` with a row of values per
/// phase, from the call the closure starts at), the rest of its state and its links.
#[derive(Clone, Debug, Default)]
pub struct UnitPlan {
    pub segs: Vec<SegPlan>,
    pub core: Vec<(u16, u8)>,
    pub lam: u64,
    pub rows: Vec<u8>,
    pub rest: Vec<(u16, u8)>,
    pub links: Vec<LinkPlan>,
    /// The memory some run of any segment writes.
    pub variable: Vec<u32>,
    /// The most situations the closure may run.
    pub limit: u64,
    /// The most witness phases the reach is computed over.
    pub witnesses: u64,
}

/// What closing a unit found.
#[derive(Clone, Debug, Default)]
pub struct Closed {
    pub nodes: u64,
    pub situations: u64,
    /// The situations of classes not seen before.
    pub classes: u64,
    /// The phases of the links' sources against the core's: 0 where the reach is not computed.
    pub witnesses: u64,
    /// The periods of the core the calls take from the closure's start to a state met before.
    pub laps: u64,
    /// The situations and nodes no call reaches.
    pub unreached: u64,
    pub unreached_nodes: u64,
    /// Whether the calls from the closure's start stay within its situations.
    pub start_reached: bool,
    /// The classes not seen before that only situations no call reaches run.
    pub only_classes: u64,
    /// `(address, value)` only situations no call reaches store, and fetch.
    pub only_stored: Vec<(u16, u8)>,
    pub only_fetched: Vec<(u16, u8)>,
    /// `(address, value)` past the calls observed that situations some call reaches store.
    pub real_stored: Vec<(u16, u8)>,
    /// `(location, value)` a run left where its plan holds other values.
    pub strays: Vec<(u32, u8)>,
    /// The situations refused by a check that no call reaches.
    pub failed: u64,
    /// Whether the facts are those of the calls and the situations they reach alone.
    pub pruned: bool,
}

/// The node a refused situation steps to: none.
const DEAD: u32 = u32::MAX;

/// A situation run: per link whether it read it, the rest it leaves, and the check that
/// refused it where one did.
type Stepped = (Vec<bool>, Vec<u8>, Option<Refusal>);

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// A situation run: its node, the node it steps to and where its link values are.
struct Step {
    node: u32,
    next: u32,
    at: u32,
    n: u8,
}

/// The closure of one unit in progress.
struct Closing<'a> {
    unit: &'a UnitPlan,
    nodes: FxMap<Vec<u8>, u32>,
    phase: Vec<u32>,
    rests: Vec<u8>,
    steps: Vec<Step>,
    /// `(link, masked value)` of the links each step read.
    conds: Vec<(u8, u8)>,
    /// Per link and phase class, the `(masked, raw)` values it may hold.
    cands: Vec<Vec<Vec<(u8, u8)>>>,
    moduli: Vec<u64>,
    declared: Vec<Vec<bool>>,
    variable: Vec<bool>,
    classes: u64,
    /// `(situation, stored, address, value)` past what the calls observed stored and fetched.
    news: Vec<(u32, bool, u16, u8)>,
    /// `(situation, segment, class)` of each run of a class the calls observed lack.
    fresh: Vec<(u32, u32, u32)>,
    /// Per segment, the classes the calls observed hold.
    known: Vec<usize>,
    /// What the situation being run adds to `news` and `fresh`.
    pending: Vec<(bool, u16, u8)>,
    ran: Vec<(u32, u32)>,
    strays: FxSet<(u32, u8)>,
    /// `(situation, refusal)` of each situation a check refused.
    failed: Vec<(u32, Refusal)>,
}

impl Observation {
    /// Close `unit` from the state the calls run so far leave: every node reachable with each
    /// link holding any value its source holds at a call congruent to the node's phase, each
    /// situation run once, a run of a class not seen before noted as the calls' are.
    pub fn close(&mut self, unit: &UnitPlan) -> Result<Closed, Refusal> {
        self.closing = true;
        let got = self.closed(unit);
        self.closing = false;
        got
    }

    /// `(stored, fetched, classes)`: the values stored and fetched and the classes of run
    /// that situations hold and no call has made.
    pub fn claimed(&self) -> (u64, u64, u64) {
        let Some(f) = &self.floor else {
            return (0, 0, 0);
        };
        let past = |all: &[[u64; 4]], real: &[[u64; 4]]| -> u64 {
            let bits = all
                .iter()
                .zip(real)
                .flat_map(|(a, r)| (0..4).map(|k| a[k] & !r[k]));
            bits.map(|w| w.count_ones() as u64).sum()
        };
        let classes: usize = self
            .segs
            .iter()
            .zip(&self.known)
            .map(|(s, k)| s.classes() - k)
            .sum();
        (
            past(&self.noted.stored, &f.stored),
            past(&self.noted.fetched, &f.fetched),
            classes as u64 - self.met.len() as u64,
        )
    }

    /// `(stored, fetched)`: per byte, the values the calls alone stored and fetched, once a
    /// unit has been closed.
    pub fn real(&self) -> Option<(&Values, &Values)> {
        self.floor.as_ref().map(|f| (&f.stored[..], &f.fetched[..]))
    }

    fn closed(&mut self, unit: &UnitPlan) -> Result<Closed, Refusal> {
        let width = unit.core.len();
        if unit.lam == 0 || unit.rows.len() as u64 != unit.lam * width as u64 {
            return Err(refuse("plan", "the core's rows are not one period".into()));
        }
        let mut variable = vec![false; LOCS];
        for &l in &unit.variable {
            variable[l as usize] = true;
        }
        variable[REG as usize..].fill(true);
        let mut state = vec![false; LOCS];
        for &(c, _) in unit.core.iter().chain(&unit.rest) {
            state[c as usize] = true;
        }
        let mut declared = Vec::new();
        for (si, s) in unit.segs.iter().enumerate() {
            let mut d = state.clone();
            for &(l, _) in &s.pre {
                d[l as usize] = true;
            }
            for &l in &s.reads {
                d[l as usize] = true;
            }
            for l in unit.links.iter().filter(|l| l.seg == si) {
                d[l.loc as usize] = true;
            }
            declared.push(d);
        }
        let (mut cands, mut moduli) = (Vec::new(), Vec::new());
        for l in &unit.links {
            let lam = l.values.len() as u64;
            if lam == 0 {
                return Err(refuse("plan", format!("link ${:04X} has no values", l.loc)));
            }
            let g = if l.free { 1 } else { gcd(unit.lam, lam) };
            let mut per = vec![Vec::new(); g as usize];
            for (j, &v) in l.values.iter().enumerate() {
                let set: &mut Vec<(u8, u8)> = &mut per[j % g as usize];
                if !set.iter().any(|&(m, _)| m == v & l.mask) {
                    set.push((v & l.mask, v));
                }
            }
            cands.push(per);
            moduli.push(g);
        }
        if self.floor.is_none() {
            self.floor = Some(Floor {
                stored: self.noted.stored.clone(),
                fetched: self.noted.fetched.clone(),
            });
            self.known = self.segs.iter().map(Seg::classes).collect();
        }
        let snap = Snapshot {
            placed: self.noted.placed.clone(),
            fetched: self.noted.fetched.clone(),
            kind: self.noted.kind.clone(),
            stored: self.noted.stored.clone(),
            early: self.noted.early.clone(),
            accesses: self.accesses.len(),
            edges: self.edges.len(),
            access_seen: self.access_seen.clone(),
            edge_seen: self.edge_seen.clone(),
            exits: self.exits.clone(),
        };
        self.kept.clear();
        let mut c = Closing {
            unit,
            nodes: FxMap::default(),
            phase: Vec::new(),
            rests: Vec::new(),
            steps: Vec::new(),
            conds: Vec::new(),
            cands,
            moduli,
            declared,
            variable,
            classes: 0,
            news: Vec::new(),
            fresh: Vec::new(),
            known: self.known.clone(),
            pending: Vec::new(),
            ran: Vec::new(),
            strays: FxSet::default(),
            failed: Vec::new(),
        };
        let rest: Vec<u8> = unit
            .rest
            .iter()
            .map(|&(a, m)| self.ram.0[a as usize] & m)
            .collect();
        let start = c.node(0, &rest);
        let mut at = 0;
        while at < c.phase.len() {
            let got = self.explore(&mut c, at as u32);
            if got.is_err() {
                self.situations += c.steps.len() as u64;
                got?;
            }
            if c.steps.len() as u64 > unit.limit {
                self.situations += c.steps.len() as u64;
                let how = format!("more than {} situations", unit.limit);
                return Err(refuse("ceiling", how));
            }
            at += 1;
        }
        self.situations += c.steps.len() as u64;
        let mut out = Closed {
            nodes: c.phase.len() as u64,
            situations: c.steps.len() as u64,
            classes: c.classes,
            ..Closed::default()
        };
        let reached = c.reach(start, &mut out);
        let walked = !reached.is_empty() && out.start_reached;
        if let Some((_, r)) = c
            .failed
            .iter()
            .find(|(k, _)| !walked || reached[*k as usize])
        {
            return Err(r.clone());
        }
        out.failed = c.failed.len() as u64;
        if walked {
            self.prune(&c, &reached, snap);
            out.pruned = true;
        }
        out.strays = c.strays.iter().copied().collect();
        out.strays.sort_unstable();
        Ok(out)
    }

    /// The facts noted as they were at `snap`, with what the situations `reached` add: the
    /// values they store and fetch, and what each class they run first noted.
    fn prune(&mut self, c: &Closing, reached: &[bool], snap: Snapshot) {
        let n = &mut self.noted;
        n.placed = snap.placed;
        n.fetched = snap.fetched;
        n.kind = snap.kind;
        n.stored = snap.stored;
        n.early = snap.early;
        self.accesses.truncate(snap.accesses);
        self.edges.truncate(snap.edges);
        self.access_seen = snap.access_seen;
        self.edge_seen = snap.edge_seen;
        self.exits = snap.exits;
        for &(k, st, a, v) in &c.news {
            if reached[k as usize] {
                let bits = if st { &mut n.stored } else { &mut n.fetched };
                bits[a as usize][v as usize >> 6] |= 1 << (v & 63);
            }
        }
        let run: FxSet<(u32, u32)> = c
            .fresh
            .iter()
            .filter(|f| reached[f.0 as usize])
            .map(|f| (f.1, f.2))
            .collect();
        let call = self.calls;
        for kept in self.kept.iter().filter(|k| run.contains(&(k.seg, k.n))) {
            n.placed
                .add(&kept.log, &kept.bases, &self.image[..], &n.slots);
            for &(a, kind) in &kept.trail {
                if kind == EARLY {
                    n.early[a as usize] = true;
                } else {
                    n.kind[a as usize] |= kind;
                }
            }
            for &key in &kept.accesses {
                if self.access_seen.insert(key) {
                    self.accesses.push((key, call));
                }
            }
            for &key in &kept.edges {
                if self.edge_seen.insert(key) {
                    self.edges.push((key, call));
                }
            }
            self.exits.extend(kept.exit);
        }
    }

    /// Run every situation of node `n`: its links at their first values, then each other
    /// combination of the values of the links a run reads.
    fn explore(&mut self, c: &mut Closing, n: u32) -> Result<(), Refusal> {
        let unit = c.unit;
        let i = c.phase[n as usize] as u64;
        let width = unit.rest.len();
        let rest = c.rests[n as usize * width..(n as usize + 1) * width].to_vec();
        let links = unit.links.len();
        let sets: Vec<Vec<(u8, u8)>> = (0..links)
            .map(|k| c.cands[k][(i % c.moduli[k]) as usize].clone())
            .collect();
        let mut todo = vec![(vec![0usize; links], vec![false; links])];
        while let Some((pick, fixed)) = todo.pop() {
            let values: Vec<u8> = (0..links).map(|k| sets[k][pick[k]].1).collect();
            let (read, next, failed) = self.step(c, i, &rest, &values)?;
            let new: Vec<usize> = (0..links)
                .filter(|&k| read[k] && !fixed[k] && sets[k].len() > 1)
                .collect();
            let mut keyed = fixed.clone();
            for &k in &new {
                keyed[k] = true;
            }
            let at = c.conds.len() as u32;
            for k in (0..links).filter(|&k| keyed[k]) {
                c.conds.push((k as u8, sets[k][pick[k]].0));
            }
            let k = c.steps.len() as u32;
            let next = match failed {
                None => c.node((i + 1) % unit.lam, &next),
                Some(r) => {
                    c.failed.push((k, r));
                    DEAD
                }
            };
            let (pending, ran) = (std::mem::take(&mut c.pending), std::mem::take(&mut c.ran));
            c.news
                .extend(pending.into_iter().map(|(st, a, v)| (k, st, a, v)));
            c.fresh.extend(ran.into_iter().map(|(seg, n)| (k, seg, n)));
            c.steps.push(Step {
                node: n,
                next,
                at,
                n: (c.conds.len() as u32 - at) as u8,
            });
            let mut combo = vec![0usize; new.len()];
            loop {
                let mut j = 0;
                while j < new.len() {
                    combo[j] += 1;
                    if combo[j] < sets[new[j]].len() {
                        break;
                    }
                    combo[j] = 0;
                    j += 1;
                }
                if j == new.len() {
                    break;
                }
                let mut other = pick.clone();
                for (&k, &v) in new.iter().zip(&combo) {
                    other[k] = v;
                }
                todo.push((other, keyed.clone()));
            }
        }
        Ok(())
    }

    /// The unit's run at core phase `i` from `rest` with its links holding `values`: per
    /// link whether a run read it, and the rest it leaves.
    fn step(
        &mut self,
        c: &mut Closing,
        i: u64,
        rest: &[u8],
        values: &[u8],
    ) -> Result<Stepped, Refusal> {
        let unit = c.unit;
        let width = unit.core.len();
        let row = &unit.rows[i as usize * width..(i as usize + 1) * width];
        let mut undo: Vec<(u16, u8)> = Vec::new();
        let mut poke = |ram: &mut Ram, a: u16, v: u8| {
            undo.push((a, ram.0[a as usize]));
            ram.0[a as usize] = v;
        };
        for (&(a, _), &v) in unit.core.iter().zip(row).chain(unit.rest.iter().zip(rest)) {
            poke(&mut self.ram, a, v);
        }
        c.pending.clear();
        c.ran.clear();
        self.extra.clear();
        let mut read = vec![false; unit.links.len()];
        let mut log: Vec<(u16, u8)> = Vec::new();
        let mut got = Ok(());
        let base = self.cpu.sp;
        let held = self.cpu.clone();
        for (si, s) in unit.segs.iter().enumerate() {
            for (l, &v) in unit.links.iter().zip(values).filter(|(l, _)| l.seg == si) {
                poke(&mut self.ram, l.loc as u16, v);
            }
            let mut start = [0u8; 16];
            let mut set = 0u32;
            for &(loc, v) in &s.pre {
                if loc >= REG {
                    start[(loc - REG) as usize] = v;
                    set |= 1 << (loc - REG);
                } else {
                    poke(&mut self.ram, loc as u16, v);
                }
            }
            self.cpu = held.clone();
            set_regs(&mut self.cpu, set & START_REGS, start);
            self.cpu.pc = s.start;
            self.cpu.cycles = 0;
            let before = self.cpu.clone();
            let first = s.seg == 0;
            let (exit, class) = self.plain(first, base, self.max_cycles);
            let n = match self.segs[s.seg].classes.get(&class) {
                Some(&n) => n as usize,
                None => {
                    let n = self.fresh(s.seg, class, &before, exit, base);
                    c.classes += 1;
                    got = self.checked(c, si);
                    n
                }
            };
            if got.is_ok() {
                got = self.held(c, si, n, exit);
            }
            if got.is_ok() {
                let wrote = &self.segs[s.seg].info[n].wrote;
                for (loc, mask, values) in &s.loose {
                    let now = value(&self.ram, &self.cpu, *loc);
                    let known = values.iter().any(|v| v & mask == now & mask);
                    if !known && wrote.binary_search(loc).is_ok() {
                        c.strays.insert((*loc, now));
                    }
                }
            }
            c.pending.append(&mut self.extra);
            if n >= c.known[s.seg] {
                c.ran.push((s.seg as u32, n as u32));
            }
            let info = &self.segs[s.seg].info[n];
            for (k, l) in unit.links.iter().enumerate() {
                read[k] |= l.seg == si && info.feed.binary_search(&l.loc).is_ok();
            }
            log.extend(self.log.iter().copied());
            if got.is_err() {
                break;
            }
        }
        let mut next = Vec::with_capacity(unit.rest.len());
        if got.is_ok() {
            let to = (i as usize + 1) % unit.lam as usize;
            let want = &unit.rows[to * width..(to + 1) * width];
            for (&(a, m), &v) in unit.core.iter().zip(want) {
                if self.ram.0[a as usize] & m != v & m {
                    let how = format!(
                        "${a:04X} of the core is {:#x} after phase {i}, not {:#x}",
                        self.ram.0[a as usize] & m,
                        v & m
                    );
                    got = Err(Refusal {
                        failed: "core",
                        detail: how,
                        at: Some(a),
                    });
                    break;
                }
            }
            next.extend(unit.rest.iter().map(|&(a, m)| self.ram.0[a as usize] & m));
        }
        for &(a, old) in log.iter().rev().chain(undo.iter().rev()) {
            self.ram.0[a as usize] = old;
        }
        self.cpu = held;
        match got {
            Ok(()) => Ok((read, next, None)),
            Err(r) if r.failed == "core" => Err(r),
            Err(r) => Ok((read, next, Some(r))),
        }
    }

    /// Whether the run just made of the unit's segment `si` ended where its runs end and left
    /// what a later start holds.
    fn held(&self, c: &Closing, si: usize, n: usize, exit: Exit) -> Result<(), Refusal> {
        let s = &c.unit.segs[si];
        let ends = match s.end {
            Some(pc) => exit == Exit::Cut(pc),
            None => exit == Exit::Return,
        };
        if !ends {
            let how = format!(
                "a run of segment {} ends {exit:?}, not at {:?}",
                s.seg, s.end
            );
            return Err(refuse("segments", how));
        }
        let wrote = &self.segs[s.seg].info[n].wrote;
        for &(loc, v) in &s.post {
            let now = value(&self.ram, &self.cpu, loc);
            if wrote.binary_search(&loc).is_ok() && now != v {
                let how = format!(
                    "a run of segment {} leaves {loc:#x} at {now:#x}, a later start holds {v:#x}",
                    s.seg
                );
                return Err(Refusal {
                    failed: "held",
                    detail: how,
                    at: Some(loc as u16),
                });
            }
        }
        Ok(())
    }

    /// Whether the run just made of the unit's segment `si`, of a class not seen before, read
    /// and wrote only what its plan declares.
    fn checked(&self, c: &Closing, si: usize) -> Result<(), Refusal> {
        let s = &c.unit.segs[si];
        let odd = |failed: &'static str, loc: u32, how: &str| Refusal {
            failed,
            detail: format!("a run of segment {} {how} {loc:#x}", s.seg),
            at: Some(loc as u16),
        };
        for &loc in &self.w.feed {
            if c.variable[loc as usize] && !c.declared[si][loc as usize] {
                return Err(odd("read", loc, "reads before writing"));
            }
        }
        for &loc in &self.w.wrote {
            if !s.writes.contains(&loc) {
                return Err(odd("write", loc, "writes"));
            }
        }
        for &loc in &s.must {
            if !self.w.has_written(loc) {
                return Err(odd("must", loc, "does not write"));
            }
        }
        Ok(())
    }
}

impl Closing<'_> {
    /// The number of the node at core phase `i` with `rest`.
    fn node(&mut self, i: u64, rest: &[u8]) -> u32 {
        let mut key = (i as u32).to_le_bytes().to_vec();
        key.extend_from_slice(rest);
        let n = self.phase.len() as u32;
        *self.nodes.entry(key).or_insert_with(|| {
            self.phase.push(i as u32);
            self.rests.extend_from_slice(rest);
            n
        })
    }

    /// Which nodes and situations the calls from the closure's start reach, into `out`: a
    /// node at core phase `i` is met at the calls `i + lam * q`, `q` a witness phase, and the
    /// calls are followed a period of the core at a time, as sets of witness phases.
    fn reach(&self, start: u32, out: &mut Closed) -> Vec<bool> {
        let unit = self.unit;
        let keyed: Vec<usize> = (0..unit.links.len())
            .filter(|&k| self.cands[k].iter().any(|s| s.len() > 1))
            .collect();
        if keyed.iter().any(|&k| unit.links[k].free) {
            return Vec::new();
        }
        let mut period = 1u64;
        for &k in &keyed {
            let lam = unit.links[k].values.len() as u64;
            period = period / gcd(period, lam) * lam;
        }
        let m = period / gcd(period, unit.lam);
        if m > unit.witnesses {
            return Vec::new();
        }
        out.witnesses = m;
        let words = (m as usize).div_ceil(64);
        let full: Vec<u64> = (0..words)
            .map(|w| match m as usize - w * 64 {
                r if r >= 64 => u64::MAX,
                r => (1u64 << r) - 1,
            })
            .collect();
        let n = self.phase.len();
        let mut first = vec![self.steps.len() as u32; n + 1];
        for (k, s) in self.steps.iter().enumerate().rev() {
            first[s.node as usize] = k as u32;
        }
        for k in (0..n).rev() {
            first[k] = first[k].min(first[k + 1]);
        }
        let mut lap = Lap {
            c: self,
            m,
            words,
            first,
            b: vec![0u64; n * words],
            masks: FxMap::default(),
            touched: Vec::new(),
            reached: Vec::new(),
        };
        let heads: Vec<u32> = (0..n as u32)
            .filter(|&k| self.phase[k as usize] == 0)
            .collect();
        let mut map: FxMap<u32, Vec<(u32, Vec<u64>)>> = FxMap::default();
        for &h in &heads {
            let back = lap.run(&[(h, full.clone())]);
            lap.clear();
            map.insert(h, back);
        }
        let mut met: FxMap<u32, Vec<u64>> = FxMap::default();
        let (mut at, mut q) = (start, 0u64);
        out.start_reached = true;
        loop {
            let bits = met.entry(at).or_insert_with(|| vec![0u64; words]);
            if bits[q as usize / 64] >> (q % 64) & 1 != 0 {
                break;
            }
            bits[q as usize / 64] |= 1 << (q % 64);
            out.laps += 1;
            q = (q + 1) % m;
            let to = map[&at]
                .iter()
                .find(|(_, w)| w[q as usize / 64] >> (q % 64) & 1 != 0);
            match to {
                Some(&(next, _)) => at = next,
                None => {
                    out.start_reached = false;
                    break;
                }
            }
        }
        lap.reached = vec![false; self.steps.len()];
        let seeds: Vec<(u32, Vec<u64>)> = met.into_iter().collect();
        lap.run(&seeds);
        let reached = lap.reached;
        out.unreached = reached.iter().filter(|&&r| !r).count() as u64;
        let b = lap.b;
        let empty = |k: usize| b[k * words..(k + 1) * words].iter().all(|&w| w == 0);
        out.unreached_nodes = (0..n).filter(|&k| empty(k)).count() as u64;
        let mut real: FxSet<(bool, u16, u8)> = FxSet::default();
        let mut claimed: FxSet<(bool, u16, u8)> = FxSet::default();
        for &(k, st, a, v) in &self.news {
            if reached[k as usize] {
                real.insert((st, a, v));
            } else {
                claimed.insert((st, a, v));
            }
        }
        for &(st, a, v) in claimed.difference(&real) {
            if st {
                out.only_stored.push((a, v));
            } else {
                out.only_fetched.push((a, v));
            }
        }
        out.real_stored = real.iter().filter(|r| r.0).map(|r| (r.1, r.2)).collect();
        out.real_stored.sort_unstable();
        out.only_stored.sort_unstable();
        out.only_fetched.sort_unstable();
        let mut run: FxSet<(u32, u32)> = FxSet::default();
        let mut lone: FxSet<(u32, u32)> = FxSet::default();
        for &(k, seg, class) in &self.fresh {
            if reached[k as usize] {
                run.insert((seg, class));
            } else {
                lone.insert((seg, class));
            }
        }
        out.only_classes = lone.difference(&run).count() as u64;
        reached
    }

    /// The witness phases `q` at which link `link` holds masked value `v` at core phase `i`:
    /// those whose call `i + lam * q` finds it so.
    fn witness<'m>(
        &self,
        masks: &'m mut FxMap<(u8, u32, u8), Vec<u64>>,
        link: u8,
        i: u64,
        v: u8,
        m: u64,
        words: usize,
    ) -> &'m [u64] {
        let l = &self.unit.links[link as usize];
        let lam = l.values.len() as u64;
        masks.entry((link, (i % lam) as u32, v)).or_insert_with(|| {
            let mut bits = vec![0u64; words];
            for q in 0..m {
                let at = ((i + self.unit.lam % lam * q) % lam) as usize;
                if l.values[at] & l.mask == v {
                    bits[q as usize / 64] |= 1 << (q % 64);
                }
            }
            bits
        })
    }
}

/// One period of a closed unit's core, followed as sets of witness phases.
struct Lap<'a, 'b> {
    c: &'a Closing<'b>,
    m: u64,
    words: usize,
    /// Per node, where its situations start.
    first: Vec<u32>,
    /// Per node, the witness phases it is met at.
    b: Vec<u64>,
    masks: FxMap<(u8, u32, u8), Vec<u64>>,
    touched: Vec<u32>,
    /// Per situation, whether some witness phase runs it; empty where not asked for.
    reached: Vec<bool>,
}

impl Lap<'_, '_> {
    /// Follow `seeds` (nodes at core phase 0 with their witness phases) through one period:
    /// the nodes at phase 0 they come back to, with the witness phases they do so at.
    fn run(&mut self, seeds: &[(u32, Vec<u64>)]) -> Vec<(u32, Vec<u64>)> {
        let (c, words) = (self.c, self.words);
        let lam = c.unit.lam;
        let mut layer: Vec<u32> = Vec::new();
        for (node, bits) in seeds {
            let at = *node as usize * words;
            self.b[at..at + words].copy_from_slice(bits);
            layer.push(*node);
            self.touched.push(*node);
        }
        let mut back: FxMap<u32, Vec<u64>> = FxMap::default();
        let mut carried = vec![0u64; words];
        for i in 0..lam {
            let mut next: Vec<u32> = Vec::new();
            for &node in &layer {
                let src = node as usize * words;
                let steps = self.first[node as usize]..self.first[node as usize + 1];
                for k in steps {
                    let s = &c.steps[k as usize];
                    carried.copy_from_slice(&self.b[src..src + words]);
                    for &(link, v) in &c.conds[s.at as usize..(s.at + s.n as u32) as usize] {
                        let mask = c.witness(&mut self.masks, link, i, v, self.m, words);
                        for (w, x) in carried.iter_mut().zip(mask) {
                            *w &= x;
                        }
                    }
                    if carried.iter().all(|&w| w == 0) {
                        continue;
                    }
                    if !self.reached.is_empty() {
                        self.reached[k as usize] = true;
                    }
                    if s.next == DEAD {
                        continue;
                    }
                    if i + 1 == lam {
                        rotate(&mut carried, self.m);
                        let to = back.entry(s.next).or_insert_with(|| vec![0u64; words]);
                        for (a, w) in to.iter_mut().zip(&carried) {
                            *a |= w;
                        }
                        continue;
                    }
                    let dst = s.next as usize * words;
                    if self.b[dst..dst + words].iter().all(|&w| w == 0) {
                        next.push(s.next);
                        self.touched.push(s.next);
                    }
                    for (a, w) in self.b[dst..dst + words].iter_mut().zip(&carried) {
                        *a |= w;
                    }
                }
            }
            layer = next;
        }
        let mut back: Vec<(u32, Vec<u64>)> = back.into_iter().collect();
        back.sort_unstable();
        back
    }

    /// Forget the witness phases of every node a run touched.
    fn clear(&mut self) {
        for node in self.touched.drain(..) {
            let at = node as usize * self.words;
            self.b[at..at + self.words].fill(0);
        }
    }
}

/// Rotate the `m` bits of `bits` up by one.
fn rotate(bits: &mut [u64], m: u64) {
    let top = (m - 1) as usize;
    let last = bits[top / 64] >> (top % 64) & 1;
    bits[top / 64] &= !(1 << (top % 64));
    let mut carry = last;
    for w in bits.iter_mut() {
        let out = *w >> 63;
        *w = *w << 1 | carry;
        carry = out;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::facts::{Opcodes, Slots};

    fn noted() -> Noted {
        let mut all = AddrSet::default();
        all.insert_range(0, 0x10000);
        let ops = Opcodes {
            length: [1; 256],
            addressing: [false; 256],
        };
        let slots = Slots {
            accesses: [0; 256],
            indexes: [false; 256],
            wrap: [0xFFFF; 256],
            points_x: [false; 256],
        };
        Noted::new(ops, slots, &all)
    }

    /// Two voices at `$1000`: `LDX #1; loop: DEC $20,X; BNE +; LDA #n; STA $20,X; DEX; BPL
    /// loop; RTS`, voice 1 reloading with 3 and voice 0 with what voice 1's counter holds.
    fn voices() -> Box<[u8; 0x10000]> {
        let mut ram = Box::new([0u8; 0x10000]);
        let code = [
            0xA2, 0x01, 0xD6, 0x20, 0xD0, 0x0A, 0xA9, 0x03, 0xE0, 0x00, 0xD0, 0x02, 0xA5, 0x21,
            0x95, 0x20, 0xCA, 0x10, 0xEF, 0x60,
        ];
        ram[0x1000..0x1000 + code.len()].copy_from_slice(&code);
        ram[0x20] = 2;
        ram[0x21] = 3;
        ram
    }

    #[test]
    fn rotation_carries_the_top_bit_to_the_bottom() {
        let mut bits = vec![0u64, 0b10];
        rotate(&mut bits, 66);
        assert_eq!(bits, vec![1, 0]);
        let mut bits = vec![1u64 << 63, 0];
        rotate(&mut bits, 66);
        assert_eq!(bits, vec![0, 1]);
    }

    #[test]
    fn the_cut_is_the_loop_every_call_takes_twice() {
        let mut cpu = Cpu::new();
        cpu.sp = 0xFF;
        let mut ob = Observation::new(voices(), cpu, 0x1000, 0, 100_000, 8, noted());
        ob.run(64).unwrap();
        assert_eq!(ob.cut, Some(0x1002));
        assert_eq!(ob.segs.len(), 3);
        assert_eq!(ob.shapes(), vec![vec![], vec![0x1002, 0x1002]]);
        assert!(ob.segs[1].wrote.contains(&0x21));
        assert!(ob.segs[2].read.contains(&0x21));
    }

    #[test]
    fn a_run_asked_to_ends_after_the_first_state_met_again() {
        let mut cpu = Cpu::new();
        cpu.sp = 0xFF;
        let mut ob = Observation::new(voices(), cpu, 0x1000, 0, 100_000, 8, noted());
        ob.hint_from(0, u64::MAX);
        ob.run(64).unwrap();
        let (m, t) = ob.repeat().unwrap();
        assert!(m < t && ob.calls == t + 1);
        let (cols, at) = (&ob.at_call.columns, |c: &Vec<u8>, k: u32| c[k as usize]);
        let from = |i: usize| ob.at_call.from[i];
        for (i, c) in cols.iter().enumerate() {
            if ob.at_call.tracked[i] != SP && from(i) <= m {
                assert_eq!(at(c, m - from(i)), at(c, t - from(i)));
            }
        }
        ob.hint_from(0, 0);
        ob.run(64).unwrap();
        assert_eq!(
            ob.repeat(),
            Some((t + 1, t + 2)),
            "every state hashed alike"
        );
    }

    #[test]
    fn a_unit_closes_on_its_link_by_congruence() {
        let mut cpu = Cpu::new();
        cpu.sp = 0xFF;
        let mut ob = Observation::new(voices(), cpu, 0x1000, 0, 100_000, 8, noted());
        ob.run(64).unwrap();
        let col = |seg: usize, loc: u32| {
            let c = &ob.segs[seg].at_start;
            c.columns[c.tracked.iter().position(|&l| l == loc).unwrap()].clone()
        };
        let link = col(2, 0x21);
        let n = link.len();
        let regs = |seg: usize| -> Vec<(u32, u8)> {
            let c = &ob.segs[seg].at_start;
            let pick = |l: &&u32| **l >= REG;
            c.tracked
                .iter()
                .filter(pick)
                .map(|&l| (l, *col(seg, l).last().unwrap()))
                .collect()
        };
        let unit = UnitPlan {
            segs: vec![SegPlan {
                seg: 2,
                start: 0x1002,
                end: None,
                pre: regs(2),
                post: Vec::new(),
                loose: Vec::new(),
                must: Vec::new(),
                reads: Vec::new(),
                writes: ob.segs[2].wrote.iter().copied().collect(),
            }],
            core: Vec::new(),
            lam: 1,
            rows: Vec::new(),
            rest: vec![(0x20, 0xFF)],
            links: vec![LinkPlan {
                seg: 0,
                loc: 0x21,
                mask: 0xFF,
                values: link[n - 3..].to_vec(),
                free: false,
            }],
            variable: vec![0x20, 0x21],
            limit: 1000,
            witnesses: 1 << 16,
        };
        let got = ob.close(&unit).unwrap();
        assert_eq!(got.witnesses, 3);
        assert!(got.situations >= got.nodes);
        assert!(got.start_reached);
    }
}
