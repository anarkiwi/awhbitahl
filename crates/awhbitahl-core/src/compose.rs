//! Calls cut into segments, segments grouped into units, and the orbit of every unit composed
//! from those of the units it reads (`docs/segmentation.md`).
//!
//! A unit's node is the masked values of the state cells its segments store. Its next node is
//! a function of its node and the masked values its segments read of earlier units' nodes (its
//! links). Each distinct situation is run once, as the code of the unit's segments alone on a
//! template of the memory; every later call that meets it is a lookup.
//!
//! A unit is followed through the phases of the units it reads. Upstream units of short orbit
//! are folded into its state; the reads of the others are events. Between events the unit
//! steps through situations that read none of them, and each such stretch is followed once
//! and jumped over after. Its orbit is the first repeat of its state at an event, with the
//! phase of the unfolded upstream units.

use std::cell::Cell;
use std::hash::Hasher;

use crate::facts::{Opcodes, Placed, Slots};
use crate::memo::{reg_use, regs, set_regs};
use crate::taint::{Fx, FxMap, FxSet, Learn, Learned, Observed, REG};
use jennings_core::access::{access_key, Accesses};
use jennings_core::bus::Bus;
use jennings_core::cpu::Cpu;
use jennings_core::run::{returned, AddrSet, Stop};

const LOCS: usize = REG as usize + 16;
/// The registers a segment's start sets: A, X, Y, SP and the flags but B.
const START_REGS: u32 = 0x6F0F;

/// What a run of one segment touches: what it reads before writing, what it writes, its
/// accesses and edges.
pub(crate) struct Watcher {
    uses: [(u16, u16); 256],
    /// `stamp << 1` for a location read this run, one more once written.
    touched: Box<[u32]>,
    stamp: u32,
    pub feed: Vec<u32>,
    pub wrote: Vec<u32>,
    /// `(address, byte before)` of the memory the run wrote, to put it back.
    pub log: Vec<(u16, u8)>,
    pub accesses: Vec<u64>,
    pub edges: Vec<u64>,
    pub prev: Option<u16>,
    at: u16,
    /// A hash of the run's instructions, opcodes and access addresses in order: its class,
    /// which a learner's taint of it is a function of.
    pub class: Fx,
}

impl Watcher {
    pub(crate) fn new() -> Self {
        let mut uses = [(0, 0); 256];
        for (op, u) in uses.iter_mut().enumerate() {
            *u = reg_use(op as u8);
        }
        Watcher {
            uses,
            touched: vec![0; LOCS].into_boxed_slice(),
            stamp: 0,
            feed: Vec::new(),
            wrote: Vec::new(),
            log: Vec::new(),
            accesses: Vec::new(),
            edges: Vec::new(),
            prev: None,
            at: 0,
            class: Fx::default(),
        }
    }

    /// A run of a segment starts.
    pub(crate) fn start(&mut self) {
        self.stamp += 1;
        self.feed.clear();
        self.wrote.clear();
        self.log.clear();
        self.accesses.clear();
        self.edges.clear();
        self.prev = None;
        self.class = Fx::default();
    }

    #[inline]
    fn read(&mut self, loc: u32) {
        let l = loc as usize;
        if self.touched[l] >> 1 != self.stamp {
            self.touched[l] = self.stamp << 1;
            self.feed.push(loc);
        }
    }

    #[inline]
    fn write(&mut self, loc: u32) {
        let l = loc as usize;
        if self.touched[l] != self.stamp << 1 | 1 {
            self.touched[l] = self.stamp << 1 | 1;
            self.wrote.push(loc);
        }
    }
}

/// `inner` with each access told to a [`Watcher`], each byte written logged to put back; its
/// own looks at memory go through `inner`'s `fetch`, which an observing bus does not record.
pub(crate) struct Watch<'a, 'w, B: Bus> {
    pub inner: &'a mut B,
    pub w: &'w mut Watcher,
}

impl<B: Bus> Watch<'_, '_, B> {
    #[inline]
    fn writing(&mut self, addr: u16) {
        let old = self.inner.fetch(addr);
        self.w.log.push((addr, old));
        self.w.write(addr as u32);
    }
}

impl<B: Bus> Bus for Watch<'_, '_, B> {
    #[inline(always)]
    fn peek(&mut self, addr: u16) -> u8 {
        self.inner.peek(addr)
    }

    #[inline(always)]
    fn poke(&mut self, addr: u16, v: u8) {
        self.inner.poke(addr, v)
    }

    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.w.read(addr as u32);
        self.inner.read(addr)
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.writing(addr);
        self.inner.write(addr, v)
    }

    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        self.w.read(addr as u32);
        self.inner.fetch(addr)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        let k = access_key(self.w.at, false, addr);
        self.w.accesses.push(k);
        self.w.class.add(k);
        self.w.read(addr as u32);
        self.inner.load(addr)
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        let k = access_key(self.w.at, true, addr);
        self.w.accesses.push(k);
        self.w.class.add(k);
        self.writing(addr);
        self.inner.store(addr, v)
    }

    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        self.w.read(addr as u32);
        self.inner.stack_read(addr)
    }

    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.writing(addr);
        self.inner.stack_write(addr, v)
    }

    #[inline]
    fn sync(&mut self, cpu: &Cpu) {
        let pc = cpu.pc;
        let op = self.inner.fetch(pc);
        let w = &mut *self.w;
        if let Some(p) = w.prev {
            w.edges.push((p as u64) << 16 | pc as u64);
        }
        w.prev = Some(pc);
        w.at = pc;
        w.class.add((pc as u64) << 8 | op as u64);
        let (reads, writes) = w.uses[op as usize];
        let mut left = reads;
        while left != 0 {
            w.read(REG + left.trailing_zeros());
            left &= left - 1;
        }
        let mut left = writes;
        while left != 0 {
            w.write(REG + left.trailing_zeros());
            left &= left - 1;
        }
        self.inner.sync(cpu);
    }
}

/// What the situation runs show beside their accesses and edges: each data access placed in
/// its instruction, the values writable bytes hold as fetched and as stored, and the bytes a
/// run of a segment loads before storing.
pub struct Noted {
    pub ops: Opcodes,
    pub slots: Slots,
    pub placed: Placed,
    /// Per byte, the values it held when fetched as part of an instruction.
    pub fetched: Vec<[u64; 4]>,
    /// Per byte, bit 0 once fetched, bit 1 once fetched other than as an address or transfer.
    pub kind: Vec<u8>,
    /// Per byte, the values stores left in it, where writable.
    pub stored: Vec<[u64; 4]>,
    /// Per byte, whether some run of a segment loads it before storing it.
    pub early: Vec<bool>,
    writable: Vec<bool>,
    first: Vec<u32>,
    stamp: u32,
    last: Option<u64>,
}

impl Noted {
    /// Nothing noted yet of the runs of a program writing `writable`.
    pub fn new(ops: Opcodes, slots: Slots, writable: &AddrSet) -> Self {
        Noted {
            ops,
            slots,
            placed: Placed::default(),
            fetched: vec![[0; 4]; 0x10000],
            kind: vec![0; 0x10000],
            stored: vec![[0; 4]; 0x10000],
            early: vec![false; 0x10000],
            writable: (0..=0xFFFFu16).map(|a| writable.contains(a)).collect(),
            first: vec![0; 0x10000],
            stamp: 0,
            last: None,
        }
    }

    #[inline(always)]
    fn wrote(&mut self, a: u16, v: u8) {
        if self.writable[a as usize] {
            self.stored[a as usize][v as usize >> 6] |= 1 << (v & 63);
        }
    }
}

/// `inner` with [`Noted`] told each instruction's bytes, each store and each data access.
struct Noting<'a, B: Bus> {
    inner: &'a mut B,
    n: &'a mut Noted,
}

impl<B: Bus> Bus for Noting<'_, B> {
    #[inline(always)]
    fn peek(&mut self, addr: u16) -> u8 {
        self.inner.peek(addr)
    }

    #[inline(always)]
    fn poke(&mut self, addr: u16, v: u8) {
        self.inner.poke(addr, v)
    }

    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.inner.read(addr)
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.n.wrote(addr, v);
        self.inner.write(addr, v)
    }

    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        self.inner.fetch(addr)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        let n = &mut *self.n;
        if n.first[addr as usize] != n.stamp {
            n.first[addr as usize] = n.stamp;
            n.early[addr as usize] = true;
        }
        self.inner.load(addr)
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        self.n.first[addr as usize] = self.n.stamp;
        self.n.wrote(addr, v);
        self.inner.store(addr, v)
    }

    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        self.inner.stack_read(addr)
    }

    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        self.n.wrote(addr, v);
        self.inner.stack_write(addr, v)
    }

    #[inline(always)]
    fn sync(&mut self, cpu: &Cpu) {
        self.inner.sync(cpu);
        if self.n.last == Some(cpu.steps) {
            return;
        }
        self.n.last = Some(cpu.steps);
        let op = self.inner.peek(cpu.pc) as usize;
        for j in 0..self.n.ops.length[op].max(1) as u16 {
            let a = cpu.pc.wrapping_add(j);
            let v = self.inner.peek(a);
            let n = &mut *self.n;
            n.fetched[a as usize][v as usize >> 6] |= 1 << (v & 63);
            let operand = j > 0 && n.ops.addressing[op];
            n.kind[a as usize] |= 1 | (!operand as u8) << 1;
        }
    }

    #[inline(always)]
    fn target(&self, addr: u16) -> Option<i32> {
        self.inner.target(addr)
    }
}

fn stack(loc: u32) -> bool {
    (0x100..0x200).contains(&loc)
}

/// How a run of a segment ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exit {
    /// At an arrival at this cut PC.
    Cut(u16),
    Return,
    Stop(Stop),
}

/// Run `cpu` to the end of its segment: the call's return (the stack back at `base`), `end`
/// cycles, or the next arrival at a PC of `cuts` after its first instruction.
pub(crate) fn run_segment<B: Bus>(
    cpu: &mut Cpu,
    bus: &mut B,
    w: &mut Watcher,
    cuts: &AddrSet,
    base: u8,
    end: u64,
) -> Exit {
    let mut watched = Watch { inner: bus, w };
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
        cpu.step(&mut watched);
    }
}

/// The driver's start of a call, as `run_to_rts` makes it: the return pushed, A and PC set.
fn enter<B: Bus>(cpu: &mut Cpu, bus: &mut B, w: &mut Watcher, pc: u16, acc: u8) {
    let mut watched = Watch { inner: bus, w };
    for byte in [0x00, 0x01] {
        watched.write(0x100 | cpu.sp as u16, byte);
        cpu.sp = cpu.sp.wrapping_sub(1);
    }
    cpu.a = acc;
    cpu.pc = pc;
}

/// A RAM image.
pub(crate) struct Ram(pub Box<[u8; 0x10000]>);

impl Bus for Ram {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.0[addr as usize]
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.0[addr as usize] = v
    }
}

/// One segment: where its runs start and end, and the registers they start with.
#[derive(Clone, Debug, Default)]
pub struct SegSpec {
    pub start: u16,
    /// Whether it starts the call, from the driver's entry.
    pub first: bool,
    /// The cut PC its runs end at; None where they return.
    pub end: Option<u16>,
    /// The registers by `PcodeVM` index at each start (the call's entry's for the first).
    pub regs: [u8; 16],
    /// The stack bytes its runs read before writing, each with the value every start holds.
    pub stack: Vec<(u16, u8)>,
}

/// A cell a unit's segment reads of an earlier unit's node, or of its own node where earlier
/// units may store it first in the call.
#[derive(Clone, Debug, Default)]
pub struct Link {
    pub seg: usize,
    pub cell: u32,
    pub mask: u8,
    /// The unit whose node holds it: None for the reading unit's own.
    pub unit: Option<usize>,
    /// The cell's column in that node.
    pub col: usize,
    /// Whether it is read after the owner's step in the same call (its node after the call).
    pub next: bool,
    /// `(unit, export)`: earlier units that may store it before the read in the call, in
    /// order; the last that did gives its value.
    pub over: Vec<(usize, usize)>,
}

/// A set of segments followed together, with its masked node cells and links.
#[derive(Clone, Debug, Default)]
pub struct UnitSpec {
    /// Its segments, in call order.
    pub segs: Vec<usize>,
    /// `(cell, mask)` of its node.
    pub cells: Vec<(u32, u8)>,
    pub links: Vec<Link>,
    /// `(cell, mask)`: state cells of later units its segments may store, each told in its
    /// node after the cells as whether its step stored it and the value it left.
    pub exports: Vec<(u32, u8)>,
}

impl UnitSpec {
    fn width(&self) -> usize {
        self.cells.len() + 2 * self.exports.len()
    }
}

/// What a run or the composition failed on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub failed: &'static str,
    pub detail: String,
    /// The address a run stored to outside the writable memory, for `store`.
    pub at: Option<u16>,
}

fn refuse(failed: &'static str, detail: String) -> Refusal {
    Refusal {
        failed,
        detail,
        at: None,
    }
}

/// The routine and the rules every run is held to.
pub struct Program<'a> {
    pub ram: &'a [u8; 0x10000],
    pub cpu: &'a Cpu,
    pub pc: u16,
    pub acc: u8,
    pub max_cycles: u64,
    pub cuts: &'a AddrSet,
    pub segs: &'a [SegSpec],
    pub units: &'a [UnitSpec],
    /// Memory some run may store to; the rest is constant.
    pub writable: &'a AddrSet,
    pub volatile: &'a AddrSet,
    /// The most calls a unit is followed for.
    pub chain: u64,
}

/// A unit's orbit.
#[derive(Clone, Debug, Default)]
pub struct Followed {
    pub mu: u64,
    pub lam: u64,
    /// Situations run, events stepped, and calls jumped over between them.
    pub runs: u64,
    pub steps: u64,
    pub jumped: u64,
    /// The upstream units folded into its state.
    pub folded: Vec<usize>,
}

/// A situation run: the unit, its node, and the value of each of its links.
pub type Situation = (usize, Vec<u8>, Vec<u8>);
/// A situation run: its class, the situation and the node it steps to.
pub type Transition = (u64, Situation, Vec<u8>);

/// The composition: each unit's orbit, what every situation run touched, each segment's most
/// cycles and the registers each read before writing.
#[derive(Default)]
pub struct Composed {
    /// The orbit of every unit's cells together.
    pub mu: u64,
    pub lam: u64,
    /// Per unit, its cells' values at each call asked for.
    pub probed: Vec<Vec<u8>>,
    pub units: Vec<Followed>,
    pub accesses: Vec<u64>,
    pub edges: Vec<u64>,
    pub cycles: Vec<u64>,
    /// Per segment, the writable memory its runs read before writing, and that they wrote.
    pub feed: Vec<Vec<u32>>,
    pub wrote: Vec<Vec<u32>>,
    /// Per segment, the registers some run read before writing.
    pub live: Vec<u16>,
    /// The first situation run of each class: a learner's taint of every other is its first's.
    pub situations: Vec<Situation>,
    /// Where asked for, every situation run with its class and the node it steps to.
    pub every: Vec<Transition>,
    /// The last instructions of the runs that return.
    pub exits: Vec<u16>,
    /// What the runs showed beside, where asked for.
    pub noted: Option<Noted>,
}

/// Byte strings to ids.
struct Interned {
    ids: FxMap<u64, Vec<u32>>,
    bytes: Vec<u8>,
    width: usize,
    count: u32,
}

impl Interned {
    fn new(width: usize) -> Self {
        Interned {
            ids: FxMap::default(),
            bytes: Vec::new(),
            width,
            count: 0,
        }
    }

    fn get(&self, id: u32) -> &[u8] {
        let w = self.width;
        &self.bytes[id as usize * w..(id as usize + 1) * w]
    }

    fn id(&mut self, key: &[u8]) -> u32 {
        let mut h = Fx(key.len() as u64);
        h.write(key);
        let h = h.finish();
        let w = self.width;
        if let Some(bucket) = self.ids.get(&h) {
            for &id in bucket {
                if &self.bytes[id as usize * w..(id as usize + 1) * w] == key {
                    return id;
                }
            }
        }
        let id = self.count;
        self.count += 1;
        self.bytes.extend_from_slice(key);
        self.ids.entry(h).or_default().push(id);
        id
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn lcm(a: u64, b: u64) -> u64 {
    a / gcd(a, b) * b
}

/// The phase of call `t` in an orbit `(mu, lam)`.
#[inline]
fn phase(t: u64, mu: u64, lam: u64) -> u64 {
    if t < mu {
        t
    } else {
        mu + (t - mu) % lam
    }
}

/// Runs situations of the program's units on a template of its memory.
struct Runner<'a> {
    prog: &'a Program<'a>,
    ram: Ram,
    w: Watcher,
    accesses: FxSet<u64>,
    edges: FxSet<u64>,
    cycles: Vec<u64>,
    feed: Vec<FxSet<u32>>,
    wrote: Vec<FxSet<u32>>,
    live: Vec<u16>,
    /// Per segment, the distinct registers its runs left.
    left: Vec<FxSet<[u8; 16]>>,
    /// Per segment, the distinct bytes its runs left where the next segment's stack is.
    stacked: Vec<FxSet<Vec<u8>>>,
    situations: Vec<Situation>,
    /// The classes of the situations run.
    classes: FxSet<u64>,
    /// Where asked for, every situation run with its class and the node it steps to.
    every: Option<Vec<Transition>>,
    noted: Option<Noted>,
    exits: FxSet<u16>,
}

impl<'a> Runner<'a> {
    fn new(prog: &'a Program<'a>) -> Self {
        let n = prog.segs.len();
        Runner {
            prog,
            ram: Ram(Box::new(*prog.ram)),
            w: Watcher::new(),
            accesses: FxSet::default(),
            edges: FxSet::default(),
            cycles: vec![0; n],
            feed: vec![FxSet::default(); n],
            wrote: vec![FxSet::default(); n],
            live: vec![0; n],
            left: vec![FxSet::default(); n],
            stacked: vec![FxSet::default(); n],
            situations: Vec::new(),
            classes: FxSet::default(),
            every: None,
            noted: None,
            exits: FxSet::default(),
        }
    }

    /// A situation run of class `class`: the first of its class kept to be learned, and
    /// every one where asked for.
    fn ran(&mut self, class: u64, sit: Situation, out: &[u8]) {
        if let Some(e) = self.every.as_mut() {
            e.push((class, sit.clone(), out.to_vec()));
        }
        if self.classes.insert(class) {
            self.situations.push(sit);
        }
    }

    /// Unit `u`'s next node from `node`, its links holding `links`, per link whether a run read
    /// it, and the class of its runs; each segment's run observed by its learner of `learn`.
    fn step(
        &mut self,
        u: usize,
        node: &[u8],
        links: &[u8],
        mut learn: Option<&mut [Learn]>,
    ) -> Result<(Vec<u8>, Vec<bool>, u64), Refusal> {
        let p = self.prog;
        let unit = &p.units[u];
        let mut undo: Vec<(u16, u8)> = Vec::new();
        for (&(c, _), &v) in unit.cells.iter().zip(node) {
            undo.push((c as u16, self.ram.0[c as usize]));
            self.ram.0[c as usize] = v;
            if let Some(n) = self.noted.as_mut() {
                n.wrote(c as u16, v);
            }
        }
        let mut read = vec![false; unit.links.len()];
        let mut stored = vec![false; unit.exports.len()];
        let mut class = Fx(u as u64);
        let mut got = Ok(());
        let mut log: Vec<(u16, u8)> = Vec::new();
        let base = p.cpu.sp;
        for &s in &unit.segs {
            let spec = &p.segs[s];
            for (k, l) in unit.links.iter().enumerate() {
                if l.seg == s {
                    undo.push((l.cell as u16, self.ram.0[l.cell as usize]));
                    self.ram.0[l.cell as usize] = links[k];
                }
            }
            let mut cpu = p.cpu.clone();
            set_regs(&mut cpu, START_REGS, spec.regs);
            self.w.start();
            let start = cpu.cycles;
            if spec.first {
                cpu.sp = base;
                enter(&mut cpu, &mut self.ram, &mut self.w, p.pc, p.acc);
            } else {
                for (k, byte) in [0x00u8, 0x01].into_iter().enumerate() {
                    let a = 0x100 | base.wrapping_sub(k as u8) as u16;
                    undo.push((a, self.ram.0[a as usize]));
                    self.ram.0[a as usize] = byte;
                }
                for &(a, v) in &spec.stack {
                    undo.push((a, self.ram.0[a as usize]));
                    self.ram.0[a as usize] = v;
                }
                cpu.pc = spec.start;
            }
            let end = start + p.max_cycles;
            let exit = match learn.as_deref_mut() {
                Some(ls) => {
                    let l = &mut ls[s];
                    l.hold_registers();
                    let mut ob = Observed {
                        inner: &mut self.ram,
                        eng: l,
                    };
                    run_segment(&mut cpu, &mut ob, &mut self.w, p.cuts, base, end)
                }
                None => match self.noted.as_mut() {
                    Some(n) => {
                        n.stamp += 1;
                        n.last = None;
                        let mut acc = Accesses::with_bases(&mut self.ram, None);
                        let exit = {
                            let mut b = Noting {
                                inner: &mut acc,
                                n: &mut *n,
                            };
                            run_segment(&mut cpu, &mut b, &mut self.w, p.cuts, base, end)
                        };
                        n.placed.add(&acc.log, &acc.bases, &p.ram[..], &n.slots);
                        exit
                    }
                    None => run_segment(&mut cpu, &mut self.ram, &mut self.w, p.cuts, base, end),
                },
            };
            if let Some(ls) = learn.as_deref_mut() {
                ls[s].end_call();
            }
            class.add(self.w.class.0);
            log.extend(self.w.log.iter().copied());
            for (k, &(c, _)) in unit.exports.iter().enumerate() {
                stored[k] |= self.w.wrote.contains(&c);
            }
            for (k, l) in unit.links.iter().enumerate() {
                if l.seg == s && (l.unit.is_none() || self.w.feed.contains(&l.cell)) {
                    read[k] = true;
                }
            }
            got = self.check(s, &cpu, exit, start);
            if got.is_err() {
                break;
            }
        }
        let mut out: Vec<u8> = unit
            .cells
            .iter()
            .map(|&(c, m)| self.ram.0[c as usize] & m)
            .collect();
        for (k, &(c, m)) in unit.exports.iter().enumerate() {
            let v = if stored[k] {
                self.ram.0[c as usize] & m
            } else {
                0
            };
            out.extend([stored[k] as u8, v]);
        }
        for &(a, old) in log.iter().rev() {
            self.ram.0[a as usize] = old;
        }
        for &(a, old) in undo.iter().rev() {
            self.ram.0[a as usize] = old;
        }
        got.map(|_| (out, read, class.0))
    }

    fn check(&mut self, s: usize, cpu: &Cpu, exit: Exit, start: u64) -> Result<(), Refusal> {
        let p = self.prog;
        let spec = &p.segs[s];
        let ends = match spec.end {
            Some(pc) => exit == Exit::Cut(pc),
            None => exit == Exit::Return,
        };
        if !ends {
            let how = format!("a run of segment {s} ends {exit:?}, not at {:?}", spec.end);
            return Err(refuse("segments", how));
        }
        match (exit, self.w.prev) {
            (Exit::Cut(pc), Some(last)) => {
                self.edges.insert((last as u64) << 16 | pc as u64);
            }
            (Exit::Return, Some(last)) => {
                self.exits.insert(last);
            }
            _ => {}
        }
        self.cycles[s] = self.cycles[s].max(cpu.cycles - start);
        for &loc in &self.w.feed {
            if loc >= REG {
                self.live[s] |= 1 << (loc - REG);
            } else if stack(loc) {
                let held = spec.stack.iter().any(|&(a, _)| a as u32 == loc);
                let pushed = spec.first || loc + 2 > 0x100 + p.cpu.sp as u32;
                if !held && !pushed {
                    let how = format!("segment {s} reads stack ${loc:04X} before writing it");
                    return Err(refuse("stack", how));
                }
            } else if p.volatile.contains(loc as u16) {
                let how = format!("segment {s} reads volatile ${loc:04X} before writing it");
                return Err(refuse("volatile", how));
            } else if p.writable.contains(loc as u16) {
                self.feed[s].insert(loc);
            }
        }
        for &loc in &self.w.wrote {
            if loc >= REG || stack(loc) || p.volatile.contains(loc as u16) {
                continue;
            }
            if !p.writable.contains(loc as u16) {
                let how = format!("segment {s} stores ${loc:04X}, outside the writable memory");
                let mut r = refuse("store", how);
                r.at = Some(loc as u16);
                return Err(r);
            }
            self.wrote[s].insert(loc);
        }
        self.left[s].insert(regs(cpu));
        let next = &p.segs[(s + 1) % p.segs.len()];
        let bytes = next
            .stack
            .iter()
            .map(|&(a, _)| self.ram.0[a as usize])
            .collect();
        self.stacked[s].insert(bytes);
        self.accesses.extend(self.w.accesses.iter().copied());
        self.edges.extend(self.w.edges.iter().copied());
        Ok(())
    }

    /// Whether every register a segment's runs read before writing is the one each run of the
    /// segment before it (the last for the first: the next call's) left.
    fn handed(&self) -> Result<(), Refusal> {
        let n = self.prog.segs.len();
        for s in 0..n {
            let next = (s + 1) % n;
            let want = &self.prog.segs[next].regs;
            let first = self.prog.segs[next].first;
            let live = self.live[next] as u32 & START_REGS & !(1 << 3);
            for got in &self.left[s] {
                for r in 0..16 {
                    if live >> r & 1 != 0 && got[r] != want[r] && !(first && r == 0) {
                        let how = format!(
                            "segment {s} leaves register {r} at {:#x}, segment {next} starts \
                             it at {:#x}",
                            got[r], want[r]
                        );
                        return Err(refuse("registers", how));
                    }
                }
                let sp = if first { self.prog.cpu.sp } else { want[3] };
                let held = &self.prog.segs[next].stack;
                for got in &self.stacked[s] {
                    if let Some(k) = (0..held.len()).find(|&k| got[k] != held[k].1) {
                        let how = format!(
                            "segment {s} leaves stack ${:04X} at {:#x}, segment {next} starts \
                             it at {:#x}",
                            held[k].0, got[k], held[k].1
                        );
                        return Err(refuse("stack", how));
                    }
                }
                if got[3] != sp {
                    let how = format!("segment {s} leaves the stack at {:#x}, not {sp:#x}", got[3]);
                    return Err(refuse("registers", how));
                }
            }
        }
        Ok(())
    }
}

/// A unit's state: its node and the phase of its folded upstream units.
#[inline]
fn state(node: u32, ph: u64) -> u64 {
    (ph << 32) | node as u64
}

/// The transitions of one unit's state as they are learned.
enum Entry {
    /// Its next node, reading no unfolded link.
    Next(u32),
    /// The unfolded links its runs read, and a version naming that list.
    Reads(Vec<usize>, u32),
}

/// A followed unit: its state at any call.
struct Done {
    f: Followed,
    nodes: Interned,
    /// `(call, state)` from which the states up to the next anchor follow by `quiet`, from
    /// call 0, up to `mu + lam`.
    anchors: Vec<(u64, u64)>,
    /// The next state of a state no event follows.
    quiet: FxMap<u64, u64>,
    /// The last call asked for and its state, to go on from.
    last: Cell<(u64, u64)>,
}

impl Done {
    /// The state at call `t`.
    fn state_at(&self, t: u64) -> u64 {
        let t = phase(t, self.f.mu, self.f.lam);
        let i = self.anchors.partition_point(|&(c, _)| c <= t) - 1;
        let (mut c, mut s) = self.anchors[i];
        let (lc, ls) = self.last.get();
        if lc <= t && lc >= c {
            (c, s) = (lc, ls);
        }
        while c < t {
            s = self.quiet[&s];
            c += 1;
        }
        self.last.set((t, s));
        s
    }

    fn cell(&self, t: u64, col: usize) -> u8 {
        self.nodes.get(self.state_at(t) as u32)[col]
    }
}

/// Follow every unit of `prog` in order: each unit's orbit, with what its situation runs
/// touched, the orbit of every unit's cells together, and each unit's cells at each call of
/// `probes`; with `noted`, what the runs show beside told to it.
pub fn compose(prog: &Program, probes: &[u64], noted: Option<Noted>) -> Result<Composed, Refusal> {
    compose_every(prog, probes, noted, false)
}

/// Run each of `every` (situations run by [`compose_every`]) again on a memory whose writable
/// and stack bytes outside every unit's cells, exports, links and segment stack bytes are
/// changed: a run that does not step to the node it stepped to, or runs as another class,
/// read one of them.
pub fn verify_transitions(prog: &Program, every: &[Transition]) -> Result<(), Refusal> {
    let mut keep = vec![false; 0x10000];
    for u in prog.units {
        for &(c, _) in u.cells.iter().chain(&u.exports) {
            if c < 0x10000 {
                keep[c as usize] = true;
            }
        }
        for l in &u.links {
            if l.cell < 0x10000 {
                keep[l.cell as usize] = true;
            }
        }
    }
    for s in prog.segs {
        for &(a, _) in &s.stack {
            keep[a as usize] = true;
        }
    }
    let mut ram = *prog.ram;
    for a in 0..=0xFFFFu16 {
        if (prog.writable.contains(a) || stack(a as u32)) && !keep[a as usize] {
            ram[a as usize] ^= 0xA5;
        }
    }
    let poisoned = Program { ram: &ram, ..*prog };
    let mut runner = Runner::new(&poisoned);
    for (class, (u, node, links), out) in every {
        let (got, _, c) = runner.step(*u, node, links, None)?;
        if got != *out || c != *class {
            let how = format!("unit {u} runs otherwise from {node:?} with links {links:?}");
            return Err(refuse("transition", how));
        }
    }
    Ok(())
}

/// [`compose`], with `every` each situation run and its class in [`Composed::every`].
pub fn compose_every(
    prog: &Program,
    probes: &[u64],
    noted: Option<Noted>,
    every: bool,
) -> Result<Composed, Refusal> {
    let mut runner = Runner::new(prog);
    runner.noted = noted;
    runner.every = every.then(Vec::new);
    let mut done: Vec<Done> = Vec::new();
    for (u, unit) in prog.units.iter().enumerate() {
        let late = |w: usize| w >= u;
        if unit
            .links
            .iter()
            .any(|l| l.unit.is_some_and(late) || l.over.iter().any(|&(w, _)| late(w)))
        {
            return Err(refuse(
                "links",
                format!("unit {u} reads a unit not before it"),
            ));
        }
        let got = follow(&mut runner, &done, u)?;
        done.push(got);
    }
    runner.handed()?;
    let total: u64 = runner.cycles.iter().sum();
    if total > prog.max_cycles {
        let how = format!("the segments' longest runs take {total} cycles together");
        return Err(refuse("cycles", how));
    }
    let lam = done.iter().fold(1, |l, d| lcm(l, d.f.lam));
    let plain = |d: &Done, u: usize, t: u64| {
        let n = prog.units[u].cells.len();
        d.nodes.get(d.state_at(t) as u32)[..n].to_vec()
    };
    let mut mu = 0;
    for (u, d) in done.iter().enumerate() {
        let mut m = d.f.mu;
        while m > 0 && plain(d, u, m - 1) == plain(d, u, m - 1 + lam) {
            m -= 1;
        }
        mu = mu.max(m);
    }
    let probed = done
        .iter()
        .enumerate()
        .map(|(u, d)| probes.iter().flat_map(|&t| plain(d, u, t)).collect())
        .collect();
    let sorted = |s: FxSet<u64>| {
        let mut v: Vec<u64> = s.into_iter().collect();
        v.sort_unstable();
        v
    };
    let cells = |s: &FxSet<u32>| {
        let mut v: Vec<u32> = s.iter().copied().collect();
        v.sort_unstable();
        v
    };
    Ok(Composed {
        mu,
        lam,
        probed,
        units: done.into_iter().map(|d| d.f).collect(),
        feed: runner.feed.iter().map(cells).collect(),
        wrote: runner.wrote.iter().map(cells).collect(),
        accesses: sorted(runner.accesses),
        edges: sorted(runner.edges),
        cycles: runner.cycles,
        live: runner.live,
        situations: runner.situations,
        every: runner.every.unwrap_or_default(),
        exits: {
            let mut v: Vec<u16> = runner.exits.into_iter().collect();
            v.sort_unstable();
            v
        },
        noted: runner.noted,
    })
}

/// The state tables of one unit as it is followed.
struct Tables<'d> {
    u: usize,
    done: &'d [Done],
    is_folded: Vec<bool>,
    fold: (u64, u64),
    nodes: Interned,
    table: FxMap<u64, Entry>,
    reads: FxMap<(u64, u32, Vec<u8>), u32>,
    versions: u32,
}

impl Tables<'_> {
    /// Each link's value at call `t` from state node `node`.
    fn link_values(&self, units: &[UnitSpec], node: &[u8], t: u64) -> Vec<u8> {
        units[self.u]
            .links
            .iter()
            .map(|l| {
                let mut v = match l.unit {
                    Some(w) => self.done[w].cell(t + l.next as u64, l.col),
                    None => node[l.col],
                };
                for &(w, k) in &l.over {
                    let at = units[w].cells.len() + 2 * k;
                    if self.done[w].cell(t + 1, at) != 0 {
                        v = self.done[w].cell(t + 1, at + 1);
                    }
                }
                v & l.mask
            })
            .collect()
    }

    /// The state after `s` at call `t`, and whether its situation read an unfolded link;
    /// the situation run where it is not yet known.
    fn next(
        &mut self,
        runner: &mut Runner,
        f: &mut Followed,
        s: u64,
        t: u64,
    ) -> Result<(u64, bool), Refusal> {
        let units = runner.prog.units;
        let (node, fph) = (s as u32, s >> 32);
        let here = self.nodes.get(node).to_vec();
        let after = state(0, phase(fph + 1, self.fold.0, self.fold.1));
        let all = match self.table.get(&s) {
            Some(Entry::Next(n)) => return Ok((after | *n as u64, false)),
            Some(Entry::Reads(which, v)) => {
                let all = self.link_values(units, &here, t);
                let key: Vec<u8> = which.iter().map(|&k| all[k]).collect();
                if let Some(&n) = self.reads.get(&(s, *v, key)) {
                    return Ok((after | n as u64, true));
                }
                all
            }
            None => self.link_values(units, &here, t),
        };
        let (out, read, class) = runner.step(self.u, &here, &all, None)?;
        runner.ran(class, (self.u, here, all.clone()), &out);
        f.runs += 1;
        let n = self.nodes.id(&out);
        let unfolded: Vec<usize> = (0..read.len())
            .filter(|&k| read[k] && !self.is_folded[k])
            .collect();
        let (which, v) = match self.table.remove(&s) {
            None if unfolded.is_empty() => {
                self.table.insert(s, Entry::Next(n));
                return Ok((after | n as u64, false));
            }
            None => {
                self.versions += 1;
                (unfolded, self.versions)
            }
            Some(Entry::Reads(mut which, v)) => {
                if unfolded.iter().all(|k| which.contains(k)) {
                    (which, v)
                } else {
                    which.extend(unfolded);
                    which.sort_unstable();
                    which.dedup();
                    self.versions += 1;
                    (which, self.versions)
                }
            }
            Some(Entry::Next(_)) => {
                let how = format!(
                    "unit {} reads a link it did not in the same situation",
                    self.u
                );
                return Err(refuse("determinism", how));
            }
        };
        let key: Vec<u8> = which.iter().map(|&k| all[k]).collect();
        self.reads.insert((s, v, key), n);
        self.table.insert(s, Entry::Reads(which, v));
        Ok((after | n as u64, true))
    }
}

fn follow(runner: &mut Runner, done: &[Done], u: usize) -> Result<Done, Refusal> {
    let prog = runner.prog;
    let unit = &prog.units[u];
    let sources = |l: &Link| {
        let mut v: Vec<usize> = l.over.iter().map(|&(w, _)| w).collect();
        v.extend(l.unit);
        v
    };
    let mut ups: Vec<usize> = unit.links.iter().flat_map(sources).collect();
    ups.sort_unstable();
    ups.dedup();
    let len = |w: usize| done[w].f.mu + done[w].f.lam;
    let longest = ups.iter().map(|&w| len(w)).max().unwrap_or(0);
    let folded: Vec<usize> = ups
        .iter()
        .copied()
        .filter(|&w| len(w).saturating_mul(len(w)) <= longest)
        .collect();
    let orbit = |ws: &mut dyn Iterator<Item = usize>| {
        ws.fold((0u64, 1u64), |(m, l), w| {
            (m.max(done[w].f.mu), lcm(l, done[w].f.lam))
        })
    };
    let fold = orbit(&mut folded.iter().copied());
    let (um, ul) = orbit(&mut ups.iter().copied().filter(|w| !folded.contains(w)));
    let mut start: Vec<u8> = unit
        .cells
        .iter()
        .map(|&(c, m)| prog.ram[c as usize] & m)
        .collect();
    start.resize(unit.width(), 0);
    let mut tab = Tables {
        u,
        done,
        is_folded: unit
            .links
            .iter()
            .map(|l| sources(l).iter().all(|w| folded.contains(w)))
            .collect(),
        fold,
        nodes: Interned::new(unit.width()),
        table: FxMap::default(),
        reads: FxMap::default(),
        versions: 0,
    };
    let mut f = Followed {
        folded,
        ..Followed::default()
    };
    let mut quiet: FxMap<u64, u64> = FxMap::default();
    let mut jump: FxMap<u64, (u64, u64)> = FxMap::default();
    let mut anchors: Vec<(u64, u64)> = Vec::new();
    let mut seen: FxMap<(u64, u64), u64> = FxMap::default();
    let too_long = || {
        let how = format!("unit {u} does not repeat within {} calls", prog.chain);
        Err(refuse("repeat", how))
    };
    let (mut t, mut s) = (0u64, state(tab.nodes.id(&start), 0));
    loop {
        anchors.push((t, s));
        // Jump over the calls whose situations read no unfolded link.
        let (d, e) = match jump.get(&s) {
            Some(&j) => j,
            None => {
                let mut path: Vec<u64> = Vec::new();
                let mut on: FxMap<u64, usize> = FxMap::default();
                let mut cur = s;
                let end = loop {
                    if let Some(&j) = jump.get(&cur) {
                        break Some(j);
                    }
                    if let Some(&i) = on.get(&cur) {
                        // A cycle of states reading no unfolded link: the unit's orbit.
                        f.jumped += path.len() as u64;
                        for w in path.windows(2) {
                            quiet.insert(w[0], w[1]);
                        }
                        quiet.insert(path[path.len() - 1], path[i]);
                        f.mu = t + i as u64;
                        f.lam = (path.len() - i) as u64;
                        return Ok(Done {
                            f,
                            nodes: tab.nodes,
                            anchors,
                            quiet,
                            last: Cell::new((u64::MAX, 0)),
                        });
                    }
                    let tt = t + path.len() as u64;
                    let (n, event) = tab.next(runner, &mut f, cur, tt)?;
                    if event {
                        break None;
                    }
                    on.insert(cur, path.len());
                    path.push(cur);
                    cur = n;
                    if t + path.len() as u64 > prog.chain {
                        return too_long();
                    }
                };
                let (tail, e) = end.unwrap_or((0, cur));
                let total = path.len() as u64 + tail;
                for (i, w) in path.iter().enumerate() {
                    jump.insert(*w, (total - i as u64, e));
                    quiet.insert(*w, path.get(i + 1).copied().unwrap_or(cur));
                }
                (total, e)
            }
        };
        if d > 0 {
            f.jumped += d;
            t += d;
            s = e;
            anchors.push((t, s));
        }
        let key = (
            s,
            if t >= um {
                phase(t, um, ul)
            } else {
                u64::MAX - t
            },
        );
        if let Some(&t0) = seen.get(&key) {
            let lam = t - t0;
            let mut got = Done {
                f: Followed {
                    mu: t,
                    lam,
                    ..Followed::default()
                },
                nodes: Interned::new(0),
                anchors,
                quiet,
                last: Cell::new((u64::MAX, 0)),
            };
            // The least preperiod: the first call whose state the period repeats.
            let (mut lo, mut hi) = (um.min(t0), t0);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if got.state_at(mid) == got.state_at(mid + lam) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            f.mu = lo.max(um);
            f.lam = lam;
            got.last.set((u64::MAX, 0));
            got.f = f;
            got.nodes = tab.nodes;
            return Ok(got);
        }
        seen.insert(key, t);
        f.steps += 1;
        let (n, _) = tab.next(runner, &mut f, s, t)?;
        s = n;
        t += 1;
        if t > prog.chain {
            return too_long();
        }
    }
}

/// Per segment, a bit-tracking learner of `control` (`{pc: branches}`) over every run of the
/// segment in `situations`, each run twice so each takes the implicit flows every other found;
/// each run one call, its registers held.
pub fn learn_situations(
    prog: &Program,
    situations: &[Situation],
    control: &[(u16, Vec<u16>)],
) -> Result<Vec<Learned>, Refusal> {
    let mut runner = Runner::new(prog);
    let mut learns = learners(prog, control);
    for _ in 0..2 {
        for (u, node, links) in situations {
            runner.step(*u, node, links, Some(&mut learns))?;
        }
    }
    Ok(learns.iter().map(Learn::learned).collect())
}

fn learners(prog: &Program, control: &[(u16, Vec<u16>)]) -> Vec<Learn> {
    (0..prog.segs.len())
        .map(|_| Learn::new(control, prog.writable.clone(), false).with_bits())
        .collect()
}

/// Per segment, as [`learn_situations`], over `calls` calls run whole from the program's
/// memory and registers, cut at its cuts into its segments.
pub fn learn_calls(
    prog: &Program,
    calls: usize,
    control: &[(u16, Vec<u16>)],
) -> Result<Vec<Learned>, Refusal> {
    let mut learns = learners(prog, control);
    for _ in 0..2 {
        let mut ram = Ram(Box::new(*prog.ram));
        let mut cpu = prog.cpu.clone();
        let mut w = Watcher::new();
        let base = cpu.sp;
        for call in 0..calls {
            let start = cpu.cycles;
            enter(&mut cpu, &mut ram, &mut w, prog.pc, prog.acc);
            for (s, spec) in prog.segs.iter().enumerate() {
                w.start();
                let l = &mut learns[s];
                l.hold_registers();
                let mut ob = Observed {
                    inner: &mut ram,
                    eng: l,
                };
                let end = start + prog.max_cycles;
                let exit = run_segment(&mut cpu, &mut ob, &mut w, prog.cuts, base, end);
                learns[s].end_call();
                let want = match spec.end {
                    Some(pc) => Exit::Cut(pc),
                    None => Exit::Return,
                };
                if exit != want {
                    let how = format!("call {call} leaves segment {s} {exit:?}, not {want:?}");
                    return Err(refuse("segments", how));
                }
            }
        }
    }
    Ok(learns.iter().map(Learn::learned).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two voices stepping positions through lengths 3 and 5, cut at the loop.
    fn voices() -> Box<[u8; 0x10000]> {
        let mut ram = Box::new([0u8; 0x10000]);
        let code = [
            0xA2, 0x01, 0xFE, 0x20, 0x10, 0xBD, 0x20, 0x10, 0xDD, 0x22, 0x10, 0xD0, 0x05, 0xA9,
            0x00, 0x9D, 0x20, 0x10, 0xCA, 0x10, 0xED, 0x60,
        ];
        ram[0x1000..0x1000 + code.len()].copy_from_slice(&code);
        ram[0x1022] = 3;
        ram[0x1023] = 5;
        ram
    }

    fn seg(start: u16, first: bool, end: Option<u16>, x: u8) -> SegSpec {
        let mut regs = [0u8; 16];
        regs[1] = x;
        regs[3] = 0xFB;
        SegSpec {
            start,
            first,
            end,
            regs,
            stack: Vec::new(),
        }
    }

    fn unit(s: usize, cell: u32) -> UnitSpec {
        UnitSpec {
            segs: vec![s],
            cells: vec![(cell, 0xFF)],
            ..UnitSpec::default()
        }
    }

    fn composed(max_cycles: u64, writable: &[u16]) -> Result<Composed, Refusal> {
        let ram = voices();
        let mut cpu = Cpu::new();
        cpu.sp = 0xFD;
        let mut cuts = AddrSet::default();
        cuts.insert(0x1002);
        let mut first = seg(0x1000, true, Some(0x1002), 0);
        first.regs[3] = 0xFD;
        let segs = [
            first,
            seg(0x1002, false, Some(0x1002), 1),
            seg(0x1002, false, None, 0),
        ];
        let units = [
            UnitSpec {
                segs: vec![0],
                ..UnitSpec::default()
            },
            unit(1, 0x1021),
            unit(2, 0x1020),
        ];
        let mut w = AddrSet::default();
        for &a in writable {
            w.insert(a);
        }
        let prog = Program {
            ram: &ram,
            cpu: &cpu,
            pc: 0x1000,
            acc: 0,
            max_cycles,
            cuts: &cuts,
            segs: &segs,
            units: &units,
            writable: &w,
            volatile: &AddrSet::default(),
            chain: 1 << 20,
        };
        compose(&prog, &[0, 1, 7], None)
    }

    #[test]
    fn voices_compose_to_the_lcm_of_their_periods() {
        let c = composed(1000, &[0x1020, 0x1021]).unwrap();
        let orbits: Vec<_> = c.units.iter().map(|f| (f.mu, f.lam)).collect();
        assert_eq!(orbits, [(0, 1), (0, 5), (0, 3)]);
        assert_eq!((c.mu, c.lam), (0, 15));
        assert_eq!(c.probed[1], [0, 1, 2], "voice 1 at calls 0, 1 and 7");
        assert_eq!(c.probed[2], [0, 1, 1], "voice 0 at calls 0, 1 and 7");
        assert_eq!(
            c.situations.len(),
            5,
            "a voice wraps or not: two classes each"
        );
    }

    #[test]
    fn a_store_outside_the_writable_memory_is_refused_where_it_falls() {
        let r = composed(1000, &[0x1021]).err().unwrap();
        assert_eq!((r.failed, r.at), ("store", Some(0x1020)));
    }

    #[test]
    fn segments_whose_longest_runs_pass_the_limit_together_are_refused() {
        let r = composed(30, &[0x1020, 0x1021]).err().unwrap();
        assert_eq!(r.failed, "cycles");
    }

    #[test]
    fn interned_bytes_keep_their_ids_and_phases_wrap_after_the_preperiod() {
        let mut i = Interned::new(2);
        assert_eq!((i.id(&[1, 2]), i.id(&[3, 4]), i.id(&[1, 2])), (0, 1, 0));
        assert_eq!(i.get(1), [3, 4]);
        assert_eq!((phase(1, 2, 3), phase(7, 2, 3)), (1, 4));
        assert_eq!(lcm(4, 6), 12);
    }
}
