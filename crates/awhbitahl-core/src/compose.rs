//! Calls cut into segments, segments grouped into units, and the orbit of every unit composed
//! from those of the units it reads (`docs/segmentation.md`).
//!
//! A unit's node is the masked values of the state cells its segments store. Its next node is
//! a function of its node and the masked values its segments read of earlier units' nodes (its
//! links). Each distinct situation is run once, as the code of the unit's segments alone on a
//! template of the memory; every later call that meets it is a lookup.
//!
//! An upstream unit is folded into a unit's state where its orbit is short beside the others
//! it reads, or its period is no more than the combinations of values the links read of it. A unit that reads no other
//! upstream unit is followed: it steps from its start, each situation run once, and its
//! orbit is the first repeat of its state. A unit that reads another upstream unit is closed instead: each of
//! those links is keyed on the masked values its cell takes over the source unit's nodes,
//! never on the source's phase, and the unit's situations are every one reachable from its
//! start over those values.

use std::cell::{Cell, OnceCell};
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
pub(crate) const START_REGS: u32 = 0x6F0F;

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

    /// Whether the run in progress, or the last one, wrote `loc`.
    #[inline]
    pub(crate) fn has_written(&self, loc: u32) -> bool {
        self.touched[loc as usize] == self.stamp << 1 | 1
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
    /// Per byte, bit 0 once fetched, bit 1 once fetched other than as an address or transfer,
    /// bit 2 once fetched as an opcode.
    pub kind: Vec<u8>,
    /// Per byte, the values stores left in it, where writable.
    pub stored: Vec<[u64; 4]>,
    /// Per byte, whether some run of a segment loads it before storing it.
    pub early: Vec<bool>,
    writable: Vec<bool>,
    first: Vec<u32>,
    pub(crate) stamp: u32,
    pub(crate) last: Option<u64>,
    /// Where kept, `(address, kind)` of each byte fetched and `(address, EARLY)` of each byte
    /// loaded before stored, in the run being noted.
    pub(crate) trail: Option<Vec<(u16, u8)>>,
}

/// The tag of a [`Noted::trail`] entry for a byte loaded before stored.
pub(crate) const EARLY: u8 = 0x80;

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
            trail: None,
        }
    }

    #[inline(always)]
    pub(crate) fn wrote(&mut self, a: u16, v: u8) {
        if self.writable[a as usize] {
            self.stored[a as usize][v as usize >> 6] |= 1 << (v & 63);
        }
    }
}

/// `inner` with [`Noted`] told each instruction's bytes, each store and each data access.
pub(crate) struct Noting<'a, B: Bus> {
    pub(crate) inner: &'a mut B,
    pub(crate) n: &'a mut Noted,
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
            if let Some(t) = n.trail.as_mut() {
                t.push((addr, EARLY));
            }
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
            let kind = 1 | (!operand as u8) << 1 | ((j == 0) as u8) << 2;
            n.kind[a as usize] |= kind;
            if let Some(t) = n.trail.as_mut() {
                t.push((a, kind));
            }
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
pub(crate) fn enter<B: Bus>(cpu: &mut Cpu, bus: &mut B, w: &mut Watcher, pc: u16, acc: u8) {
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

pub(crate) fn refuse(failed: &'static str, detail: String) -> Refusal {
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
    /// Per unit, the upstream units folded into its state, where given; else chosen.
    pub folds: Option<&'a [Vec<usize>]>,
}

/// A unit's orbit.
#[derive(Clone, Debug, Default)]
pub struct Followed {
    pub mu: u64,
    pub lam: u64,
    /// Situations run, and states a closed unit stepped.
    pub runs: u64,
    pub steps: u64,
    /// The upstream units folded into its state.
    pub folded: Vec<usize>,
    /// Whether it is closed over its links' values rather than followed (`mu`, `lam` 0).
    pub closed: bool,
    /// The distinct nodes it reaches.
    pub nodes: u64,
    /// Per link of a closed unit, the modulus of its source's period its values are keyed on
    /// by the node's own phase: 0 where it is not.
    pub moduli: Vec<u64>,
    /// Situations run for it by every closure tried, the kept one's `runs` among them.
    pub spent: u64,
}

/// A situation run: the unit, its node, and the value of each of its links.
pub type Situation = (usize, Vec<u8>, Vec<u8>);
/// A situation run: its class, the situation and the node it steps to.
pub type Transition = (u64, Situation, Vec<u8>);

/// The composition: each unit's orbit, what every situation run touched, each segment's most
/// cycles and the registers each read before writing.
#[derive(Default)]
pub struct Composed {
    /// The orbit of every unit's cells together; `lam` 0 where a unit is closed.
    pub mu: u64,
    pub lam: u64,
    /// Per unit, its cells' values at each call asked for; for a closed unit, every node it
    /// reaches instead, ascending.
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
    /// The class of each of `situations`.
    situation_classes: Vec<u64>,
    /// The classes of the situations run.
    classes: FxSet<u64>,
    /// `(segment, class)` of every segment run checked.
    kinds: FxSet<(usize, u64)>,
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
            situation_classes: Vec::new(),
            classes: FxSet::default(),
            kinds: FxSet::default(),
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
            self.situation_classes.push(class);
        }
    }

    /// A runner like this one, with nothing run yet.
    fn fresh(&self) -> Self {
        let mut r = Runner::new(self.prog);
        r.every = self.every.as_ref().map(|_| Vec::new());
        r
    }

    /// What `o` ran, added to what this one did; None where this one notes its runs beside.
    fn absorb(&mut self, o: Runner) -> Option<()> {
        if self.noted.is_some() {
            return None;
        }
        self.accesses.extend(o.accesses);
        self.edges.extend(o.edges);
        for s in 0..self.cycles.len() {
            self.cycles[s] = self.cycles[s].max(o.cycles[s]);
            self.live[s] |= o.live[s];
        }
        for (a, b) in self.feed.iter_mut().zip(o.feed) {
            a.extend(b);
        }
        for (a, b) in self.wrote.iter_mut().zip(o.wrote) {
            a.extend(b);
        }
        for (a, b) in self.left.iter_mut().zip(o.left) {
            a.extend(b);
        }
        for (a, b) in self.stacked.iter_mut().zip(o.stacked) {
            a.extend(b);
        }
        for (sit, c) in o.situations.into_iter().zip(o.situation_classes) {
            if self.classes.insert(c) {
                self.situations.push(sit);
                self.situation_classes.push(c);
            }
        }
        if let (Some(e), Some(more)) = (self.every.as_mut(), o.every) {
            e.extend(more);
        }
        self.exits.extend(o.exits);
        self.kinds.extend(o.kinds);
        Some(())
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
        let next = &p.segs[(s + 1) % p.segs.len()];
        let bytes = next
            .stack
            .iter()
            .map(|&(a, _)| self.ram.0[a as usize])
            .collect();
        self.stacked[s].insert(bytes);
        self.left[s].insert(regs(cpu));
        // A run's accesses, edges, cycles and what it reads and writes are its class's.
        if !self.kinds.insert((s, self.w.class.0)) {
            return Ok(());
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
    /// Per column of its nodes, the values it holds over them.
    values: Vec<Vec<u8>>,
    /// For a closed unit, the columns that step alike whatever its links hold, followed.
    proj: Option<Proj>,
    /// For a closed unit with `proj`, the nodes it reaches at each call up to its `mu + lam`.
    phased: Vec<Vec<u32>>,
    /// For a followed unit, its node at each call up to `mu + lam`, once asked for by phase.
    by_phase: OnceCell<Vec<u32>>,
}

/// The columns of a closed unit's nodes whose next values are a function of their own and of
/// the folded phase in every situation run: an orbit of their own, from call 0.
struct Proj {
    cols: Vec<usize>,
    mu: u64,
    lam: u64,
    /// Their values at each call up to `mu + lam`, `cols.len()` a call.
    seq: Vec<u8>,
    /// The call up to `mu + lam` of each of their values with the folded phase.
    index: FxMap<(Vec<u8>, u64), u64>,
}

/// Per column of `nodes`, the distinct values it holds over them, ascending.
fn columns(nodes: &Interned) -> Vec<Vec<u8>> {
    let mut seen = vec![[false; 256]; nodes.width];
    for id in 0..nodes.count {
        for (c, &v) in nodes.get(id).iter().enumerate() {
            seen[c][v as usize] = true;
        }
    }
    seen.iter()
        .map(|b| (0..=255u8).filter(|&v| b[v as usize]).collect())
        .collect()
}

/// Per export column `at` (its stored flag) of `nodes`, the values left where it is stored.
fn stored_values(nodes: &Interned, at: usize) -> Vec<u8> {
    let mut seen = [false; 256];
    for id in 0..nodes.count {
        let n = nodes.get(id);
        if n[at] != 0 {
            seen[n[at + 1] as usize] = true;
        }
    }
    (0..=255u8).filter(|&v| seen[v as usize]).collect()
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
        match &self.proj {
            Some(p) if self.f.closed => {
                let i = p
                    .cols
                    .iter()
                    .position(|&c| c == col)
                    .expect("a followed column");
                p.seq[phase(t, p.mu, p.lam) as usize * p.cols.len() + i]
            }
            _ => {
                let at = self.by_phase.get_or_init(|| {
                    (0..self.f.mu + self.f.lam)
                        .map(|t| self.state_at(t) as u32)
                        .collect()
                });
                self.nodes.get(at[phase(t, self.f.mu, self.f.lam) as usize])[col]
            }
        }
    }

    /// `(mu, lam)` of the calls its nodes are a function of: its orbit, or for a closed unit
    /// its own phase's.
    fn cycle(&self) -> Option<(u64, u64)> {
        if !self.f.closed {
            return Some((self.f.mu, self.f.lam));
        }
        self.proj.as_ref().map(|p| (p.mu, p.lam))
    }

    /// The values column `col` of its nodes may hold at call `t`.
    fn values_at(&self, t: u64, col: usize) -> Vec<u8> {
        match &self.proj {
            Some(p) if self.f.closed && !p.cols.contains(&col) => {
                let at = &self.phased[phase(t, p.mu, p.lam) as usize];
                at.iter().map(|&id| self.nodes.get(id)[col]).collect()
            }
            _ => vec![self.cell(t, col)],
        }
    }

    /// `(mu, lam)` of its cells read at `cols`, where they are followed.
    fn period(&self, cols: &[usize]) -> Option<(u64, u64)> {
        if !self.f.closed {
            return Some((self.f.mu, self.f.lam));
        }
        let p = self.proj.as_ref()?;
        cols.iter()
            .all(|c| p.cols.contains(c))
            .then_some((p.mu, p.lam))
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
    let closed = done.iter().any(|d| d.f.closed);
    let followed = || done.iter().enumerate().filter(|(_, d)| !d.f.closed);
    let lam = if closed {
        0
    } else {
        followed().fold(1, |l, (_, d)| lcm(l, d.f.lam))
    };
    let plain = |d: &Done, u: usize, t: u64| {
        let n = prog.units[u].cells.len();
        d.nodes.get(d.state_at(t) as u32)[..n].to_vec()
    };
    let mut mu = 0;
    if !closed {
        for (u, d) in followed() {
            let mut m = d.f.mu;
            while m > 0 && plain(d, u, m - 1) == plain(d, u, m - 1 + lam) {
                m -= 1;
            }
            mu = mu.max(m);
        }
    }
    let probed = done
        .iter()
        .enumerate()
        .map(|(u, d)| {
            if d.f.closed {
                let n = prog.units[u].cells.len();
                let mut every: Vec<Vec<u8>> = (0..d.nodes.count)
                    .map(|id| d.nodes.get(id)[..n].to_vec())
                    .collect();
                every.sort_unstable();
                every.dedup();
                every.concat()
            } else {
                probes.iter().flat_map(|&t| plain(d, u, t)).collect()
            }
        })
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
    /// Each state's next node, as learned.
    table: FxMap<u64, u32>,
    /// Where its links are keyed on its own phase, how.
    cong: Option<Cong>,
}

/// How a closed unit keys its links on its own phase: its [`Proj`] found by a first closure,
/// per link the modulus `g` of its source's period (0: not keyed), and the values found.
struct Cong {
    cols: Vec<usize>,
    index: FxMap<(Vec<u8>, u64), u64>,
    mu: u64,
    g: Vec<u64>,
    cache: FxMap<(usize, u64), Vec<u8>>,
}

/// The [`Cong`] of unit `u` closed first as `first`: None where it has no own phase or no
/// link from a unit with a period of its own.
fn congruence(prog: &Program, done: &[Done], u: usize, first: &Done) -> Option<Cong> {
    let p = first.proj.as_ref()?;
    let g: Vec<u64> = prog.units[u]
        .links
        .iter()
        .map(|l| match l.unit {
            Some(w) => done[w].cycle().map_or(0, |(_, lw)| gcd(p.lam, lw)),
            None => 0,
        })
        .collect();
    g.iter().any(|&m| m != 0).then(|| Cong {
        cols: p.cols.clone(),
        index: p.index.clone(),
        mu: p.mu,
        g,
        cache: FxMap::default(),
    })
}

impl Tables<'_> {
    /// Each link's value at call `t` from state node `node`.
    fn link_values(&self, units: &[UnitSpec], node: &[u8], t: u64) -> Vec<u8> {
        self.values_of(units, node, t, false)
    }

    /// Each folded link's value at call `t` from state node `node`, 0 for the others.
    fn folded_values(&self, units: &[UnitSpec], node: &[u8], t: u64) -> Vec<u8> {
        self.values_of(units, node, t, true)
    }

    fn values_of(&self, units: &[UnitSpec], node: &[u8], t: u64, folded: bool) -> Vec<u8> {
        units[self.u]
            .links
            .iter()
            .enumerate()
            .map(|(k, l)| {
                if folded && !self.is_folded[k] {
                    return 0;
                }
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

    /// The values link `k` may hold from node `node`, ascending: those its cell takes over
    /// the source unit's nodes (`node`'s own for its own cell) and those the units that may
    /// store it before the read leave, each under the link's mask.
    fn link_set(&mut self, units: &[UnitSpec], k: usize, node: &[u8], ph: u64) -> Vec<u8> {
        let l = &units[self.u].links[k];
        let mut seen = [false; 256];
        match (l.unit, self.congruent(units, k, node, ph)) {
            (_, Some(vs)) => {
                for v in vs {
                    seen[(v & l.mask) as usize] = true;
                }
            }
            (Some(w), None) => {
                for &v in &self.done[w].values[l.col] {
                    seen[(v & l.mask) as usize] = true;
                }
            }
            (None, None) => seen[(node[l.col] & l.mask) as usize] = true,
        }
        for &(w, e) in &l.over {
            let at = units[w].cells.len() + 2 * e;
            for v in stored_values(&self.done[w].nodes, at) {
                seen[(v & l.mask) as usize] = true;
            }
        }
        (0..=255u8).filter(|&v| seen[v as usize]).collect()
    }

    /// The values link `k`'s source holds at the calls state `(node, ph)` may be met at, where
    /// the link is keyed on the unit's own phase: at a phase `i` of its own `(mu, lam)`, call
    /// `i` itself below `mu`, else every call congruent to `i` modulo the link's `g`.
    fn congruent(&mut self, units: &[UnitSpec], k: usize, node: &[u8], ph: u64) -> Option<Vec<u8>> {
        let l = &units[self.u].links[k];
        let src = &self.done[l.unit?];
        let c = self.cong.as_mut()?;
        let g = c.g[k];
        if g == 0 {
            return None;
        }
        let (mw, lw) = src.cycle()?;
        let key = (c.cols.iter().map(|&i| node[i]).collect::<Vec<u8>>(), ph);
        let i = *c.index.get(&key)?;
        let t0 = i + l.next as u64;
        let class = |t0: u64| {
            let first = mw + (t0 % g + g - mw % g) % g;
            (first..mw + lw).step_by(g as usize)
        };
        if i < c.mu {
            return Some(src.values_at(t0, l.col));
        }
        let mut out: Vec<u8> = Vec::new();
        if t0 < mw {
            out.extend(src.values_at(t0, l.col));
        }
        let got = c.cache.entry((k, t0 % g)).or_insert_with(|| {
            let mut seen = [false; 256];
            for t in class(t0) {
                for v in src.values_at(t, l.col) {
                    seen[v as usize] = true;
                }
            }
            (0..=255u8).filter(|&v| seen[v as usize]).collect()
        });
        out.extend(got.iter().copied());
        Some(out)
    }

    /// The state after `s` at call `t`, its situation run where it is not yet known; every
    /// link it reads is folded.
    fn next(
        &mut self,
        runner: &mut Runner,
        f: &mut Followed,
        s: u64,
        t: u64,
    ) -> Result<u64, Refusal> {
        let units = runner.prog.units;
        let (node, fph) = (s as u32, s >> 32);
        let after = state(0, phase(fph + 1, self.fold.0, self.fold.1));
        if let Some(&n) = self.table.get(&s) {
            return Ok(after | n as u64);
        }
        let here = self.nodes.get(node).to_vec();
        let all = self.link_values(units, &here, t);
        let (out, read, class) = runner.step(self.u, &here, &all, None)?;
        runner.ran(class, (self.u, here, all), &out);
        f.runs += 1;
        if (0..read.len()).any(|k| read[k] && !self.is_folded[k]) {
            let how = format!("unit {} reads a link that is not folded", self.u);
            return Err(refuse("determinism", how));
        }
        let n = self.nodes.id(&out);
        self.table.insert(s, n);
        Ok(after | n as u64)
    }
}

/// The combinations of masked values unit `u`'s links read of unit `w`'s node may take: what
/// keying them on value classes would split a situation into, against `w`'s period folded.
fn classes(units: &[UnitSpec], done: &[Done], u: usize, w: usize) -> u64 {
    let mut n: u64 = 1;
    for l in &units[u].links {
        let mut seen = [false; 256];
        if l.unit == Some(w) {
            for &v in &done[w].values[l.col] {
                seen[(v & l.mask) as usize] = true;
            }
        }
        for &(o, e) in &l.over {
            if o == w {
                let at = units[w].cells.len() + 2 * e;
                for v in stored_values(&done[w].nodes, at) {
                    seen[(v & l.mask) as usize] = true;
                }
            }
        }
        let k = seen.iter().filter(|&&b| b).count() as u64;
        n = n.saturating_mul(k.max(1));
    }
    n
}

/// The units a link's value may come from: those that may store it first, and its owner.
fn sources(l: &Link) -> Vec<usize> {
    let mut v: Vec<usize> = l.over.iter().map(|&(w, _)| w).collect();
    v.extend(l.unit);
    v
}

/// The state tables of unit `u` with the upstream units `folded` (each with the orbit it is
/// followed by) folded into its state.
fn tables<'d>(
    prog: &Program,
    done: &'d [Done],
    u: usize,
    folded: &[(usize, (u64, u64))],
) -> Tables<'d> {
    let unit = &prog.units[u];
    let fold = folded.iter().fold((0u64, 1u64), |(m, l), &(_, (mu, lam))| {
        (m.max(mu), lcm(l, lam))
    });
    Tables {
        u,
        done,
        is_folded: unit
            .links
            .iter()
            .map(|l| {
                sources(l)
                    .iter()
                    .all(|w| folded.iter().any(|&(f, _)| f == *w))
            })
            .collect(),
        fold,
        nodes: Interned::new(unit.width()),
        table: FxMap::default(),
        cong: None,
    }
}

/// Situations the last of a race's choices (every open unit folded) may run before another
/// choice that closed first is taken over it.
pub const FOLD_FIRST: u64 = 1 << 16;

/// Of `choices` (sets of upstream units to fold into unit `u`'s state, the rest keyed on
/// their links' values), the first to close when all are closed a state at a time together,
/// with its closure, what its runs touched and the situations every choice ran: folding a
/// unit is exact where it costs no more than its links' values. A choice is not stepped
/// before the situations its fold's phases cost could make it the first to close. The last choice, the exact
/// orbit, is taken where it closes within [`FOLD_FIRST`] situations, and not waited for where
/// its fold alone has as many phases.
fn race<'a, 'd>(
    runner: &Runner<'a>,
    done: &'d [Done],
    u: usize,
    start: &[u8],
    choices: &[Vec<(usize, (u64, u64))>],
) -> Result<(usize, Closing<'d>, Runner<'a>, u64), Refusal> {
    let prog = runner.prog;
    let mut live: Vec<Option<(Closing, Runner)>> = choices
        .iter()
        .map(|c| {
            let f = Followed::default();
            let closing = Closing::new(tables(prog, done, u, c), f, start.to_vec());
            Some((closing, runner.fresh()))
        })
        .collect();
    let all = choices.len() - 1;
    // Every phase of a choice's fold is a state of its own, each run once: it runs at least
    // that many situations before it closes.
    let floors: Vec<u64> = live
        .iter()
        .map(|s| s.as_ref().map_or(0, |(c, _)| c.tab.fold.0 + c.tab.fold.1))
        .collect();
    let floor = floors[all];
    let mut won: Option<(usize, Closing, Runner)> = None;
    let mut last = None;
    let mut lost = 0;
    let spent = |live: &[Option<(Closing, Runner)>], lost: u64, c: &Closing| {
        lost + c.f.runs + live.iter().flatten().map(|(c, _)| c.f.runs).sum::<u64>()
    };
    loop {
        let mut any = false;
        // The choice the fewest situations, at least its floor, may close next steps next, so
        // the first to close is the cheapest; once another has closed, only the last, until
        // it passes FOLD_FIRST.
        let next = live
            .iter()
            .enumerate()
            .filter(|&(k, _)| won.is_none() || k == all)
            .filter_map(|(k, slot)| slot.as_ref().map(|(c, _)| (c.f.runs.max(floors[k]), k)))
            .min();
        let next = next.filter(|&(runs, _)| won.is_none() || runs < FOLD_FIRST);
        if next.is_none() {
            if let Some((k, c, r)) = won {
                let n = spent(&live, lost, &c);
                return Ok((k, c, r, n));
            }
        }
        if let Some((_, k)) = next {
            let slot = &mut live[k];
            let (c, r) = slot.as_mut().expect("a live choice");
            any = true;
            match c.advance(r) {
                Ok(true) => {
                    let (c, r) = slot.take().expect("a live choice");
                    let early = floor < FOLD_FIRST
                        && live[all]
                            .as_ref()
                            .is_some_and(|(c, _)| c.f.runs < FOLD_FIRST);
                    if k == all || !early {
                        if let Some((_, w, _)) = &won {
                            lost += w.f.runs;
                        }
                        let n = spent(&live, lost, &c);
                        return Ok((k, c, r, n));
                    }
                    won = Some((k, c, r));
                }
                Ok(false) => {}
                Err(e) => {
                    lost += c.f.runs;
                    last = Some(e);
                    *slot = None;
                }
            }
        }
        if !any {
            let how = format!("unit {u} closes no way");
            return Err(last.unwrap_or_else(|| refuse("repeat", how)));
        }
    }
}

/// Unit `u` followed or closed, with the values of each column of its nodes.
fn follow(runner: &mut Runner, done: &[Done], u: usize) -> Result<Done, Refusal> {
    let mut got = follow_unit(runner, done, u)?;
    if !got.f.closed {
        got.f.spent += got.f.runs;
    }
    got.f.nodes = got.nodes.count as u64;
    got.values = columns(&got.nodes);
    Ok(got)
}

fn follow_unit(runner: &mut Runner, done: &[Done], u: usize) -> Result<Done, Refusal> {
    let prog = runner.prog;
    let unit = &prog.units[u];
    let mut ups: Vec<usize> = unit.links.iter().flat_map(sources).collect();
    ups.sort_unstable();
    ups.dedup();
    // An upstream unit is exact where every cell read of it is followed.
    let exact: Vec<(usize, (u64, u64))> = ups
        .iter()
        .filter_map(|&w| {
            let over = unit
                .links
                .iter()
                .any(|l| l.over.iter().any(|&(o, _)| o == w));
            if over && done[w].f.closed {
                return None;
            }
            let cols: Vec<usize> = unit
                .links
                .iter()
                .filter(|l| l.unit == Some(w))
                .map(|l| l.col)
                .collect();
            done[w].period(&cols).map(|p| (w, p))
        })
        .collect();
    let len = |p: (u64, u64)| p.0 + p.1;
    let longest = exact.iter().map(|&(_, p)| len(p)).max().unwrap_or(0);
    let (mut sure, mut open) = (Vec::new(), Vec::new());
    for &(w, p) in &exact {
        if len(p).saturating_mul(len(p)) <= longest || p.1 <= classes(prog.units, done, u, w) {
            sure.push((w, p));
        } else {
            open.push((w, p));
        }
    }
    let mut start: Vec<u8> = unit
        .cells
        .iter()
        .map(|&(c, m)| prog.ram[c as usize] & m)
        .collect();
    start.resize(unit.width(), 0);
    let folds = |mask: usize| {
        let mut v = sure.clone();
        v.extend(
            (0..open.len())
                .filter(|i| mask >> i & 1 != 0)
                .map(|i| open[i]),
        );
        v
    };
    let mut chosen = sure.clone();
    let mut raced = 0;
    if let Some(given) = prog.folds {
        let mine = given.get(u).cloned().unwrap_or_default();
        if let Some(w) = mine.iter().find(|w| !exact.iter().any(|(e, _)| e == *w)) {
            let how = format!("unit {u} cannot fold unit {w}: a cell read of it is not followed");
            return Err(refuse("folds", how));
        }
        chosen = exact
            .iter()
            .copied()
            .filter(|(w, _)| mine.contains(w))
            .collect();
    } else if !open.is_empty() {
        let choices: Vec<_> = (0..1usize << open.len()).map(folds).collect();
        let (k, closing, ran, spent) = race(runner, done, u, &start, &choices)?;
        chosen = choices[k].clone();
        raced = spent;
        if closing.tab.is_folded.iter().any(|&b| !b) {
            return close_keyed(runner, done, u, &chosen, start, Some((closing, ran, spent)));
        }
    }
    let mut tab = tables(prog, done, u, &chosen);
    let mut f = Followed {
        folded: chosen.iter().map(|&(w, _)| w).collect(),
        spent: raced,
        ..Followed::default()
    };
    if tab.is_folded.iter().any(|&b| !b) {
        return close_keyed(runner, done, u, &chosen, start, None);
    }
    let start = state(tab.nodes.id(&start), 0);
    let mut path: Vec<u64> = Vec::new();
    let mut on: FxMap<u64, usize> = FxMap::default();
    let mut cur = start;
    loop {
        if let Some(&i) = on.get(&cur) {
            let mut quiet: FxMap<u64, u64> = FxMap::default();
            for w in path.windows(2) {
                quiet.insert(w[0], w[1]);
            }
            quiet.insert(path[path.len() - 1], path[i]);
            f.mu = i as u64;
            f.lam = (path.len() - i) as u64;
            return Ok(Done {
                f,
                nodes: tab.nodes,
                anchors: vec![(0, start)],
                quiet,
                last: Cell::new((u64::MAX, 0)),
                values: Vec::new(),
                proj: None,
                phased: Vec::new(),
                by_phase: OnceCell::new(),
            });
        }
        on.insert(cur, path.len());
        path.push(cur);
        if path.len() as u64 > prog.chain {
            let how = format!("unit {u} does not repeat within {} calls", prog.chain);
            return Err(refuse("repeat", how));
        }
        let t = path.len() as u64 - 1;
        cur = tab.next(runner, &mut f, cur, t)?;
    }
}

/// Unit `u` closed from node `start` with the upstream units `chosen` folded: closed once
/// (`first` where it has been, on its own runner) to find its own phase, then again with each
/// link from a unit with a period of its own keyed on the values its source holds in the
/// node's phase class ([`Cong`]); only the closure kept tells its runs to `runner`.
fn close_keyed<'a, 'd>(
    runner: &mut Runner<'a>,
    done: &'d [Done],
    u: usize,
    chosen: &[(usize, (u64, u64))],
    start: Vec<u8>,
    first: Option<(Closing<'d>, Runner<'a>, u64)>,
) -> Result<Done, Refusal> {
    let prog = runner.prog;
    let (closing, ran, spent) = match first {
        Some(got) => got,
        None => {
            let mut r = runner.fresh();
            let tab = tables(prog, done, u, chosen);
            let mut c = Closing::new(tab, Followed::default(), start.clone());
            while !c.advance(&mut r)? {}
            let n = c.f.runs;
            (c, r, n)
        }
    };
    let mut got = closing.finish(prog);
    let mut spent = spent;
    match congruence(prog, done, u, &got) {
        Some(cong) => {
            let mut tab = tables(prog, done, u, chosen);
            let moduli = (cong.g.iter().zip(&tab.is_folded))
                .map(|(&g, &folded)| if folded { 0 } else { g })
                .collect();
            tab.cong = Some(cong);
            got = close(runner, tab, Followed::default(), start)?;
            got.f.moduli = moduli;
            spent += got.f.runs;
        }
        None => {
            if runner.absorb(ran).is_none() {
                let tab = tables(prog, done, u, chosen);
                got = close(runner, tab, Followed::default(), start)?;
                spent += got.f.runs;
            }
        }
    }
    got.f.folded = chosen.iter().map(|&(w, _)| w).collect();
    got.f.spent = spent;
    Ok(got)
}

/// Unit `tab.u` closed from node `start`: every state reachable with each unfolded link
/// holding any value of its set, each situation run once.
fn close(runner: &mut Runner, tab: Tables, f: Followed, start: Vec<u8>) -> Result<Done, Refusal> {
    let mut c = Closing::new(tab, f, start);
    while !c.advance(runner)? {}
    Ok(c.finish(runner.prog))
}

/// A closure in progress: the states reached and those still to step.
struct Closing<'d> {
    tab: Tables<'d>,
    f: Followed,
    unfolded: Vec<usize>,
    start: u64,
    seen: FxSet<u64>,
    todo: Vec<u64>,
    /// `(state, next)` of every situation run.
    steps: Vec<(u64, u64)>,
}

impl<'d> Closing<'d> {
    fn new(mut tab: Tables<'d>, f: Followed, start: Vec<u8>) -> Self {
        let unfolded = (0..tab.is_folded.len())
            .filter(|&k| !tab.is_folded[k])
            .collect();
        let first = state(tab.nodes.id(&start), 0);
        let mut seen = FxSet::default();
        seen.insert(first);
        Closing {
            tab,
            f,
            unfolded,
            start: first,
            seen,
            todo: vec![first],
            steps: Vec::new(),
        }
    }

    /// Step one state reached; whether every state is.
    fn advance(&mut self, runner: &mut Runner) -> Result<bool, Refusal> {
        let Some(s) = self.todo.pop() else {
            return Ok(true);
        };
        let prog = runner.prog;
        let units = prog.units;
        let (u, tab, unfolded) = (self.tab.u, &mut self.tab, &self.unfolded);
        self.f.steps += 1;
        let (node, ph) = (s as u32, s >> 32);
        let here = tab.nodes.get(node).to_vec();
        let after = phase(ph + 1, tab.fold.0, tab.fold.1);
        let mut base = tab.folded_values(units, &here, ph);
        let sets: Vec<Vec<u8>> = unfolded
            .iter()
            .map(|&k| {
                let v = tab.link_set(units, k, &here, ph);
                if v.is_empty() {
                    vec![0]
                } else {
                    v
                }
            })
            .collect();
        for (i, &k) in unfolded.iter().enumerate() {
            base[k] = sets[i][0];
        }
        let mut reads: Vec<usize> = Vec::new();
        let mut tried: FxSet<Vec<u8>> = FxSet::default();
        'grown: loop {
            let mut at = vec![0usize; reads.len()];
            loop {
                let mut links = base.clone();
                for (j, &i) in reads.iter().enumerate() {
                    links[unfolded[i]] = sets[i][at[j]];
                }
                if tried.insert(links.clone()) {
                    let (out, read, class) = runner.step(u, &here, &links, None)?;
                    runner.ran(class, (u, here.clone(), links), &out);
                    self.f.runs += 1;
                    if self.f.runs > prog.chain {
                        let how = format!("unit {u} has more than {} situations", prog.chain);
                        return Err(refuse("repeat", how));
                    }
                    let next = state(tab.nodes.id(&out), after);
                    self.steps.push((s, next));
                    if self.seen.insert(next) {
                        self.todo.push(next);
                    }
                    let more: Vec<usize> = (0..unfolded.len())
                        .filter(|&i| read[unfolded[i]] && !reads.contains(&i))
                        .collect();
                    if !more.is_empty() {
                        reads.extend(more);
                        continue 'grown;
                    }
                }
                let mut j = 0;
                while j < at.len() {
                    at[j] += 1;
                    if at[j] < sets[reads[j]].len() {
                        break;
                    }
                    at[j] = 0;
                    j += 1;
                }
                if j == at.len() {
                    break 'grown;
                }
            }
        }
        Ok(self.todo.is_empty())
    }

    fn finish(mut self, prog: &Program) -> Done {
        self.f.closed = true;
        let width = prog.units[self.tab.u].cells.len();
        let proj = project(&self.tab, &self.steps, self.start, width);
        let phased = proj
            .as_ref()
            .map(|p| {
                let mut at = vec![Vec::new(); (p.mu + p.lam) as usize];
                for &s in &self.seen {
                    let n = self.tab.nodes.get(s as u32);
                    let key = (p.cols.iter().map(|&c| n[c]).collect::<Vec<u8>>(), s >> 32);
                    if let Some(&i) = p.index.get(&key) {
                        at[i as usize].push(s as u32);
                    }
                }
                for ids in at.iter_mut() {
                    ids.sort_unstable();
                    ids.dedup();
                }
                at
            })
            .unwrap_or_default();
        Done {
            f: self.f,
            nodes: self.tab.nodes,
            anchors: Vec::new(),
            quiet: FxMap::default(),
            last: Cell::new((u64::MAX, 0)),
            values: Vec::new(),
            proj,
            phased,
            by_phase: OnceCell::new(),
        }
    }
}

/// The most columns of the first `width` of a closure's nodes whose next values are, in every
/// one of `steps`, a function of their own values and the folded phase, followed from `start`.
fn project(tab: &Tables, steps: &[(u64, u64)], start: u64, width: usize) -> Option<Proj> {
    let mut cols: Vec<usize> = (0..width).collect();
    let pick = |cols: &[usize], s: u64| -> Vec<u8> {
        let n = tab.nodes.get(s as u32);
        cols.iter().map(|&c| n[c]).collect()
    };
    let map = loop {
        if cols.is_empty() {
            return None;
        }
        let mut map: FxMap<(Vec<u8>, u64), Vec<u8>> = FxMap::default();
        let mut differ = vec![false; cols.len()];
        for &(s, n) in steps {
            let (key, next) = ((pick(&cols, s), s >> 32), pick(&cols, n));
            match map.get(&key) {
                Some(had) => {
                    for (i, d) in differ.iter_mut().enumerate() {
                        *d |= had[i] != next[i];
                    }
                }
                None => {
                    map.insert(key, next);
                }
            }
        }
        if !differ.iter().any(|&d| d) {
            break map;
        }
        cols = cols
            .iter()
            .zip(&differ)
            .filter(|(_, &d)| !d)
            .map(|(&c, _)| c)
            .collect();
    };
    let mut seq: Vec<u8> = Vec::new();
    let mut at: FxMap<(Vec<u8>, u64), u64> = FxMap::default();
    let (mut p, mut ph, mut t) = (pick(&cols, start), start >> 32, 0u64);
    loop {
        if let Some(&i) = at.get(&(p.clone(), ph)) {
            return Some(Proj {
                cols,
                mu: i,
                lam: t - i,
                seq,
                index: at,
            });
        }
        at.insert((p.clone(), ph), t);
        seq.extend_from_slice(&p);
        let next = map.get(&(p, ph))?.clone();
        p = next;
        ph = phase(ph + 1, tab.fold.0, tab.fold.1);
        t += 1;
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
            folds: None,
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
