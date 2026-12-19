//! The segment runner of the planned observation: `run_segment` runs a segment to the call's
//! return, its cycle limit or the next cut under a `Watcher` of what it reads before writing,
//! writes, accesses and edges; [`Noted`] holds the fetches and slots the runs note, and a
//! [`Refusal`] says why a run breaks its plan (`docs/planned.md`).

use crate::facts::{Opcodes, Placed, Slots};
use crate::flow::{Kind, FLOW};
use crate::taint::{Fx, REG};
use jennings_core::access::access_key;
use jennings_core::bus::Bus;
use jennings_core::cpu::Cpu;
use jennings_core::run::{returned, AddrSet, Stop};

const LOCS: usize = REG as usize + 16;
const SP: u16 = 1 << 3;
const FLAGS: u16 = 0x6F00;
/// The registers a segment's start sets: A, X, Y, SP and the flags but B.
pub(crate) const START_REGS: u32 = 0x6F0F;

/// The registers (bit `r` for `PcodeVM` register `r`) opcode `op` reads and those it writes.
pub(crate) fn reg_use(op: u8) -> (u16, u16) {
    let f = &FLOW[op as usize];
    let ins = f.outs.iter().map(|o| o.1);
    let all = ins
        .chain(f.load_addr.iter().copied())
        .chain(f.store_addr.iter().copied());
    let reads = all.fold(0, |m, v| m | v) as u16;
    let writes = f.outs.iter().filter(|o| o.0 < 16).map(|o| 1u16 << o.0);
    let writes = writes.fold(0, |m, v| m | v);
    match f.kind {
        Kind::Jsr | Kind::Rts => (reads | SP, writes | SP),
        Kind::Rti => (reads | SP, writes | SP | FLAGS),
        Kind::Brk => (reads | SP | FLAGS, writes | SP | 1 << 10),
        _ => (reads, writes),
    }
}

/// The registers by `PcodeVM` index.
#[inline(always)]
pub(crate) fn regs(cpu: &Cpu) -> [u8; 16] {
    [
        cpu.a, cpu.x, cpu.y, cpu.sp, 0, 0, 0, 0, cpu.c, cpu.z, cpu.i, cpu.d, cpu.b, cpu.v, cpu.n, 0,
    ]
}

/// Set the registers of `mask` (bit `r` for index `r`, B never) from `to` and leave the rest.
#[inline(always)]
pub(crate) fn set_regs(cpu: &mut Cpu, mask: u32, to: [u8; 16]) {
    let pick = |r: usize, now: u8| if mask >> r & 1 != 0 { to[r] } else { now };
    cpu.a = pick(0, cpu.a);
    cpu.x = pick(1, cpu.x);
    cpu.y = pick(2, cpu.y);
    cpu.sp = pick(3, cpu.sp);
    cpu.c = pick(8, cpu.c);
    cpu.z = pick(9, cpu.z);
    cpu.i = pick(10, cpu.i);
    cpu.d = pick(11, cpu.d);
    cpu.v = pick(13, cpu.v);
    cpu.n = pick(14, cpu.n);
}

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
