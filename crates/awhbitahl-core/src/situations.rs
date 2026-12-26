//! Stored entry states of one routine's calls as situations, and an engine that runs a call
//! from any of them with some bytes changed, undoing only what the call wrote.

use crate::slice::Slicer;
use crate::taint::{FxMap, REG};
use crate::ways::Caller;
use crate::Census;
use jennings_core::access::Accesses;
use jennings_core::bus::Bus;
use jennings_core::cpu::Cpu;
use jennings_core::run::{run_to_rts, AddrSet, Trace};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// A whole address space.
pub type Ram = Box<[u8; 0x10000]>;

/// The registers a call is entered with: `X`, `Y` and `P`.
pub type Regs = [u8; 3];

/// `(location, mask, value)`: the location's `mask` bits differ and it holds `value`.
pub type Change = (u32, u8, u8);

/// The bits `(location, bits)` of the entry a branch's way depends on, by location.
pub type Bits = Box<[(u32, u8)]>;

/// The register of `regs` location `loc` is in, and its bit where it is a flag of `P`.
fn place(loc: u32) -> Option<(usize, Option<u8>)> {
    Some(match loc.checked_sub(REG)? {
        1 => (0, None),
        2 => (1, None),
        8 => (2, Some(0)),
        9 => (2, Some(1)),
        10 => (2, Some(2)),
        11 => (2, Some(3)),
        13 => (2, Some(6)),
        14 => (2, Some(7)),
        _ => return None,
    })
}

/// The value of register location `loc` in `regs`; 0 for one a call is not entered with.
fn reg_of(regs: &Regs, loc: u32) -> u8 {
    match place(loc) {
        Some((r, None)) => regs[r],
        Some((r, Some(bit))) => regs[r] >> bit & 1,
        None => 0,
    }
}

/// The accesses of one call in order.
#[derive(Clone, Copy)]
pub struct Call<'a> {
    pub pcs: &'a [u16],
    pub store: &'a [bool],
    pub addr: &'a [u16],
}

impl Call<'_> {
    /// The instruction that last stores `loc` before the call first loads it.
    pub fn writer(&self, loc: u16) -> Option<u16> {
        let mut last = None;
        for (k, _) in self.addr.iter().enumerate().filter(|e| *e.1 == loc) {
            if !self.store[k] {
                break;
            }
            last = Some(self.pcs[k]);
        }
        last
    }

    /// The address the load at `pc` last reads.
    pub fn loaded(&self, pc: u16) -> Option<u16> {
        let k = (0..self.pcs.len()).rev();
        k.filter(|&k| self.pcs[k] == pc && !self.store[k])
            .map(|k| self.addr[k])
            .next()
    }
}

/// Situations: each the entry state of a call, as the bytes in which it differs from `base`
/// and its registers, with the call's accesses and distinct instructions.
pub struct Source {
    id: u64,
    base: Ram,
    delta: Vec<(u16, u8)>,
    delta_ends: Vec<usize>,
    regs: Vec<Regs>,
    pub pcs: Vec<u16>,
    pub store: Vec<bool>,
    pub addr: Vec<u16>,
    pub ends: Vec<usize>,
    ran: Vec<u16>,
    ran_ends: Vec<usize>,
}

fn page(ends: &[usize], k: usize) -> std::ops::Range<usize> {
    k.checked_sub(1).map_or(0, |j| ends[j])..ends[k]
}

impl Source {
    fn over(base: Ram) -> Self {
        static IDS: AtomicU64 = AtomicU64::new(1);
        Source {
            id: IDS.fetch_add(1, Ordering::Relaxed),
            base,
            delta: Vec::new(),
            delta_ends: Vec::new(),
            regs: Vec::new(),
            pcs: Vec::new(),
            store: Vec::new(),
            addr: Vec::new(),
            ends: Vec::new(),
            ran: Vec::new(),
            ran_ends: Vec::new(),
        }
    }

    /// The entry state of each class's first call of `census`, whose calls of `pc` started
    /// from `base`.
    pub fn of_census(base: Ram, census: &Census, pc: u16, max_cycles: u64) -> Self {
        let (mut out, mut ram) = (Source::over(base.clone()), base);
        for class in 0..census.classes() {
            let mut cpu = Cpu::new();
            census.restore(class, &mut cpu, |a, v| {
                ram[a as usize] = v;
                if out.base[a as usize] != v {
                    out.delta.push((a, v));
                }
            });
            out.add(cpu, &mut ram, pc, max_cycles);
        }
        out
    }

    /// The states `entries`, each a memory and its registers, in order.
    pub fn of_entries<'a>(
        entries: impl IntoIterator<Item = (&'a [u8; 0x10000], Regs)>,
        pc: u16,
        max_cycles: u64,
    ) -> Self {
        let mut out: Option<Source> = None;
        for (mem, regs) in entries {
            let mut ram = Box::new(*mem);
            let to = out.get_or_insert_with(|| Source::over(ram.clone()));
            let differ = (0..=0xFFFFu16).filter(|&a| to.base[a as usize] != mem[a as usize]);
            to.delta.extend(differ.map(|a| (a, mem[a as usize])));
            to.add(entered(&regs), &mut ram, pc, max_cycles);
        }
        out.unwrap_or_else(|| Source::over(Box::new([0; 0x10000])))
    }

    /// Close the page of the state whose bytes are the last of `delta`: run its call.
    fn add(&mut self, mut cpu: Cpu, ram: &mut Ram, pc: u16, max_cycles: u64) {
        let from = self.delta_ends.last().copied().unwrap_or(0);
        self.delta[from..].sort_unstable();
        self.delta_ends.push(self.delta.len());
        self.regs.push([cpu.x, cpu.y, cpu.p()]);
        let (mut log, mut trace) = (Accesses::new(&mut **ram, None), Trace::new(false));
        let of = Some(&mut trace);
        run_to_rts(&mut cpu, &mut log, pc, 0, None, max_cycles, of, || false);
        for k in log.log {
            self.pcs.push((k >> 17) as u16);
            self.store.push(k >> 16 & 1 != 0);
            self.addr.push(k as u16);
        }
        self.ends.push(self.pcs.len());
        trace.pc.sort_unstable();
        trace.pc.dedup();
        self.ran.extend(trace.pc);
        self.ran_ends.push(self.ran.len());
    }

    /// The situations held.
    pub fn len(&self) -> usize {
        self.regs.len()
    }

    /// Whether no situation is held.
    pub fn is_empty(&self) -> bool {
        self.regs.is_empty()
    }

    /// The accesses of situation `k`'s call.
    pub fn call(&self, k: usize) -> Call<'_> {
        let at = page(&self.ends, k);
        Call {
            pcs: &self.pcs[at.clone()],
            store: &self.store[at.clone()],
            addr: &self.addr[at],
        }
    }

    /// The distinct instructions of situation `k`'s call, ascending.
    pub fn ran(&self, k: usize) -> &[u16] {
        &self.ran[page(&self.ran_ends, k)]
    }

    fn delta(&self, k: usize) -> &[(u16, u8)] {
        &self.delta[page(&self.delta_ends, k)]
    }

    /// The registers situation `k` is entered with.
    pub fn regs(&self, k: usize) -> Regs {
        self.regs[k]
    }

    /// The memory of situation `k`.
    pub fn memory(&self, k: usize) -> Ram {
        let mut out = self.base.clone();
        self.delta(k).iter().for_each(|&(a, v)| out[a as usize] = v);
        out
    }

    /// The value location `loc` holds in situation `k`.
    pub fn value(&self, k: usize, loc: u32) -> u8 {
        if loc >= REG {
            return reg_of(&self.regs[k], loc);
        }
        let d = self.delta(k);
        match d.binary_search_by_key(&(loc as u16), |e| e.0) {
            Ok(i) => d[i].1,
            Err(_) => self.base[loc as usize],
        }
    }

    /// The situations whose call accesses data at one of `pcs`, or with none given, executes
    /// `branch`, ascending.
    pub fn reaching(&self, pcs: &[u16], branch: u16) -> Vec<u32> {
        let at: AddrSet = pcs.iter().copied().collect();
        let reaches = |k: &u32| match pcs.is_empty() {
            true => self.ran(*k as usize).binary_search(&branch).is_ok(),
            false => self.call(*k as usize).pcs.iter().any(|&q| at.contains(q)),
        };
        (0..self.len() as u32).filter(reaches).collect()
    }
}

/// A CPU as a call is entered on a fresh machine with `regs`.
fn entered(regs: &Regs) -> Cpu {
    let mut cpu = Cpu::new();
    (cpu.x, cpu.y) = (regs[0], regs[1]);
    cpu.set_p(regs[2]);
    cpu
}

/// Memory whose first write of each byte since the last [`Undo::back`] is kept.
struct Undo {
    ram: Ram,
    old: Vec<(u16, u8)>,
    /// Per byte the run it was last written in.
    kept: Vec<u32>,
    run: u32,
}

impl Undo {
    fn back(&mut self) {
        for &(a, v) in &self.old {
            self.ram[a as usize] = v;
        }
        self.old.clear();
        self.run = self.run.checked_add(1).unwrap_or_else(|| {
            self.kept.fill(0);
            1
        });
    }
}

impl Bus for Undo {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        if self.kept[addr as usize] != self.run {
            self.kept[addr as usize] = self.run;
            self.old.push((addr, self.ram[addr as usize]));
        }
        self.ram[addr as usize] = v;
    }
}

/// `inner` with `load` told the address of each data load.
struct Watched<'a, F: FnMut(u16)> {
    inner: &'a mut Undo,
    load: F,
}

impl<F: FnMut(u16)> Bus for Watched<'_, F> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.inner.read(addr)
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        self.inner.write(addr, v);
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        (self.load)(addr);
        self.inner.read(addr)
    }
}

/// Where the calls of an entry may load, per address and instruction.
pub struct Bounds {
    /// Per address, [`Bounds::VOLATILE`] and the other marks.
    pub marks: Vec<u8>,
    /// Per instruction, the one-based set of `reach` its loads keep to, 0 for none.
    pub of: Vec<u32>,
    pub reach: Vec<AddrSet>,
    pub image: Ram,
    /// The bases the song set reads through, per instruction.
    pub bases: FxMap<u16, Vec<u16>>,
}

impl Bounds {
    /// A load of the address is refused whatever loads it.
    pub const VOLATILE: u8 = 1;
    /// A call may store the address.
    pub const STORABLE: u8 = 2;
    /// Every state holds the byte alike and no call stores it.
    pub const CONSTANT: u8 = 4;
    /// The song set loads or stores the address.
    pub const MET: u8 = 8;
    /// The byte is left alone: a load past the song set's may read it at its image value.
    pub const LEFT: u8 = 16;
    /// The operand of the instruction here alone names the byte it accesses.
    pub const NAMED: u8 = 32;

    /// Whether address `a` has one of the marks `m`.
    pub fn is(&self, a: u16, m: u8) -> bool {
        self.marks[a as usize] & m != 0
    }

    fn reaches(&self, pc: u16, a: u16) -> bool {
        match self.of[pc as usize] {
            0 => self.is(a, Bounds::MET),
            k => self.reach[k as usize - 1].contains(a),
        }
    }
}

/// What the loads of a call are found to be, the call taken no further.
#[derive(Debug, PartialEq, Eq)]
pub enum Loads {
    Within,
    Volatile,
    /// Outside, the addresses ascending.
    Outside(Vec<u16>),
}

fn stack(a: u16) -> bool {
    a >> 8 == 1
}

/// Runs calls of one entry from situations.
pub struct Engine {
    pc: u16,
    max_cycles: u64,
    mem: Undo,
    regs: Regs,
    at: Option<(Arc<Source>, usize)>,
    caller: Caller,
    slicer: Option<Slicer>,
    pub variable: Arc<Vec<bool>>,
    /// The calls run with changes made, and those read back from a branch.
    pub ways: u64,
    pub learned: u64,
}

impl Engine {
    /// An engine for calls of `pc`, each of at most `max_cycles`.
    pub fn new(pc: u16, max_cycles: u64) -> Self {
        Engine {
            pc,
            max_cycles,
            mem: Undo {
                ram: Box::new([0; 0x10000]),
                old: Vec::new(),
                kept: vec![0; 0x10000],
                run: 1,
            },
            regs: [0; 3],
            at: None,
            caller: Caller::default(),
            slicer: None,
            variable: Arc::new(vec![false; 0x10000]),
            ways: 0,
            learned: 0,
        }
    }

    /// Take the bytes of mask `variable` as those an entry may vary.
    pub fn vary(&mut self, variable: Vec<bool>) {
        if *self.variable != variable {
            (self.variable, self.slicer) = (Arc::new(variable), None);
        }
    }

    /// Hold situation `k` of `source`.
    pub fn enter(&mut self, source: &Arc<Source>, k: usize) {
        match &self.at {
            Some((s, j)) if s.id == source.id => {
                if *j == k {
                    return;
                }
                for &(a, _) in s.delta(*j) {
                    self.mem.ram[a as usize] = s.base[a as usize];
                }
            }
            _ => self.mem.ram.copy_from_slice(&source.base[..]),
        }
        for &(a, v) in source.delta(k) {
            self.mem.ram[a as usize] = v;
        }
        (self.regs, self.at) = (source.regs[k], Some((source.clone(), k)));
    }

    /// The value location `loc` holds in the situation held.
    pub fn value(&self, loc: u32) -> u8 {
        match loc < REG {
            true => self.mem.ram[loc as usize],
            false => reg_of(&self.regs, loc),
        }
    }

    /// Make `changes` in the situation held: the CPU its call is entered with.
    fn change(&mut self, changes: &[Change]) -> Cpu {
        let mut regs = self.regs;
        for &(loc, _, v) in changes {
            match place(loc) {
                Some((r, None)) => regs[r] = v,
                Some((r, Some(bit))) => regs[r] = regs[r] & !(1 << bit) | v << bit,
                None if loc < REG => self.mem.write(loc as u16, v),
                None => {}
            }
        }
        entered(&regs)
    }

    /// The accesses, in order, of the call of the situation held with `changes` made.
    fn logged(&mut self, changes: &[Change]) -> Vec<u64> {
        let mut cpu = self.change(changes);
        let mut log = Accesses::new(&mut self.mem, None);
        let (pc, most) = (self.pc, self.max_cycles);
        run_to_rts(&mut cpu, &mut log, pc, 0, None, most, None, || false);
        let log = log.log;
        self.mem.back();
        log
    }

    /// What the loads off the stack page of the call of the situation held with `changes`
    /// made are by `bounds`: of a volatile address; else within them where each reads a byte
    /// the call stored before, one it may store, one constant and not changed that its
    /// operand names, or one its instruction reaches.
    pub fn loads(&mut self, changes: &[Change], bounds: &Bounds) -> Loads {
        let changed = |a: u16| changes.iter().any(|c| c.0 == a as u32);
        let (mut stored, mut bad) = (AddrSet::default(), Vec::new());
        for k in self.logged(changes) {
            let (pc, store, a) = ((k >> 17) as u16, k >> 16 & 1 != 0, k as u16);
            if store {
                stored.insert(a);
            } else if !stack(a) {
                if bounds.is(a, Bounds::VOLATILE) {
                    return Loads::Volatile;
                }
                let named = bounds.is(a, Bounds::CONSTANT) && bounds.is(pc, Bounds::NAMED);
                let free = bounds.is(a, Bounds::STORABLE) || named && !changed(a);
                if !free && !stored.contains(a) && !bounds.reaches(pc, a) {
                    bad.push(a);
                }
            }
        }
        bad.sort_unstable();
        bad.dedup();
        match bad.is_empty() {
            true => Loads::Within,
            false => Loads::Outside(bad),
        }
    }

    /// Whether each load the call of the situation held with `changes` made takes of a byte of
    /// `bad` (ascending) goes through a base `bounds` has its instruction read through.
    pub fn based(&mut self, changes: &[Change], bad: &[u16], bounds: &Bounds) -> bool {
        let mut cpu = self.change(changes);
        let mut log = Accesses::with_bases(&mut self.mem, None);
        let (pc, most) = (self.pc, self.max_cycles);
        run_to_rts(&mut cpu, &mut log, pc, 0, None, most, None, || false);
        let (log, bases) = (log.log, log.bases);
        self.mem.back();
        let through = |(k, base): (&u64, &u16)| {
            let of = bounds.bases.get(&((k >> 17) as u16));
            let load = k >> 16 & 1 == 0 && bad.binary_search(&(*k as u16)).is_ok();
            !load || of.is_some_and(|b| b.contains(base))
        };
        log.iter().zip(&bases).all(through)
    }

    /// Whether the call of the situation held with `changes` made takes `side`, returns, and
    /// each of its loads at `pcs` reads where `bounds` has the instruction reach; the call is
    /// run no further than the first that does not.
    pub fn lands(
        &mut self,
        changes: &[Change],
        side: (u16, u16),
        pcs: &[u16],
        bounds: &Bounds,
    ) -> bool {
        self.ways += 1;
        let mut cpu = self.change(changes);
        let (at, astray) = (Cell::new(0), Cell::new(false));
        let (mut from, mut taken) = (false, false);
        let visit = |pc: u16| {
            taken |= from && pc == side.1;
            from = pc == side.0;
            at.set(pc);
        };
        let mut bus = Watched {
            inner: &mut self.mem,
            load: |a| {
                let pc = at.get();
                if pcs.contains(&pc) && (bounds.of[pc as usize] == 0 || !bounds.reaches(pc, a)) {
                    astray.set(true);
                }
            },
        };
        let (pc, most) = (self.pc, self.max_cycles);
        self.caller
            .call(&mut cpu, &mut bus, pc, 0, most, visit, || astray.get());
        self.mem.back();
        taken && cpu.pc == 2 && !astray.get()
    }

    /// The address the instruction at `site` next loads its data from after first loading `a`,
    /// in the call of the situation held with `changes` made; `indirect`: its first two loads
    /// are its pointer's. The call is run no further than shows it.
    pub fn after(&mut self, changes: &[Change], site: u16, a: u16, indirect: bool) -> Option<u16> {
        self.ways += 1;
        let mut cpu = self.change(changes);
        // The instructions run, the loads of the one running, and per data load of `site` from
        // the first of `a` on the instruction it is of.
        let (ran, loads) = (Cell::new(0u64), Cell::new(0));
        let (at, seen) = (Cell::new(0), Cell::new(false));
        let (next, mut reads) = (Cell::new(None), Vec::new());
        let visit = |pc: u16| {
            ran.set(ran.get() + 1);
            at.set(pc);
            loads.set(0);
        };
        let mut bus = Watched {
            inner: &mut self.mem,
            load: |b| {
                loads.set(loads.get() + 1);
                if at.get() != site || indirect && loads.get() != 3 {
                    return;
                }
                reads.push((ran.get(), b));
                if seen.get() {
                    next.set(next.get().or(Some(b)));
                }
                seen.set(seen.get() || b == a);
            },
        };
        let (pc, most) = (self.pc, self.max_cycles);
        self.caller
            .call(&mut cpu, &mut bus, pc, 0, most, visit, || {
                next.get().is_some()
            });
        self.mem.back();
        let again = |(from, to): (u64, u64)| {
            let mut round = reads.iter().filter(|r| from < r.0 && r.0 <= to);
            round.next().filter(|_| seen.get()).map(|r| r.1)
        };
        next.get().or_else(|| self.caller.period.and_then(again))
    }

    /// Whether the call of the situation held with `changes` made goes from `side.0` to
    /// `side.1`, and whether it returns.
    pub fn way(&mut self, changes: &[Change], side: (u16, u16)) -> (bool, bool) {
        self.ways += 1;
        let mut cpu = self.change(changes);
        let (mut from, mut taken) = (false, false);
        let visit = |pc: u16| {
            taken |= from && pc == side.1;
            from = pc == side.0;
        };
        let (pc, most) = (self.pc, self.max_cycles);
        self.caller
            .call(&mut cpu, &mut self.mem, pc, 0, most, visit, || false);
        self.mem.back();
        (taken, cpu.pc == 2)
    }

    /// The entry bits the way from `branch` depends on, by data and address, in the call of
    /// situation `k` of `source` ([`Slicer::bits`]). Only the variable bytes among those the
    /// call reads and fetches ([`reads`]) bear on it.
    pub fn bits(&mut self, source: &Arc<Source>, k: usize, branch: u16) -> Bits {
        self.enter(source, k);
        self.learned += 1;
        let variable = &self.variable;
        let slicer = self.slicer.get_or_insert_with(|| Slicer::new(variable));
        let (mut cpu, pc, most) = (entered(&self.regs), self.pc, self.max_cycles);
        let bits = slicer.bits(&mut cpu, &mut self.mem, pc, most, branch);
        self.mem.back();
        bits.into()
    }
}

/// The addresses situation `k`'s call accesses and those of its instructions' bytes.
pub fn reads(source: &Source, k: usize) -> impl Iterator<Item = u16> + '_ {
    let code = source.ran(k).iter();
    let code = code.flat_map(|&q| (0..3).map(move |i| q.wrapping_add(i)));
    source.call(k).addr.iter().copied().chain(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `$1000 LDX $20 ; LDA $30,X ; BNE $100A ; INC $40 ; JMP $1007 ; $100A STA $41 ; RTS`:
    /// a zero read hangs, counting `$40` up.
    const CODE: &[u8] = &[
        0xA6, 0x20, 0xB5, 0x30, 0xD0, 0x05, 0xE6, 0x40, 0x4C, 0x06, 0x10, 0x85, 0x41, 0x60,
    ];

    fn entry(index: u8) -> Ram {
        let mut ram: Ram = Box::new([0; 0x10000]);
        ram[0x1000..0x1000 + CODE.len()].copy_from_slice(CODE);
        (ram[0x20], ram[0x30], ram[0x31], ram[0x32]) = (index, 5, 6, 7);
        ram
    }

    fn source() -> Arc<Source> {
        let rams = [entry(0), entry(1), entry(2)];
        let of = rams.iter().map(|r| (&**r, [3, 4, 0x30]));
        Arc::new(Source::of_entries(of, 0x1000, 1000))
    }

    #[test]
    fn a_situation_is_the_state_given_and_its_call_s_accesses() {
        let s = source();
        assert_eq!((s.len(), s.regs(1)), (3, [3, 4, 0x30]));
        assert!((0..3).all(|k| s.memory(k)[..] == entry(k as u8)[..]));
        assert_eq!((s.value(2, 0x20), s.value(2, REG + 2)), (2, 4));
        assert_eq!(s.call(1).addr[..3], [0x20, 0x31, 0x41]);
        assert_eq!(
            (s.call(2).loaded(0x1002), s.call(2).writer(0x41)),
            (Some(0x32), Some(0x100B))
        );
        assert_eq!(s.call(2).writer(0x20), None);
        assert_eq!(s.reaching(&[0x100B], 0), [0, 1, 2]);
        assert!(s.reaching(&[], 0x1006).is_empty());
    }

    #[test]
    fn a_way_leaves_no_trace_of_its_call_or_changes() {
        let (s, mut e) = (source(), Engine::new(0x1000, 1000));
        for k in [0, 2, 1, 0] {
            e.enter(&s, k);
            assert_eq!(e.way(&[], (0x1004, 0x100B)), (true, true));
            let hang = [(0x30 + k as u32, 0xFF, 0)];
            assert_eq!(e.way(&hang, (0x1004, 0x1006)), (true, false));
            assert_eq!(
                e.way(&[(REG + 1, 0xFF, 9)], (0x1004, 0x1006)),
                (false, true)
            );
            assert!(e.mem.ram[..] == entry(k as u8)[..]);
        }
    }

    #[test]
    fn a_branch_depends_on_the_variable_bytes_that_reach_it() {
        let (s, mut e) = (source(), Engine::new(0x1000, 1000));
        let vary = |at: &[usize]| {
            let mut m = vec![false; 0x10000];
            at.iter().for_each(|&a| m[a] = true);
            m
        };
        e.vary(vary(&[0x31]));
        assert_eq!(e.bits(&s, 1, 0x1004)[..], [(0x31, 0xFF)]);
        assert!(e.bits(&s, 0, 0x1004).is_empty());
        e.vary(vary(&[0x31, 0x99]));
        assert_eq!(e.bits(&s, 1, 0x1004).len(), 1);
        e.vary(vary(&[0x20, 0x31]));
        assert_eq!(e.bits(&s, 1, 0x1004)[..], [(0x20, 0xFF), (0x31, 0xFF)]);
        assert_eq!((e.bits(&s, 1, 0x1000).len(), e.learned), (0, 5));
    }

    #[test]
    fn a_call_s_loads_are_held_to_the_bounds() {
        let (s, mut e) = (source(), Engine::new(0x1000, 1000));
        e.enter(&s, 0);
        let bounds = |marks: &[(usize, u8)], reach: &[u16]| {
            let mut b = Bounds {
                marks: vec![0; 0x10000],
                of: vec![0; 0x10000],
                reach: vec![reach.iter().copied().collect()],
                image: entry(0),
                bases: FxMap::default(),
            };
            marks.iter().for_each(|&(a, m)| b.marks[a] |= m);
            b.of[0x1002] = 1;
            b
        };
        let index = [(0x20, 0xFF, 1)];
        let met = (0x20, Bounds::MET);
        let b = bounds(&[met], &[0x30]);
        assert_eq!(e.loads(&[], &b), Loads::Within);
        assert_eq!(e.loads(&index, &b), Loads::Outside(vec![0x31]));
        let side = (0x1004, 0x100B);
        assert!(e.lands(&[], side, &[0x1002], &b));
        assert!(!e.lands(&index, side, &[0x1002], &b));
        assert!(e.lands(&index, side, &[], &b));
        assert!(!e.lands(&[], side, &[0x1000], &b));
        assert!(!e.lands(&[(0x30, 0xFF, 0)], side, &[], &b));
        let b = bounds(&[met, (0x31, Bounds::VOLATILE)], &[0x31]);
        assert_eq!(e.loads(&index, &b), Loads::Volatile);
        let b = bounds(&[met, (0x31, Bounds::STORABLE)], &[]);
        assert_eq!(e.loads(&index, &b), Loads::Within);
        let named = [(0x20, Bounds::CONSTANT), (0x1000, Bounds::NAMED)];
        let b = bounds(&named, &[0x30, 0x31]);
        assert_eq!(e.loads(&[], &b), Loads::Within);
        assert_eq!(e.loads(&index, &b), Loads::Outside(vec![0x20]));
    }

    #[test]
    fn a_load_is_through_the_base_its_instruction_reads_through() {
        let (s, mut e) = (source(), Engine::new(0x1000, 1000));
        e.enter(&s, 0);
        let mut b = Bounds {
            marks: vec![0; 0x10000],
            of: vec![0; 0x10000],
            reach: Vec::new(),
            image: entry(0),
            bases: [(0x1002, vec![0x20, 0x30])].into_iter().collect(),
        };
        let index = [(0x20, 0xFF, 1)];
        assert!(e.based(&index, &[0x31], &b) && e.based(&[], &[0x31], &b));
        assert!(!e.based(&index, &[0x20], &b));
        b.bases = [(0x1002, vec![0x2F])].into_iter().collect();
        assert!(!e.based(&index, &[0x31], &b) && e.based(&index, &[], &b));
        assert!(e.mem.ram[..] == entry(0)[..]);
    }
}
