//! The entry bits that where one branch goes in a call depends on, by data and address: what a
//! [`crate::taint::Learn`] with bits and no control dependences finds for that branch, of one
//! call and that branch alone.
//!
//! Each instruction makes output bits depend on input bits by [`crate::flow`]'s rules, and what
//! a value depends on through several is their composition. So the call is run once, noting
//! which bits of each location depend on any entry bit (a rule whose gate depends on none
//! holds for the gate's value alone), then read backwards from the branch, noting which bits of
//! each location it depends on there.

use crate::flow::{Kind, FLOW};
use crate::taint::{observed_call, reg_value, Observer, LOAD, PC_OUT, READ, REG, STACK_LOAD};
use crate::taint::{STACK_STORE, STATE_REGS, STORE, STORE0};
use cloudchaymber_sem::{BitRule, NO_GATE, OR_GATE};
use jennings_core::bus::Bus;
use jennings_core::cpu::Cpu;
use std::sync::LazyLock;

const LOCS: usize = REG as usize + 16;
const O1: u8 = 16;
const O2: u8 = 17;
const LOAD0: u8 = 20;
const SP: u32 = REG + 3;
const FLAGS: [u32; 6] = [8, 9, 10, 11, 13, 14];
const BYTES: u64 = 0x0101_0101_0101_0101;
const DIAGONAL: u64 = 0x8040_2010_0804_0201;
/// The most outputs of an instruction.
const OUTS: usize = 16;

/// The bits `i` whose row `i` of `rows` names a bit of `live`.
#[inline(always)]
fn reached(rows: u64, live: u8) -> u8 {
    let x = rows & (live as u64).wrapping_mul(BYTES);
    let low = !(BYTES << 7);
    let some = (((x & low) + low) | x) & (BYTES << 7);
    ((some >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

/// The bits the rows of `rows` in `wanted` name.
#[inline(always)]
fn asked(rows: u64, wanted: u8) -> u8 {
    let picked = (wanted as u64).wrapping_mul(BYTES) & DIAGONAL;
    let low = !(BYTES << 7);
    let some = (((picked & low) + low) | picked) & (BYTES << 7);
    let mut x = rows & (some >> 7).wrapping_mul(0xFF);
    x |= x >> 32;
    x |= x >> 16;
    x |= x >> 8;
    x as u8
}

/// An output of an opcode: the bit rules it has, by their place in the opcode's, and the
/// symbols each of whose bits decides every bit of it.
struct Out {
    dst: u8,
    rules: Vec<(u32, BitRule)>,
    whole: Vec<u8>,
}

static OUTPUTS: LazyLock<Vec<Vec<Out>>> = LazyLock::new(|| {
    let symbols = |mask: u32| (0..32u8).filter(|b| mask >> b & 1 != 0).collect();
    let op = |f: &crate::flow::Flow| {
        let out = |&(dst, mask): &(u8, u32)| {
            let by_value = f.vals.iter().find(|v| v.0 == dst).map_or(0, |v| v.1);
            let rules = (0u32..).zip(f.bits.iter().copied());
            Out {
                dst,
                rules: rules.filter(|r| r.1.dst == dst).collect(),
                whole: symbols(mask & !by_value),
            }
        };
        f.outs.iter().map(out).collect()
    };
    FLOW.iter().map(op).collect()
});

/// An instruction run: the locations it accessed in order of their kind, the values its gates
/// may take and which of them depend on no entry bit.
#[derive(Clone, Default)]
struct Step {
    pc: u16,
    op: u8,
    counts: [u8; 4],
    cells: [[u16; 3]; 4],
    loaded: [u8; 3],
    operands: [u8; 2],
    regs: [u8; 4],
    p: u8,
    fixed: u64,
}

const LOADS: usize = 0;
const STORES: usize = 1;
const READS: usize = 2;
const WRITES: usize = 3;

impl Step {
    /// The location of symbol `sym` as the instruction starts.
    #[inline(always)]
    fn loc(&self, sym: u8) -> u32 {
        match sym {
            0..=15 => REG + sym as u32,
            O1 => self.pc.wrapping_add(1) as u32,
            O2 => self.pc.wrapping_add(2) as u32,
            l => self.cells[LOADS][(l - LOAD0) as usize] as u32,
        }
    }

    fn value(&self, sym: u8) -> u8 {
        match sym {
            0..=3 => self.regs[sym as usize],
            4..=15 => self.p >> (sym - 8) & 1,
            O1 => self.operands[0],
            O2 => self.operands[1],
            l => self.loaded[(l - LOAD0) as usize],
        }
    }

    fn rows(&self, k: u32, r: &BitRule) -> u64 {
        match self.fixed >> k & 1 != 0 {
            true => r.gated(self.value(r.gate & !OR_GATE)),
            false => r.rows,
        }
    }

    fn of(&self, kind: usize) -> &[u16] {
        &self.cells[kind][..self.counts[kind].min(3) as usize]
    }

    /// Each output in the order it is set, `out` told its location, or None for where control
    /// goes, and given what tells of each input: its location and the rows it reaches the
    /// output by, or None where each bit of it decides every bit.
    #[inline(always)]
    fn outputs(&self, mut out: impl FnMut(Option<u32>, &dyn Fn(&mut dyn FnMut(u32, Option<u64>)))) {
        let (kind, code) = (FLOW[self.op as usize].kind, self.pc as u32);
        let mut control: Option<&Out> = None;
        for o in &OUTPUTS[self.op as usize] {
            let loc = match o.dst {
                PC_OUT => {
                    control = Some(o);
                    continue;
                }
                d if d < STORE0 => REG + d as u32,
                d => self.cells[STORES][(d - STORE0) as usize] as u32,
            };
            out(Some(loc), &|tell| {
                self.inputs(o, tell);
                tell(code, None);
            });
        }
        out(None, &|tell| {
            if let Some(o) = control {
                self.inputs(o, tell);
            }
            tell(code, None);
            if matches!(kind, Kind::Branch | Kind::Jmp | Kind::Jsr | Kind::JmpInd) {
                tell(self.loc(O1), None);
            }
            if matches!(kind, Kind::Jmp | Kind::Jsr | Kind::JmpInd) {
                tell(self.loc(O2), None);
            }
            let targets = self.of(READS).iter().skip((kind == Kind::Rti) as usize);
            targets.for_each(|&a| tell(a as u32, None));
        });
        if matches!(kind, Kind::Jsr | Kind::Rts | Kind::Rti | Kind::Brk) {
            out(Some(SP), &|tell| {
                tell(SP, None);
                tell(code, None);
            });
        }
        if kind == Kind::Rti {
            for r in FLAGS {
                out(Some(REG + r), &|tell| {
                    self.of(READS)[..1]
                        .iter()
                        .for_each(|&a| tell(a as u32, None));
                    tell(code, None);
                });
            }
        }
        for (k, &a) in self.of(WRITES).iter().enumerate() {
            out(Some(a as u32), &|tell| {
                if kind == Kind::Brk && k == 2 {
                    FLAGS.iter().for_each(|r| tell(REG + r, None));
                }
                tell(code, None);
            });
        }
        if kind == Kind::Brk {
            out(Some(REG + 10), &|tell| tell(code, None));
        }
    }

    #[inline(always)]
    fn inputs(&self, o: &Out, tell: &mut dyn FnMut(u32, Option<u64>)) {
        for (k, r) in &o.rules {
            tell(self.loc(r.src), Some(self.rows(*k, r)));
        }
        o.whole.iter().for_each(|&s| tell(self.loc(s), None));
    }
}

/// Finds what branches depend on, call after call, its buffers kept.
pub struct Slicer {
    /// Per location, whether an entry may vary it.
    varies: Vec<bool>,
    /// Per location, its bits now depending on some entry bit.
    live: Vec<u8>,
    changed: Vec<u32>,
    steps: Vec<Step>,
    at: Step,
    active: bool,
    wanted: Vec<u8>,
}

impl Slicer {
    /// A slicer of calls whose entry may vary the bytes of mask `varies`, the stack and the
    /// registers that carry state.
    pub fn new(varies: &[bool]) -> Self {
        let mut all = varies.to_vec();
        all[0x100..0x200].fill(true);
        all.extend((0..16).map(|r| STATE_REGS >> r & 1 != 0));
        Slicer {
            live: all.iter().map(|&v| if v { 0xFF } else { 0 }).collect(),
            varies: all,
            changed: Vec::new(),
            steps: Vec::new(),
            at: Step::default(),
            active: false,
            wanted: vec![0; LOCS],
        }
    }

    /// The bits `(location, bits)`, by location, of the entry that where the instruction at
    /// `branch` goes depends on, in one call of `pc` as [`jennings_core::run_to_rts`] runs it.
    pub fn bits<B: Bus>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut B,
        pc: u16,
        max_cycles: u64,
        branch: u16,
    ) -> Vec<(u32, u8)> {
        observed_call(cpu, bus, self, pc, 0, max_cycles, None, &mut || false);
        self.close();
        for l in self.changed.drain(..) {
            self.live[l as usize] = if self.varies[l as usize] { 0xFF } else { 0 };
        }
        let mut touched = Vec::new();
        for s in std::mem::take(&mut self.steps).iter().rev() {
            self.back(s, branch, &mut touched);
        }
        touched.sort_unstable();
        touched.dedup();
        let mut out = Vec::new();
        for l in touched {
            let bits = std::mem::take(&mut self.wanted[l as usize]);
            if bits != 0 && self.varies[l as usize] {
                out.push((l, bits));
            }
        }
        out
    }

    /// Finish the instruction begun: its gates, then its outputs' bits.
    fn close(&mut self) {
        if !std::mem::take(&mut self.active) {
            return;
        }
        let (at, live) = (&mut self.at, &self.live);
        for (k, r) in FLOW[at.op as usize].bits.iter().enumerate() {
            let fixed = r.gate != NO_GATE && live[at.loc(r.gate & !OR_GATE) as usize] == 0;
            at.fixed |= (fixed as u64) << k;
        }
        let (mut set, mut n) = ([(0u32, 0u8); OUTS], 0);
        at.outputs(|loc, inputs| {
            let Some(loc) = loc else { return };
            let mut bits = 0;
            inputs(&mut |src, rows| {
                let l = live[src as usize];
                bits |= match rows {
                    Some(rows) => reached(rows, l),
                    None => (l != 0) as u8 * 0xFF,
                };
            });
            set[n] = (loc, bits);
            n += 1;
        });
        for &(loc, bits) in &set[..n] {
            self.live[loc as usize] = bits;
            self.changed.push(loc);
        }
        self.steps.push(std::mem::take(&mut self.at));
    }

    /// Go back over `s`: what its outputs were wanted for is wanted of its inputs.
    fn back(&mut self, s: &Step, branch: u16, touched: &mut Vec<u32>) {
        let (mut wants, mut n) = ([0u8; OUTS + 1], 0);
        let mut locs = [None; OUTS + 1];
        s.outputs(|loc, _| {
            locs[n] = loc;
            n += 1;
        });
        for k in (0..n).rev() {
            wants[k] = match locs[k] {
                Some(l) => std::mem::take(&mut self.wanted[l as usize]),
                None => (s.pc == branch) as u8 * 0xFF,
            };
        }
        if wants[..n].iter().all(|&w| w == 0) {
            return;
        }
        let (mut k, wanted) = (0, &mut self.wanted);
        s.outputs(|_, inputs| {
            let want = wants[k];
            k += 1;
            if want == 0 {
                return;
            }
            inputs(&mut |src, rows| {
                let bits = rows.map_or(0xFF, |r| asked(r, want));
                if bits != 0 {
                    if wanted[src as usize] == 0 {
                        touched.push(src);
                    }
                    wanted[src as usize] |= bits;
                }
            });
        });
    }
}

impl Observer for Slicer {
    #[inline(always)]
    fn active(&self) -> bool {
        self.active
    }

    #[inline(always)]
    fn note(&mut self, kind: u8, addr: u16, _c: i32) {
        let k = match kind {
            LOAD | STACK_LOAD => LOADS,
            STORE | STACK_STORE => STORES,
            READ => READS,
            _ => WRITES,
        };
        let n = &mut self.at.counts[k];
        self.at.cells[k][(*n).min(2) as usize] = addr;
        *n += 1;
    }

    const VALUES: bool = true;

    #[inline(always)]
    fn value(&mut self, v: u8) {
        let n = self.at.counts[LOADS];
        if n > 0 {
            self.at.loaded[(n - 1).min(2) as usize] = v;
        }
    }

    #[inline(always)]
    fn entered(&mut self, cpu: &Cpu, operands: [u8; 2]) {
        self.at.operands = operands;
        self.at.regs = [cpu.a, cpu.x, cpu.y, cpu.sp];
        self.at.p = (8..15).fold(0, |p, r| p | reg_value(cpu, r) << (r - 8));
    }

    #[inline(always)]
    fn start(&mut self, pc: u16, op: u8) {
        self.close();
        (self.at.pc, self.at.op, self.active) = (pc, op, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_read_forward_and_back_as_their_bits_say() {
        let mut rows = 0x0123_4567_89AB_CDEFu64;
        for _ in 0..200 {
            rows = rows.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1) & rows.rotate_left(21);
            for bits in 0..=255u8 {
                let row = |i: u32| (rows >> (8 * i)) as u8;
                let on = (0..8).filter(|&i| row(i) & bits != 0);
                assert_eq!(reached(rows, bits), on.fold(0, |a, i| a | 1 << i));
                let named = (0..8).filter(|&i| bits >> i & 1 != 0);
                assert_eq!(asked(rows, bits), named.fold(0, |a, i| a | row(i)));
            }
            rows ^= 0x9E37_79B9_7F4A_7C15;
        }
    }

    #[test]
    fn an_instruction_has_no_more_accesses_gates_or_outputs_than_a_step_holds() {
        for f in FLOW.iter() {
            assert!(f.load_addr.len() <= 3 && f.store_addr.len() <= 3 && f.bits.len() <= 64);
            let more = match f.kind {
                Kind::Rti => 1 + FLAGS.len(),
                Kind::Brk => 1 + 3 + 1,
                Kind::Jsr => 1 + 2,
                _ => 2,
            };
            assert!(f.outs.len() + more <= OUTS);
        }
    }
}
