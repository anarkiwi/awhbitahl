//! One call told instruction by instruction, a call that never returns ended where its state
//! repeats, and its control edges.

use crate::orbit::Keys;
use jennings_core::bus::Bus;
use jennings_core::cpu::Cpu;
use jennings_core::run::{returned, Stop};

/// The bytes written since a checkpoint, what they held at it and how many differ from that.
struct Marks {
    base: Box<[u8; 0x10000]>,
    marked: Box<[bool; 0x10000]>,
    touched: Vec<u16>,
    differ: usize,
}

/// `inner` with its writes kept in `marks`.
struct Journal<'a, B: Bus> {
    inner: &'a mut B,
    marks: &'a mut Marks,
}

impl Marks {
    fn reset(&mut self) {
        for a in self.touched.drain(..) {
            self.marked[a as usize] = false;
        }
        self.differ = 0;
    }
}

impl<B: Bus> Journal<'_, B> {
    #[inline(always)]
    fn before(&mut self, addr: u16) -> u8 {
        let old = self.inner.peek(addr);
        let (a, m) = (addr as usize, &mut *self.marks);
        if !m.marked[a] {
            m.marked[a] = true;
            m.base[a] = old;
            m.touched.push(addr);
        }
        old
    }

    #[inline(always)]
    fn after(&mut self, addr: u16, old: u8) {
        let (new, m) = (self.inner.peek(addr), &mut *self.marks);
        let base = m.base[addr as usize];
        m.differ = m.differ + (new != base) as usize - (old != base) as usize;
    }
}

impl<B: Bus> Bus for Journal<'_, B> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.inner.read(addr)
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        let old = self.before(addr);
        self.inner.write(addr, v);
        self.after(addr, old);
    }

    #[inline(always)]
    fn fetch(&mut self, addr: u16) -> u8 {
        self.inner.fetch(addr)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.inner.load(addr)
    }

    #[inline(always)]
    fn store(&mut self, addr: u16, v: u8) {
        let old = self.before(addr);
        self.inner.store(addr, v);
        self.after(addr, old);
    }

    #[inline(always)]
    fn stack_read(&mut self, addr: u16) -> u8 {
        self.inner.stack_read(addr)
    }

    #[inline(always)]
    fn stack_write(&mut self, addr: u16, v: u8) {
        let old = self.before(addr);
        self.inner.stack_write(addr, v);
        self.after(addr, old);
    }

    #[inline(always)]
    fn peek(&mut self, addr: u16) -> u8 {
        self.inner.peek(addr)
    }

    #[inline(always)]
    fn poke(&mut self, addr: u16, v: u8) {
        let old = self.before(addr);
        self.inner.poke(addr, v);
        self.after(addr, old);
    }
}

/// Whether `now` is `then` but for the counts a repeat of the state advances.
#[inline(always)]
fn repeats(now: &Cpu, then: &Cpu) -> bool {
    if now.pc != then.pc || now.sp != then.sp {
        return false;
    }
    let mut same = then.clone();
    same.cycles = now.cycles;
    same.jams = now.jams;
    same.steps = now.steps;
    same.jam_pc = now.jam_pc;
    same == *now
}

/// Runs calls, its buffers kept from call to call.
pub struct Caller {
    marks: Marks,
    /// The instructions `(from, to]`, from 1, of the last call that it repeats a whole time or
    /// more within its budget, where it never returns.
    pub period: Option<(u64, u64)>,
}

impl Default for Caller {
    fn default() -> Self {
        Caller {
            marks: Marks {
                base: Box::new([0; 0x10000]),
                marked: Box::new([false; 0x10000]),
                touched: Vec::new(),
                differ: 0,
            },
            period: None,
        }
    }
}

impl Caller {
    /// One call of `pc` with `A = acc` as [`jennings_core::run_to_rts`] runs it on a `bus` of
    /// plain memory, `visit` told the PC of each instruction run.
    ///
    /// A call whose registers and memory repeat never returns: the periods left within
    /// `max_cycles` are counted, not run, so `cpu` and `bus` end as the whole call leaves them
    /// and `visit` is told one period of them.
    #[allow(clippy::too_many_arguments)]
    pub fn call<B: Bus>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut B,
        pc: u16,
        acc: u8,
        max_cycles: u64,
        mut visit: impl FnMut(u16),
        mut stopped: impl FnMut() -> bool,
    ) -> Stop {
        let start_sp = cpu.sp as i32;
        self.marks.reset();
        self.period = None;
        let mut bus = Journal {
            inner: bus,
            marks: &mut self.marks,
        };
        bus.inner.entry(cpu.cycles);
        for byte in [0x00, 0x01] {
            bus.inner.write(0x100 | cpu.sp as u16, byte);
            cpu.sp = cpu.sp.wrapping_sub(1);
        }
        cpu.a = acc;
        cpu.pc = pc;
        let end = cpu.cycles.saturating_add(max_cycles).saturating_add(1);
        let mut mark = (!cpu.lines.live).then(|| cpu.clone());
        let (mut ran, mut since, mut span) = (0u64, 0u64, 1u64);
        let stop = loop {
            if cpu.sp as i32 > start_sp - 1 {
                break returned(cpu, start_sp);
            }
            if cpu.cycles >= end {
                break Stop::Cycles;
            }
            visit(cpu.pc);
            cpu.step(&mut bus);
            if stopped() {
                break Stop::Stopped;
            }
            let Some(then) = mark.as_mut() else {
                continue;
            };
            (ran, since) = (ran + 1, since + 1);
            if bus.marks.differ == 0 && repeats(cpu, then) {
                let period = cpu.cycles - then.cycles;
                let whole = (end - 1).saturating_sub(cpu.cycles) / period.max(1);
                self.period = (whole > 0).then_some((ran - since, ran));
                cpu.cycles += whole * period;
                cpu.steps += whole * (cpu.steps - then.steps);
                cpu.jams += whole * (cpu.jams - then.jams);
                mark = None;
            } else if since == span {
                *then = cpu.clone();
                bus.marks.reset();
                (since, span) = (0, span * 2);
            }
        };
        if stop == Stop::Sp {
            bus.inner.leave(cpu.cycles);
        }
        stop
    }
}

/// [`Caller::call`], and the distinct `pc << 16 | next` of its consecutive instructions,
/// ascending.
pub fn call_edges<B: Bus>(
    cpu: &mut Cpu,
    bus: &mut B,
    pc: u16,
    acc: u8,
    max_cycles: u64,
    stopped: impl FnMut() -> bool,
) -> (Stop, Vec<u64>) {
    let mut edges = Keys::new(1 << 16);
    let mut prev: Option<u16> = None;
    let visit = |pc: u16| {
        if let Some(p) = prev.replace(pc) {
            edges.insert((p as u64) << 16 | pc as u64);
        }
    };
    let stop = Caller::default().call(cpu, bus, pc, acc, max_cycles, visit, stopped);
    (stop, edges.sorted())
}

#[cfg(test)]
mod tests {
    use super::call_edges;
    use jennings_core::run::{run_to_rts, Stop, Trace};
    use jennings_core::Cpu;

    fn ram(code: &[u8]) -> Box<[u8; 0x10000]> {
        let mut m = Box::new([0u8; 0x10000]);
        m[0x1000..0x1000 + code.len()].copy_from_slice(code);
        m
    }

    /// The call by `call_edges` and by `run_to_rts`, traced: the same stop, registers,
    /// counts, memory and edges.
    fn alike(code: &[u8], max_cycles: u64) -> (Stop, usize) {
        let (mut m, mut c) = (ram(code), Cpu::new());
        let (stop, edges) = call_edges(&mut c, &mut *m, 0x1000, 0, max_cycles, || false);
        let (mut m2, mut c2, mut t) = (ram(code), Cpu::new(), Trace::new(false));
        let none = || false;
        let stop2 = run_to_rts(
            &mut c2,
            &mut *m2,
            0x1000,
            0,
            None,
            max_cycles,
            Some(&mut t),
            none,
        );
        let mut want: Vec<u64> =
            t.pc.windows(2)
                .map(|w| (w[0] as u64) << 16 | w[1] as u64)
                .collect();
        want.sort_unstable();
        want.dedup();
        assert_eq!((stop, &c, &m[..]), (stop2, &c2, &m2[..]));
        assert_eq!(edges, want);
        (stop, edges.len())
    }

    #[test]
    fn a_returning_call_runs_as_run_to_rts() {
        // LDX #3 ; DEX ; BNE -3 ; INC $10 ; RTS
        let code = [0xA2, 0x03, 0xCA, 0xD0, 0xFD, 0xE6, 0x10, 0x60];
        assert_eq!(alike(&code, 1000), (Stop::Sp, 5));
    }

    #[test]
    fn a_repeating_state_ends_where_the_budget_would() {
        // INC $10 ; DEC $10 ; JMP $1000
        let tight = [0xE6, 0x10, 0xC6, 0x10, 0x4C, 0x00, 0x10];
        for budget in [0, 1, 7, 12, 13, 14, 100, 1001, 100_003] {
            assert_eq!(alike(&tight, budget).0, Stop::Cycles);
        }
        // LDA #1 ; STA $10 ; PHA ; PLA ; JMP $1002
        let stacked = [0xA9, 0x01, 0x85, 0x10, 0x48, 0x68, 0x4C, 0x02, 0x10];
        assert_eq!(alike(&stacked, 50_001), (Stop::Cycles, 5));
    }

    #[test]
    fn a_loop_that_changes_memory_runs_to_its_end() {
        // INC $10 ; BNE -4 ; INC $11 ; LDA $11 ; CMP #3 ; BNE -12 ; RTS
        let counting = [
            0xE6, 0x10, 0xD0, 0xFC, 0xE6, 0x11, 0xA5, 0x11, 0xC9, 0x03, 0xD0, 0xF4, 0x60,
        ];
        assert_eq!(alike(&counting, 1_000_000).0, Stop::Sp);
        assert_eq!(alike(&counting, 5000).0, Stop::Cycles);
        // INC $10 ; JMP $1000: the memory repeats every 256 rounds
        assert_eq!(
            alike(&[0xE6, 0x10, 0x4C, 0x00, 0x10], 300_007).0,
            Stop::Cycles
        );
    }

    #[test]
    fn a_call_leaving_its_frame_or_jamming_ends_as_run_to_rts() {
        // PLA ; PLA ; RTS
        assert_eq!(alike(&[0x68, 0x68, 0x60], 1000).0, Stop::Left);
        // JAM ; NOP ; NOP ; JMP $1000
        let jam = [0x02, 0xEA, 0xEA, 0x4C, 0x00, 0x10];
        assert_eq!(alike(&jam, 10_001).0, Stop::Cycles);
    }
}
