//! Independence proof for a repeated call split at an instruction boundary.
use jennings_core::Cpu;
use std::collections::{BTreeMap, HashMap};

type Delta = BTreeMap<u16, u8>;
type Registers = [u8; 5];

#[derive(Default)]
struct Boundary {
    base: Option<(Registers, Delta)>,
    longest: u64,
}

impl Boundary {
    fn record(&mut self, regs: Registers, delta: &Delta, elapsed: u64, tags: &mut [u8]) -> bool {
        self.longest = self.longest.max(elapsed);
        let Some((fixed, ram)) = &self.base else {
            self.base = Some((regs, delta.clone()));
            return true;
        };
        if *fixed != regs {
            return false;
        }
        for &addr in ram.keys().chain(delta.keys()) {
            if ram.get(&addr) != delta.get(&addr) {
                tags[addr as usize] |= VARIES;
            }
        }
        true
    }
}

const LEFT: u8 = 1;
const RIGHT: u8 = 2;
const BOTH: u8 = LEFT | RIGHT;
const VARIES: u8 = 4;

#[derive(Default)]
struct Part {
    states: HashMap<Vec<(u16, Option<u8>)>, usize>,
}

pub struct Split {
    cut: u16,
    phase: u8,
    start: u64,
    active: bool,
    tags: Vec<u8>,
    middle: Boundary,
    end: Boundary,
    parts: [Part; 2],
}

impl Split {
    pub fn new(cut: u16) -> Self {
        let mut tags = vec![0; 65536];
        tags[..2].fill(BOTH);
        Self {
            cut,
            phase: LEFT,
            start: 0,
            active: false,
            tags,
            middle: Boundary::default(),
            end: Boundary::default(),
            parts: Default::default(),
        }
    }

    pub fn touch(&mut self, a: u16) {
        if self.active {
            self.tags[a as usize] |= self.phase;
        }
    }

    pub fn sync(&mut self, cpu: &Cpu, delta: &Delta) -> bool {
        if !self.active || cpu.pc != self.cut {
            return true;
        }
        if self.phase != LEFT {
            return false;
        }
        self.phase = RIGHT;
        self.touch(cpu.pc);
        let elapsed = cpu.cycles - self.start;
        self.start = cpu.cycles;
        self.middle.record(
            [cpu.a, cpu.x, cpu.y, cpu.sp, cpu.p()],
            delta,
            elapsed,
            &mut self.tags,
        )
    }

    pub fn finish(
        &mut self,
        cpu: &Cpu,
        delta: &Delta,
        calls: usize,
        limit: u64,
    ) -> Result<Option<[usize; 2]>, ()> {
        if self.active && self.phase != RIGHT {
            return Err(());
        }
        let elapsed = if self.active {
            cpu.cycles - self.start
        } else {
            0
        };
        self.start = cpu.cycles;
        self.phase = LEFT;
        self.active = true;
        if !self.end.record(
            [0, cpu.x, cpu.y, cpu.sp, cpu.p()],
            delta,
            elapsed,
            &mut self.tags,
        ) || self.middle.longest.saturating_add(self.end.longest) > limit
        {
            return Err(());
        }
        let base = &self.end.base.as_ref().unwrap().1;
        let mut keys = [Vec::new(), Vec::new()];
        for &addr in base.keys().chain(delta.keys()) {
            if base.get(&addr) != delta.get(&addr) {
                let side = match self.tags[addr as usize] & BOTH {
                    LEFT => 0,
                    RIGHT => 1,
                    _ => return Err(()),
                };
                keys[side].push((addr, delta.get(&addr).copied()));
            }
        }
        let mut repeats = [0; 2];
        for (i, key) in keys.into_iter().enumerate() {
            repeats[i] = self.parts[i].states.insert(key, calls).unwrap_or(calls);
        }
        if repeats.contains(&calls) {
            return Ok(None);
        }
        if self.tags.contains(&(BOTH | VARIES)) {
            return Err(());
        }
        Ok(Some(repeats))
    }
}
