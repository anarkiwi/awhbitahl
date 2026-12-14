//! Orbits and memo orbits on machines whose devices answer the calls' reads.

use awhbitahl_core::{memo_orbit, orbit, End, Grain, Orbit};
use jennings_core::device::*;
use jennings_core::*;

const PLAY: u16 = 0x1000;
const MAX_CYCLES: u64 = 20_000;

/// A register reading `$F0` with its last written low nibble.
#[derive(Clone)]
struct Latch(u8);

impl Model for Latch {
    fn read(&mut self, _a: u16, _t: u64, _f: u32) -> u8 {
        0xF0 | self.0
    }
    fn write(&mut self, _a: u16, v: u8, _t: u64, _f: u32) {
        self.0 = v & 0x0F;
    }
    fn canon(&mut self, _p: u32, _t: u64, out: &mut [u8]) {
        out[0] = self.0;
    }
    fn save(&self, out: &mut [u8]) {
        out[0] = self.0;
    }
    fn load(&mut self, s: &[u8]) {
        self.0 = s[0];
    }
}

/// A counter through `0..period` once a cycle from the cycle last written.
#[derive(Clone)]
struct Counter {
    period: u64,
    origin: u64,
}

impl Model for Counter {
    fn read(&mut self, _a: u16, t: u64, _f: u32) -> u8 {
        ((t - self.origin) % self.period) as u8
    }
    fn write(&mut self, _a: u16, _v: u8, t: u64, _f: u32) {
        self.origin = t;
    }
    fn canon(&mut self, _p: u32, t: u64, out: &mut [u8]) {
        out.copy_from_slice(&(((t - self.origin) % self.period) as u16).to_le_bytes());
    }
    fn save(&self, out: &mut [u8]) {
        out.copy_from_slice(&self.origin.to_le_bytes());
    }
    fn load(&mut self, s: &[u8]) {
        self.origin = u64::from_le_bytes(s.try_into().unwrap());
    }
}

/// A timer through `0..frame` from the cycle last written; calls enter seven cycles after
/// the host's `JMP *` in progress when it next wraps ends, with X the phase and C its low
/// bit; the host counts the calls at `$02`.
#[derive(Clone)]
struct Irq {
    frame: u64,
    origin: u64,
}

impl Irq {
    fn phase(&self, t: u64) -> u64 {
        (t - self.origin) % self.frame
    }
}

impl Model for Irq {
    const SCHEDULES: bool = true;
    fn read(&mut self, _a: u16, t: u64, _f: u32) -> u8 {
        self.phase(t) as u8
    }
    fn write(&mut self, _a: u16, _v: u8, t: u64, _f: u32) {
        self.origin = t;
    }
    fn next_entry(&mut self, t: u64) -> u64 {
        t + (self.frame - self.phase(t)).div_ceil(3) * 3 + 7
    }
    fn leave(&mut self, _t: u64, mem: &Mem) {
        mem.write(2, mem.read(2).wrapping_add(1));
    }
    const REGS: bool = true;
    const WRITES_MEMORY: bool = true;
    fn entry_regs(&mut self, t: u64) -> [u8; 4] {
        let p = self.phase(t);
        [0, p as u8, 0, 0x20 | (p & 1) as u8]
    }
    fn canon(&mut self, _p: u32, t: u64, out: &mut [u8]) {
        out.copy_from_slice(&(self.phase(t) as u16).to_le_bytes());
    }
    fn save(&self, out: &mut [u8]) {
        out.copy_from_slice(&self.origin.to_le_bytes());
    }
    fn load(&mut self, s: &[u8]) {
        self.origin = u64::from_le_bytes(s.try_into().unwrap());
    }
}

/// RDY low on cycles `start..start + width` of each `frame` while on.
#[derive(Clone)]
struct Stealer {
    frame: u64,
    start: u64,
    width: u64,
    on: bool,
}

impl Model for Stealer {
    fn read(&mut self, _a: u16, _t: u64, _f: u32) -> u8 {
        self.on as u8
    }
    fn write(&mut self, _a: u16, v: u8, _t: u64, _f: u32) {
        self.on = v & 1 != 0;
    }
    fn ready(&mut self, t: u64) -> u64 {
        let p = t % self.frame;
        if self.on && (self.start..self.start + self.width).contains(&p) {
            return t + self.start + self.width - p;
        }
        t
    }
    fn busy(&mut self, t: u64) -> u64 {
        if !self.on {
            return NEVER;
        }
        let p = t % self.frame;
        if (self.start..self.start + self.width).contains(&p) {
            return t;
        }
        t + (self.start + self.frame - p) % self.frame
    }
    fn steal_bound(&self, n: u64) -> u64 {
        self.width * (n / (self.frame - self.width) + 2)
    }
    fn canon(&mut self, _p: u32, t: u64, out: &mut [u8]) {
        out[0] = self.on as u8;
        out[1..].copy_from_slice(&((t % self.frame) as u16).to_le_bytes());
    }
    fn save(&self, out: &mut [u8]) {
        out[0] = self.on as u8;
    }
    fn load(&mut self, s: &[u8]) {
        self.on = s[0] != 0;
    }
}

fn part(lo: u32, hi: u32, canon_len: u32) -> PartSpec {
    PartSpec {
        ranges: vec![(lo, hi)],
        canon_len,
        ..PartSpec::default()
    }
}

fn latch() -> Box<Exported> {
    export(Latch(0), &[part(0xB020, 0xB021, 1)], 1)
}

fn counter(period: u64) -> Box<Exported> {
    let mut p = part(0xB012, 0xB014, 2);
    p.inputs = vec![(0xB013, 0xB014)];
    export(Counter { period, origin: 0 }, &[p], 8)
}

fn stealer(frame: u64, start: u64, width: u64) -> Box<Exported> {
    let mut p = part(0xB011, 0xB012, 3);
    p.steals = true;
    let s = Stealer {
        frame,
        start,
        width,
        on: true,
    };
    export(s, &[p], 1)
}

fn irq(frame: u64) -> Box<Exported> {
    let mut p = part(0xBC04, 0xBC05, 2);
    p.schedules = true;
    export(Irq { frame, origin: 0 }, &[p], 8)
}

fn machine(devs: &[&Exported], period: &[u64]) -> Machine {
    let ptrs: Vec<*const Device> = devs.iter().map(|d| d.device()).collect();
    unsafe { Machine::new(&ptrs, period, 0) }.unwrap()
}

fn image(code: &[u8]) -> Box<[u8; 0x10000]> {
    let mut m = Box::new([0u8; 0x10000]);
    m[PLAY as usize..PLAY as usize + code.len()].copy_from_slice(code);
    m
}

/// The plain orbit of `code` on the machine `make()` gives, over all RAM.
fn brute(code: &[u8], make: &dyn Fn() -> Machine, limit: usize) -> (Orbit, Box<[u8; 0x10000]>) {
    let (mut ram, mut cpu, mut m) = (image(code), Cpu::new(), make());
    let vol = AddrSet::default();
    let mut bus = DevBus::new(&mut *ram, &mut m);
    let digest = |_: &Cpu, b: &mut DevBus<[u8; 0x10000]>| {
        let mut h = 0u128;
        for a in 0..0x300usize {
            h = h
                .wrapping_mul(0x1_0000_0000_0000_01B3)
                .wrapping_add(b.peek(a as u16) as u128);
        }
        h
    };
    let o = orbit(
        &mut cpu,
        &mut bus,
        PLAY,
        0,
        MAX_CYCLES,
        limit,
        None,
        &vol,
        digest,
        || false,
    );
    (o, ram)
}

/// The memo's orbit at every grain equals [`brute`]'s, RAM left included.
fn agree(code: &[u8], make: &dyn Fn() -> Machine, limit: usize) -> Orbit {
    let want = brute(code, make, limit);
    for grain in [Grain::Call, Grain::Sub, Grain::Loop, Grain::Split] {
        let (mut ram, mut cpu, mut m) = (image(code), Cpu::new(), make());
        let vol = AddrSet::default();
        let keep: AddrSet = (0..0x300u16).collect();
        let mut bus = DevBus::new(&mut *ram, &mut m);
        let (got, _) = memo_orbit(
            &mut cpu,
            &mut bus,
            PLAY,
            0,
            MAX_CYCLES,
            limit,
            None,
            &vol,
            &keep,
            &[],
            grain,
            || false,
        );
        assert_eq!(got, want.0, "{grain:?}");
        assert!(ram == want.1, "{grain:?}: RAM");
    }
    want.0
}

/// LDA $B020 ; AND #$0F ; ADC #1 ; STA $B020 ; STA $11 ; LDX $10 ; INX ; STX $10 ; RTS.
const LATCHED: &[u8] = &[
    0xAD, 0x20, 0xB0, 0x29, 0x0F, 0x69, 0x01, 0x8D, 0x20, 0xB0, 0x85, 0x11, 0xA6, 0x10, 0xE8, 0x86,
    0x10, 0x60,
];

#[test]
fn a_latched_register_is_state_and_closes_with_the_ram() {
    let lat = latch();
    let o = agree(LATCHED, &|| machine(&[&lat], &[1000]), 2000);
    assert_eq!((o.end, o.states), (End::Closed, 257));
}

/// LDA $10 ; CMP #$40 ; BCC +3 ; LDA $B020 ; INC $10 ; RTS: the latch is read from call 64.
const LATE: &[u8] = &[
    0xA5, 0x10, 0xC9, 0x40, 0x90, 0x03, 0xAD, 0x20, 0xB0, 0xE6, 0x10, 0x60,
];

#[test]
fn a_part_read_late_restarts_the_search_for_a_repeat() {
    let lat = latch();
    let o = agree(LATE, &|| machine(&[&lat], &[1000]), 2000);
    assert_eq!((o.end, o.states), (End::Closed, 65 + 256));
}

/// LDA $B012 ; AND #7 ; TAX ; loop: DEX ; BPL loop ; LDA $B012 ; STA $12 ; INC $10 ; RTS.
const COUNTED: &[u8] = &[
    0xAD, 0x12, 0xB0, 0x29, 0x07, 0xAA, 0xCA, 0x10, 0xFD, 0xAD, 0x12, 0xB0, 0x85, 0x12, 0xE6, 0x10,
    0x60,
];

#[test]
fn a_counter_repeats_where_calls_are_frame_locked_and_not_elsewhere() {
    let c = counter(1000);
    let locked = agree(COUNTED, &|| machine(&[&c], &[1000]), 3000);
    assert_eq!((locked.end, locked.states), (End::Closed, 257));
    let short = counter(100);
    let drift = agree(COUNTED, &|| machine(&[&short], &[101]), 30_000);
    assert_eq!((drift.end, drift.states), (End::Closed, 6401));
    let tuple = agree(COUNTED, &|| machine(&[&c], &[600, 400]), 3000);
    assert_eq!((tuple.end, tuple.states), (End::Closed, 257));
}

#[test]
fn a_device_schedules_calls_that_jitter_with_their_returns() {
    let (c, q) = (counter(1000), irq(1000));
    let o = agree(COUNTED, &|| machine(&[&c, &q], &[]), 3000);
    assert_eq!(o.end, End::Closed);
    let carried = [&[0x69, 0x00, 0x85, 0x13, 0x86, 0x14][..], COUNTED].concat();
    let o = agree(&carried, &|| machine(&[&c, &q], &[]), 3000);
    assert_eq!(o.end, End::Closed);
}

/// LDA #$34 ; STA $01 ; LDA $B013 ; LDA #$37 ; STA $01 ; INC $10 ; RTS.
const SWITCHED: &[u8] = &[
    0xA9, 0x34, 0x85, 0x01, 0xAD, 0x13, 0xB0, 0xA9, 0x37, 0x85, 0x01, 0xE6, 0x10, 0x60,
];

#[test]
fn an_input_is_volatile_only_in_its_parts_banks() {
    let mut p = part(0xB012, 0xB014, 2);
    p.inputs = vec![(0xB013, 0xB014)];
    p.banks = 0xE0;
    let c = export(
        Counter {
            period: 1000,
            origin: 0,
        },
        &[p],
        8,
    );
    let mut code = vec![0xA9, 0x2F, 0x85, 0x00];
    code.extend_from_slice(SWITCHED);
    let o = agree(&code, &|| machine(&[&c], &[1000]), 600);
    assert_eq!((o.end, o.states), (End::Closed, 257));
    let o = agree(
        &[
            0xA9, 0x2F, 0x85, 0x00, 0xA9, 0x37, 0x85, 0x01, 0xAD, 0x13, 0xB0, 0x60,
        ],
        &|| machine(&[&c], &[1000]),
        10,
    );
    assert_eq!(o.end, End::Volatile);
}

#[test]
fn an_input_ends_the_orbit_as_volatile() {
    let c = counter(1000);
    let code = [0xAD, 0x13, 0xB0, 0x60];
    let o = agree(&code, &|| machine(&[&c], &[1000]), 100);
    assert_eq!((o.end, o.states), (End::Volatile, 1));
}

/// LDX $10 ; loop: LDA $2000,X ; DEX ; BNE loop ; LDA $B012 ; STA $12 ; INC $10 ; RTS.
const STALLED: &[u8] = &[
    0xA6, 0x10, 0xBD, 0x00, 0x20, 0xCA, 0xD0, 0xFA, 0xAD, 0x12, 0xB0, 0x85, 0x12, 0xE6, 0x10, 0x60,
];

#[test]
fn stolen_cycles_move_later_reads_alike_in_the_memo_and_the_plain_orbit() {
    let (c, s) = (counter(1000), stealer(1000, 300, 40));
    let o = agree(STALLED, &|| machine(&[&c, &s], &[1000]), 3000);
    assert_eq!((o.end, o.states), (End::Closed, 257));
    let o = agree(STALLED, &|| machine(&[&c, &s], &[997]), 3000);
    assert_eq!(o.end, End::Open);
}
