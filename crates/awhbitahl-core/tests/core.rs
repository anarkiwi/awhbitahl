use std::cell::RefCell;

use awhbitahl_core::{
    cells_digest, learn, memo_orbit, orbit, periods, trajectory, CellSpans, Census, End, Grain,
    Learn, Orbit, Period, CONST, REG,
};
use jennings_core::{
    access_key, Access, AddrSet, Cpu, FlatMemory, Hooks, Remap, Stop, AS_IS, ZERO,
};

fn ram(prog: &[(u16, &[u8])]) -> Box<[u8; 0x10000]> {
    let mut m = Box::new([0u8; 0x10000]);
    for (org, code) in prog {
        m[*org as usize..*org as usize + code.len()].copy_from_slice(code);
    }
    m
}

#[derive(Default)]
struct Log(RefCell<Vec<(char, u16, u8, Access)>>);

impl Hooks for &Log {
    fn read_hit(&mut self, _m: &FlatMemory, a: u16, k: Access) -> Option<u8> {
        self.0.borrow_mut().push(('r', a, 0, k));
        (a == 0xC000).then_some(0x42)
    }
    fn write_hit(&mut self, m: &FlatMemory, a: u16, v: u8, k: Access) -> u8 {
        self.0.borrow_mut().push(('w', a, v, k));
        m.set_page(0xE, None);
        v ^ 0xFF
    }
    fn observe_load(&mut self, _m: &FlatMemory, a: u16) {
        self.0.borrow_mut().push(('l', a, 0, Access::Data));
    }
    fn observe_store(&mut self, _m: &FlatMemory, a: u16, v: u8) {
        self.0.borrow_mut().push(('s', a, v, Access::Data));
    }
}

/// $1000 INC $10 ; LDA $10 ; CMP #3 ; BNE $100C ; LDA #0 ; STA $10 ; $100C RTS: $10 counts 0, 1, 2.
fn counter() -> Box<[u8; 0x10000]> {
    ram(&[(
        0x1000,
        &[
            0xE6, 0x10, 0xA5, 0x10, 0xC9, 0x03, 0xD0, 0x04, 0xA9, 0x00, 0x85, 0x10, 0x60,
        ],
    )])
}

fn zero_page(_c: &Cpu, b: &mut [u8; 0x10000]) -> u128 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    b[..0x100].hash(&mut h);
    h.finish() as u128
}

#[test]
fn orbit_closes_at_the_first_repeated_state() {
    let (mut m, mut c) = (counter(), Cpu::new());
    let none = AddrSet::default();
    let o = orbit(
        &mut c,
        &mut *m,
        0x1000,
        0,
        1000,
        100,
        None,
        &none,
        zero_page,
        || false,
    );
    assert_eq!((o.end, o.states, m[0x10]), (End::Closed, 3, 0));
    assert_eq!(
        o.accesses,
        [
            access_key(0x1000, false, 0x10),
            access_key(0x1000, true, 0x10),
            access_key(0x1002, false, 0x10),
            access_key(0x100A, true, 0x10),
        ]
    );
    let edge = |a: u64, b: u64| a << 16 | b;
    assert_eq!(
        o.edges,
        [
            edge(0x1000, 0x1002),
            edge(0x1002, 0x1004),
            edge(0x1004, 0x1006),
            edge(0x1006, 0x1008),
            edge(0x1006, 0x100C),
            edge(0x1008, 0x100A),
            edge(0x100A, 0x100C),
        ]
    );
}

#[test]
fn orbit_ends_at_the_limit_a_volatile_load_or_a_jam() {
    let none = AddrSet::default();
    let run = |m: &mut [u8; 0x10000], limit, vol: &AddrSet| {
        orbit(
            &mut Cpu::new(),
            m,
            0x1000,
            0,
            1000,
            limit,
            None,
            vol,
            zero_page,
            || false,
        )
    };
    let mut m = counter();
    let o = run(&mut m, 2, &none);
    assert_eq!((o.end, o.states, m[0x10]), (End::Open, 3, 2));
    assert!(!o.accesses.contains(&access_key(0x100A, true, 0x10)));
    let mut m = counter();
    assert_eq!(run(&mut m, 3, &none).end, End::Closed);
    let mut vol = AddrSet::default();
    vol.insert(0x10);
    let mut m = counter();
    let o = run(&mut m, 100, &vol);
    assert_eq!((o.end, o.states, m[0x10]), (End::Volatile, 1, 1));
    let mut m = ram(&[(0x1000, &[0x02])]);
    assert_eq!(run(&mut m, 100, &none).end, End::Jam);
    let mut m = counter();
    let o = orbit(
        &mut Cpu::new(),
        &mut *m,
        0x1000,
        0,
        1000,
        100,
        None,
        &none,
        zero_page,
        || true,
    );
    assert_eq!((o.end, o.states), (End::Stopped, 1));
}

#[test]
fn orbit_runs_under_the_remap() {
    let mut r = Remap::default();
    let mut t = vec![AS_IS; 0x10000];
    t[0x10] = ZERO;
    r.insert(0x1000, &t);
    let mut m = counter();
    let o = orbit(
        &mut Cpu::new(),
        &mut *m,
        0x1000,
        0,
        1000,
        100,
        Some(&r),
        &AddrSet::default(),
        zero_page,
        || false,
    );
    // INC reads 0 and stores nothing: every call starts from the same state.
    assert_eq!((o.end, o.states, m[0x10]), (End::Closed, 1, 0));
    assert!(o.accesses.contains(&access_key(0x1000, true, 0x10)));
}

/// [`memo_orbit`] of `m` from `$1000` over page zero at each grain, each equal to [`orbit`]
/// there in what it finds and the state it leaves.
fn memo_orbits(
    m: &[u8; 0x10000],
    limit: usize,
    remap: Option<&Remap>,
    vol: &AddrSet,
    stop_after: Option<usize>,
) -> Orbit {
    let mut polls = 0;
    let stopped = |polls: &mut usize| {
        *polls += 1;
        stop_after.is_some_and(|n| *polls > n)
    };
    let (mut want_m, mut want_c) = (Box::new(*m), Cpu::new());
    let want = orbit(
        &mut want_c,
        &mut *want_m,
        0x1000,
        0,
        1000,
        limit,
        remap,
        vol,
        zero_page,
        || stopped(&mut polls),
    );
    let keep: AddrSet = (0..0x100).collect();
    for grain in [Grain::Call, Grain::Sub, Grain::Loop, Grain::Split] {
        let (mut got_m, mut got_c, mut polls) = (Box::new(*m), Cpu::new(), 0);
        let (got, stats) = memo_orbit(
            &mut got_c,
            &mut *got_m,
            0x1000,
            0,
            1000,
            limit,
            remap,
            vol,
            &keep,
            &[],
            grain,
            || stopped(&mut polls),
        );
        assert_eq!(got, want, "{grain:?}");
        // A replay leaves the opcode of the last instruction run before it (`Cpu::op`), which
        // the next step sets before it is read.
        let mut got_c = got_c.clone();
        got_c.op = want_c.op;
        assert!(got_m == want_m && got_c == want_c, "{grain:?}");
        assert_eq!(stats.dropped, 0);
        assert!(stats.calls >= want.states as u64 - (want.end != End::Closed) as u64);
    }
    want
}

#[test]
fn memo_orbit_is_the_orbit() {
    let none = AddrSet::default();
    let m = counter();
    assert_eq!(memo_orbits(&m, 100, None, &none, None).end, End::Closed);
    assert_eq!(memo_orbits(&m, 2, None, &none, None).end, End::Open);
    assert_eq!(memo_orbits(&m, 3, None, &none, None).end, End::Closed);
    let vol: AddrSet = [0x10].into_iter().collect();
    assert_eq!(memo_orbits(&m, 100, None, &vol, None).end, End::Volatile);
    let jam = ram(&[(0x1000, &[0x02])]);
    assert_eq!(memo_orbits(&jam, 100, None, &none, None).end, End::Jam);
    assert_eq!(memo_orbits(&m, 100, None, &none, Some(0)).end, End::Stopped);
    let mut r = Remap::default();
    let mut t = vec![AS_IS; 0x10000];
    t[0x10] = ZERO;
    r.insert(0x1000, &t);
    let o = memo_orbits(&m, 100, Some(&r), &none, None);
    assert_eq!((o.end, o.states), (End::Closed, 1));
}

/// $1000 LDX #2 ; DEC $10,X ; BPL +9 ; LDA $20,X ; STA $10,X ; INC $30,X ; DEX ; BPL -13 ;
/// INC $40 ; RTS: three counters of periods `$20,X` + 1 and a frame counter.
fn voices(periods: [u8; 3]) -> Box<[u8; 0x10000]> {
    let mut m = ram(&[(
        0x1000,
        &[
            0xA2, 0x02, 0xD6, 0x10, 0x10, 0x06, 0xB5, 0x20, 0x95, 0x10, 0xF6, 0x30, 0xCA, 0x10,
            0xF3, 0xE6, 0x40, 0x60,
        ],
    )]);
    m[0x20..0x23].copy_from_slice(&periods);
    m
}

#[test]
fn memo_orbit_closes_where_independent_counters_realign() {
    let m = voices([2, 4, 6]);
    let o = memo_orbits(&m, 100_000, None, &AddrSet::default(), None);
    // Counters of 3, 5 and 7 calls each step a byte: 256 * 105 calls.
    assert_eq!((o.end, o.states), (End::Closed, 26880));
    let (mut c, keep) = (Cpu::new(), (0..0x100).collect());
    let mut by = |grain| {
        let mut ram = m.clone();
        let none = AddrSet::default();
        memo_orbit(
            &mut c,
            &mut *ram,
            0x1000,
            0,
            1000,
            100_000,
            None,
            &none,
            &keep,
            &[],
            grain,
            || false,
        )
        .1
    };
    let (call, looped) = (by(Grain::Call), by(Grain::Loop));
    assert_eq!(call.hits + call.misses, call.calls);
    assert!(looped.entries < call.entries && looped.steps < call.steps);
    assert!(looped.hits > 3 * looped.calls && looped.live <= looped.entries);
    assert_eq!((call.dropped, looped.dropped, looped.collisions), (0, 0, 0));
}

#[test]
fn learn_taints_the_counter_and_its_branch() {
    let mut m = counter();
    let written: AddrSet = [0x10].into_iter().collect();
    let control = [(0x1008, vec![0x1006]), (0x100A, vec![0x1006])];
    let (l, stop) = learn(
        &mut Cpu::new(),
        &mut *m,
        0x1000,
        0,
        1000,
        6,
        &control,
        written,
        false,
        None,
    );
    assert_eq!(stop, Stop::Sp);
    assert_eq!(l.persistent, [0x10]);
    let dep = |loc: u32, src: u32| (loc as u64) << 32 | src as u64;
    assert!(l.deps.contains(&dep(REG, 0x10)) && l.deps.contains(&dep(REG + 9, 0x10)));
    let own: Vec<u64> = l
        .deps
        .iter()
        .copied()
        .filter(|&d| d >> 32 == 0x10)
        .collect();
    assert_eq!(own, [dep(0x10, 0x10)]);
    assert!(l.sites.contains(&((0x1006u64 << 2 | 2) << 18 | 0x10)));
    assert!(l.sites.contains(&((0x100Au64 << 2 | 3) << 18 | 0x10)));
    assert_eq!(l.edges.len(), 7);
    assert_eq!((l.exits, l.written), (vec![0x100C], vec![0x10]));
}

#[test]
fn learn_stops_at_a_call_that_does_not_return() {
    let mut m = ram(&[(0x1000, &[0x4C, 0x00, 0x10])]);
    let (_, stop) = learn(
        &mut Cpu::new(),
        &mut *m,
        0x1000,
        0,
        100,
        3,
        &[],
        AddrSet::default(),
        false,
        None,
    );
    assert_eq!(stop, Stop::Cycles);
}

#[test]
fn explicit_learn_names_constant_loads_and_drops_control() {
    // LDX $10; LDA $1100,X; STA $B400; INX; STX $10; RTS
    let mut m = ram(&[(
        0x1000,
        &[
            0xA6, 0x10, 0xBD, 0x00, 0x11, 0x8D, 0x00, 0xB4, 0xE8, 0x86, 0x10, 0x60,
        ],
    )]);
    let written: AddrSet = [0x10, 0xB400].into_iter().collect();
    let (l, stop) = learn(
        &mut Cpu::new(),
        &mut *m,
        0x1000,
        0,
        1000,
        3,
        &[],
        written,
        true,
        None,
    );
    assert_eq!(stop, Stop::Sp);
    let site = |pc: u64, kind: u64, loc: u32| (pc << 2 | kind) << 18 | loc as u64;
    let dep = |loc: u32, src: u32| (loc as u64) << 32 | src as u64;
    assert!(l.sites.contains(&site(0x1005, 3, CONST + 0x1002)));
    assert!(l.sites.contains(&site(0x1002, 0, 0x10)));
    assert!(l.deps.contains(&dep(0xB400, CONST + 0x1002)));
    assert!(!l.deps.contains(&dep(0xB400, 0x10)));
    assert!(l.deps.contains(&dep(0x10, 0x10)));
}

#[test]
fn trajectory_records_cells_at_each_entry_and_digests_them() {
    let (mut m, mut c) = (counter(), Cpu::new());
    c.x = 7;
    let mut out = Vec::new();
    let peek = |b: &mut [u8; 0x10000], a: u16| b[a as usize];
    let cells = [0x10, REG + 1];
    let stop = trajectory(
        &mut c,
        &mut *m,
        0x1000,
        0,
        1000,
        4,
        &cells,
        None,
        peek,
        &mut out,
        || false,
    );
    assert_eq!(stop, Stop::Sp);
    assert_eq!(out, [0, 7, 1, 7, 2, 7, 0, 7]);
    let mut p = peek;
    let d = cells_digest(&c, &mut *m, &mut p, &cells);
    m[0x10] ^= 0x80;
    assert_ne!(cells_digest(&c, &mut *m, &mut p, &cells), d);
    m[0x10] ^= 0x80;
    c.y = 9;
    m[0x11] = 9;
    assert_eq!(cells_digest(&c, &mut *m, &mut p, &cells), d);
}

#[test]
fn census_classes_calls_and_restores_their_entry_state() {
    let (mut m, mut c) = (counter(), Cpu::new());
    let mut census = Census::new(vec![0x10]);
    let peek = |b: &mut [u8; 0x10000], a: u16| b[a as usize];
    let stop = census.run(&mut c, &mut *m, 0x1000, 0, 1000, 6, None, peek, || false);
    assert_eq!(stop, Stop::Sp);
    assert_eq!((census.calls(), census.classes()), (6, 2));
    let classes: Vec<u32> = (0..6).map(|k| census.class(k).unwrap()).collect();
    assert_eq!(classes, [0, 0, 1, 0, 0, 1]);
    assert_eq!(census.columns, [vec![0, 1, 2, 0, 1, 2]]);
    assert_eq!(census.written, [(0x10, 0)]);
    let (mut fresh, mut cpu) = (counter(), Cpu::new());
    census.restore(1, &mut cpu, |a, v| fresh[a as usize] = v);
    assert_eq!(fresh[0x10], 2);
    let control = [(0x1008, vec![0x1006]), (0x100A, vec![0x1006])];
    let written: AddrSet = [0x10].into_iter().collect();
    let (full, _) = learn(
        &mut Cpu::new(),
        &mut *counter(),
        0x1000,
        0,
        1000,
        6,
        &control,
        written.clone(),
        false,
        None,
    );
    let mut l = Learn::new(&control, written, false);
    let poke = |b: &mut [u8; 0x10000], a: u16, v: u8| b[a as usize] = v;
    let mut m = counter();
    let stop = l.run_census(
        &mut Cpu::new(),
        &mut *m,
        &census,
        0x1000,
        0,
        1000,
        6,
        None,
        poke,
        || false,
    );
    assert_eq!((stop, l.classes()), (Stop::Sp, 2));
    assert_eq!(l.learned(), full);
}

#[test]
fn a_census_prefix_is_the_census_of_its_calls() {
    let peek = |b: &mut [u8; 0x10000], a: u16| b[a as usize];
    let run = |calls| {
        let (mut m, mut c) = (counter(), Cpu::new());
        let mut census = Census::new(vec![0x10]);
        census.run(&mut c, &mut *m, 0x1000, 0, 1000, calls, None, peek, || {
            false
        });
        census
    };
    let full = run(6);
    let data = |c: &Census| {
        let kind = |a: &(u64, u32)| a.0 >> 16 & 7;
        let data = c.accesses.iter().filter(|a| matches!(kind(a), 0 | 2));
        data.copied().collect::<Vec<_>>()
    };
    let load = |pc: u64| (pc << 19 | 0x10, 0);
    let store = |pc: u64, call| (pc << 19 | 2 << 16 | 0x10, call);
    assert_eq!(
        data(&full),
        [
            load(0x1000),
            store(0x1000, 0),
            load(0x1002),
            store(0x100A, 2)
        ],
        "each in the call it is first seen in"
    );
    assert!(full.prefix(1).is_none(), "call 1 starts no class");
    for k in [2, 6] {
        let (p, fresh) = (full.prefix(k).unwrap(), run(k));
        assert_eq!((p.calls(), p.classes()), (fresh.calls(), fresh.classes()));
        assert_eq!(
            (&p.columns, &p.edges, &p.accesses, &p.written, &p.exits),
            (
                &fresh.columns,
                &fresh.edges,
                &fresh.accesses,
                &fresh.written,
                &fresh.exits
            )
        );
    }
    let mut p = full.prefix(2).unwrap();
    let (mut m, mut c) = (counter(), Cpu::new());
    full.restore(full.class(2).unwrap() as usize, &mut c, |a, v| {
        m[a as usize] = v
    });
    p.run(&mut c, &mut *m, 0x1000, 0, 1000, 4, None, peek, || false);
    assert_eq!((p.calls(), p.columns.clone()), (6, full.columns.clone()));
}

#[test]
fn periods_find_first_repeats_and_where_they_break() {
    let a = [0u8, 1, 2, 0, 1, 2, 0, 1, 2, 0];
    let b = [5u8, 6, 7, 5, 6, 7, 5, 6, 9, 5];
    let got = periods(&[&a, &b], &[vec![0], vec![0, 1], vec![]]);
    let p = |first, conflict| Period { first, conflict };
    assert_eq!(got[0], p(Some((0, 3)), None));
    assert_eq!(
        got[1],
        p(Some((0, 3)), Some(4)),
        "rows 4, 7 agree; 5, 8 do not"
    );
    assert_eq!(got[2], p(Some((0, 1)), None));
}

#[test]
fn an_orbit_ends_at_a_call_that_does_not_return() {
    let none = AddrSet::default();
    // $1000 JMP $1000.
    let idle = ram(&[(0x1000, &[0x4C, 0x00, 0x10])]);
    let o = memo_orbits(&idle, 100, None, &none, None);
    assert_eq!((o.end, o.states), (End::Cycles, 1));
    // $1000 INC $10 ; JMP $1000: the zero page repeats within the call.
    let spin = ram(&[(0x1000, &[0xE6, 0x10, 0x4C, 0x00, 0x10])]);
    let o = memo_orbits(&spin, 100, None, &none, None);
    assert_eq!((o.end, o.states), (End::Cycles, 1));
    // $1000 INC $10 ; LDA $10 ; CMP #3 ; BNE + ; - JMP - ; + RTS: the third call stays.
    let third = ram(&[(
        0x1000,
        &[
            0xE6, 0x10, 0xA5, 0x10, 0xC9, 0x03, 0xD0, 0x03, 0x4C, 0x08, 0x10, 0x60,
        ],
    )]);
    let o = memo_orbits(&third, 100, None, &none, None);
    assert_eq!((o.end, o.states), (End::Cycles, 3));
    assert!(o.edges.contains(&(0x1008 << 16 | 0x1008)));
}

#[test]
fn cell_spans_digest_the_values_of_their_cells_alone() {
    let (m, mut c) = (FlatMemory::new(), Cpu::new());
    let cells = [0x10, 0x11, 0x12, 0x40, REG + 2, 0x41, 0xFFFF];
    let sp = CellSpans::new(&cells);
    let d = sp.digest(&c, &m);
    m.set_ram(0x13, 1);
    c.a = 5;
    assert_eq!(sp.digest(&c, &m), d);
    for (addr, v) in [(0x12, 1), (0x41, 1), (0xFFFF, 1)] {
        m.set_ram(addr, v);
        assert_ne!(sp.digest(&c, &m), d);
        m.set_ram(addr, 0);
    }
    c.y = 1;
    assert_ne!(sp.digest(&c, &m), d);
    c.y = 0;
    assert_eq!(sp.digest(&c, &m), d);
    assert_ne!(CellSpans::new(&cells[..6]).digest(&c, &m), d);
}
