//! An entry's orbit: its calls repeated from one state until the memory a call starts from
//! repeats, with every data access and control edge those calls take.

use crate::taint::{observed_call, FxSet, Observer, LOAD, STORE};
use jennings_core::access::Remap;
use jennings_core::bus::Bus;
use jennings_core::cpu::Cpu;
use jennings_core::run::{AddrSet, Stop};

/// The 128-bit FNV prime, folding the devices' state bytes into a call's digest.
const FNV: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013B;

struct Walk<'a> {
    prev: Option<u16>,
    accesses: Keys,
    edges: Keys,
    volatile: &'a AddrSet,
    read_volatile: bool,
}

impl Observer for Walk<'_> {
    #[inline(always)]
    fn active(&self) -> bool {
        self.prev.is_some()
    }

    #[inline(always)]
    fn note(&mut self, kind: u8, addr: u16, _c: i32) {
        if kind == LOAD || kind == STORE {
            let pc = self.prev.unwrap_or_default() as u64;
            let key = pc << 17 | ((kind == STORE) as u64) << 16 | addr as u64;
            if self.accesses.insert_new(key) && kind == LOAD {
                self.read_volatile |= self.volatile.contains(addr);
            }
        }
    }

    #[inline(always)]
    fn start(&mut self, pc: u16, _op: u8) {
        if let Some(prev) = self.prev.replace(pc) {
            self.edges.insert((prev as u64) << 16 | pc as u64);
        }
    }
}

/// Why an [`orbit`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// A call started from a state seen before.
    Closed,
    /// The call limit was reached first.
    Open,
    /// A call loaded a volatile address (that call included).
    Volatile,
    /// A call jammed (that call included).
    Jam,
    /// A call did not return within `max_cycles` (that call included).
    Cycles,
    /// A call left its frame other than by its own RTS (that call included).
    Left,
    /// The stop probe interrupted a call.
    Stopped,
}

/// The result of [`orbit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Orbit {
    pub end: End,
    /// The distinct states the calls started from.
    pub states: usize,
    /// The distinct [`jennings_core::access_key`]s of the calls' data accesses, ascending.
    pub accesses: Vec<u64>,
    /// The distinct `pc << 16 | next` of consecutive instructions within a call, ascending.
    pub edges: Vec<u64>,
}

#[derive(Clone)]
enum Page {
    Inline { values: [u16; 8], len: u8 },
    Bitmap(Box<[u64; 1024]>),
}

impl Page {
    #[inline]
    fn insert(&mut self, lo: u16) -> bool {
        let bits = match self {
            Self::Inline { values, len } => {
                let n = *len as usize;
                if values[..n].contains(&lo) {
                    return false;
                }
                if n < values.len() {
                    values[n] = lo;
                    *len += 1;
                    return true;
                }
                let mut bits = Box::new([0; 1024]);
                for &v in values.iter() {
                    bits[v as usize >> 6] |= 1 << (v & 63);
                }
                bits[lo as usize >> 6] |= 1 << (lo & 63);
                *self = Self::Bitmap(bits);
                return true;
            }
            Self::Bitmap(bits) => bits,
        };
        let (w, bit) = (&mut bits[lo as usize >> 6], 1u64 << (lo & 63));
        let new = *w & bit == 0;
        *w |= bit;
        new
    }
}

/// A nonzero slot holds a tagged successor or a one-based page index.
const SINGLE: u32 = 1 << 31;

/// A set of keys `hi << 16 | lo` with sparse successors stored inline.
#[derive(Clone)]
pub(crate) struct Keys {
    slot: Vec<u32>,
    used: Vec<u32>,
    pages: Vec<Page>,
}

impl Keys {
    pub(crate) fn new(his: usize) -> Self {
        Keys {
            slot: vec![0; his],
            used: Vec::new(),
            pages: Vec::new(),
        }
    }

    #[inline(always)]
    pub(crate) fn insert(&mut self, key: u64) {
        self.insert_new(key);
    }

    /// Insert `key`; whether it was not in the set.
    #[inline(always)]
    pub(crate) fn insert_new(&mut self, key: u64) -> bool {
        let hi = (key >> 16) as usize;
        let slot = &mut self.slot[hi];
        let lo = key as u16;
        let single = SINGLE | lo as u32;
        if *slot == single {
            return false;
        }
        if *slot == 0 {
            self.used.push(hi as u32);
            *slot = single;
            return true;
        }
        if *slot & SINGLE != 0 {
            let mut values = [0; 8];
            values[0] = *slot as u16;
            values[1] = lo;
            self.pages.push(Page::Inline { values, len: 2 });
            *slot = self.pages.len() as u32;
            return true;
        }
        self.pages[*slot as usize - 1].insert(lo)
    }

    pub(crate) fn sorted(mut self) -> Vec<u64> {
        self.used.sort_unstable();
        let mut out = Vec::with_capacity(self.used.len());
        for hi in self.used {
            let slot = self.slot[hi as usize];
            let base = (hi as u64) << 16;
            if slot & SINGLE != 0 {
                out.push(base | slot as u16 as u64);
                continue;
            }
            let page = &mut self.pages[slot as usize - 1];
            let bits = match page {
                Page::Inline { values, len } => {
                    let used = &mut values[..*len as usize];
                    used.sort_unstable();
                    out.extend(used.iter().map(|&v| base | v as u64));
                    continue;
                }
                Page::Bitmap(bits) => bits,
            };
            for (w, &b) in bits.iter().enumerate() {
                let mut b = b;
                while b != 0 {
                    out.push(base | (w as u64) << 6 | b.trailing_zeros() as u64);
                    b &= b - 1;
                }
            }
        }
        out
    }
}

/// Call `pc` with `A = acc` (each call to its RTS or `max_cycles`, as [`jennings_core::run_to_rts`])
/// from the state `cpu` and `bus` hold, again and again, until `digest` of the state a call
/// would start from was seen before, `limit` calls ran, or a call loads an address in `volatile`,
/// jams or does not return by its own RTS. `remap` redirects its instructions' accesses ([`jennings_core::Accesses`]);
/// `stopped` is polled after each instruction.
#[allow(clippy::too_many_arguments)]
pub fn orbit<B: Bus>(
    cpu: &mut Cpu,
    bus: &mut B,
    pc: u16,
    acc: u8,
    max_cycles: u64,
    limit: usize,
    remap: Option<&Remap>,
    volatile: &AddrSet,
    mut digest: impl FnMut(&Cpu, &mut B) -> u128,
    mut stopped: impl FnMut() -> bool,
) -> Orbit {
    let mut eng = Walk {
        prev: None,
        accesses: Keys::new(1 << 17),
        edges: Keys::new(1 << 16),
        volatile,
        read_volatile: false,
    };
    let (mut seen, mut end, mut states) = (FxSet::default(), End::Open, 0);
    let mut dev = Vec::new();
    for k in 0..=limit {
        let mut state = digest(cpu, bus);
        if B::DEVICES {
            dev.clear();
            bus.device_state(&mut dev);
            for &b in &dev {
                state = (state ^ b as u128).wrapping_mul(FNV);
            }
            state ^= dev.len() as u128;
        }
        if !seen.insert(state) {
            end = End::Closed;
            break;
        }
        states += 1;
        if k == limit {
            break;
        }
        eng.prev = None;
        let stop = observed_call(cpu, bus, &mut eng, pc, acc, max_cycles, remap, &mut stopped);
        if B::DEVICES && bus.grew() {
            seen.clear();
        }
        let read_volatile = eng.read_volatile | (B::DEVICES && bus.read_input());
        if stop == Stop::Stopped {
            end = End::Stopped;
            break;
        }
        if read_volatile {
            end = End::Volatile;
            break;
        }
        if cpu.jammed {
            end = End::Jam;
            break;
        }
        if stop != Stop::Sp {
            end = match stop {
                Stop::Left => End::Left,
                _ => End::Cycles,
            };
            break;
        }
    }
    Orbit {
        end,
        states,
        accesses: eng.accesses.sorted(),
        edges: eng.edges.sorted(),
    }
}

#[cfg(test)]
mod tests {
    use super::Keys;
    use std::collections::BTreeSet;

    #[test]
    fn sparse_and_dense_keys() {
        let mut keys = Keys::new(1 << 17);
        let mut expected = BTreeSet::new();
        for hi in [131071u64, 0, 65536] {
            for lo in [65535, 64, 63, 0, 1, 64] {
                let key = hi << 16 | lo;
                assert_eq!(keys.insert_new(key), expected.insert(key));
            }
        }
        for key in [0x10000, 0x2ffff, 0x10000] {
            assert_eq!(keys.insert_new(key), expected.insert(key));
        }
        let sparse = keys.clone();
        assert_eq!(
            sparse.sorted(),
            expected.iter().copied().collect::<Vec<_>>()
        );
        for lo in (0..=65535).rev() {
            let key = 65536 << 16 | lo;
            assert_eq!(keys.insert_new(key), expected.insert(key));
            assert!(!keys.insert_new(key));
        }
        assert_eq!(keys.sorted(), expected.into_iter().collect::<Vec<_>>());
    }
}
