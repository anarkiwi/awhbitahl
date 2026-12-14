//! Each opcode's data flow as the taint reads it, from cloudchaymber-sem (read off the
//! lifter's P-Code templates, as the core is generated from them).

use std::sync::LazyLock;

pub(crate) use cloudchaymber_sem::{BitRule, Kind};

/// An opcode's data flow over symbols: bit `r < 16` register `r`, 16/17 operand bytes 1/2,
/// `20 + k` the byte of load `k`. `outs` maps a register, `16 + k` store `k`'s byte or 31 a
/// branch's condition to its inputs; `load_addr`/`store_addr` give each access's address inputs;
/// `vals` is `outs` with each load depending only on the bytes it reads, not its address;
/// `bits` how each source's bits reach each output's (cloudchaymber-sem's bit rules).
pub(crate) struct Flow {
    pub kind: Kind,
    pub len: u8,
    pub outs: &'static [(u8, u32)],
    pub load_addr: &'static [u32],
    pub store_addr: &'static [u32],
    pub vals: &'static [(u8, u32)],
    pub bits: &'static [BitRule],
}

/// Every opcode's [`Flow`].
pub(crate) static FLOW: LazyLock<Vec<Flow>> = LazyLock::new(|| {
    cloudchaymber_sem::table()
        .iter()
        .map(|s| Flow {
            kind: s.kind,
            len: s.len,
            outs: &s.outs,
            load_addr: &s.load_addr,
            store_addr: &s.store_addr,
            vals: &s.vals,
            bits: &s.bits,
        })
        .collect()
});

#[cfg(test)]
mod tests {
    use super::*;
    use jennings_core::device::timing;

    #[test]
    fn the_table_makes_the_accesses_the_core_makes() {
        for op in 0..=255u8 {
            let (t, f) = (timing(op), &FLOW[op as usize]);
            if t.n == 0 || !matches!(f.kind, Kind::Next) {
                continue;
            }
            let data = f.load_addr.len() + f.store_addr.len();
            assert_eq!(t.at.len(), data, "{op:02X}");
            assert!(t.at.iter().all(|&c| c < t.n), "{op:02X}");
            assert_eq!(
                t.writes.count_ones() as usize,
                f.store_addr.len() + t.rmw as usize,
                "{op:02X}"
            );
        }
    }
}
