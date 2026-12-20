//! Whole-RAM orbit fingerprints over the plain bus.

use jennings_core::{Bus, FlatMemory, RamBus};

pub(crate) struct Pages<'a> {
    ram: RamBus<'a>,
    dirty: [u64; 4],
    hashes: [u128; 256],
    state: u128,
}

impl<'a> Pages<'a> {
    pub(crate) fn new(ram: RamBus<'a>) -> Self {
        Self {
            ram,
            dirty: [u64::MAX; 4],
            hashes: [0; 256],
            state: 0,
        }
    }

    /// Each digest includes its page bounds, so swapping pages changes the state.
    pub(crate) fn digest(&mut self, mem: &FlatMemory) -> u128 {
        for (i, word) in self.dirty.iter_mut().enumerate() {
            while *word != 0 {
                let page = i * 64 + word.trailing_zeros() as usize;
                *word &= *word - 1;
                let lo = (page as u32) << 8;
                let hash = mem.digest([(lo, lo + 256)]);
                self.state ^= self.hashes[page] ^ hash;
                self.hashes[page] = hash;
            }
        }
        self.state
    }
}

impl Bus for Pages<'_> {
    #[inline(always)]
    fn read(&mut self, addr: u16) -> u8 {
        self.ram.read(addr)
    }

    #[inline(always)]
    fn load(&mut self, addr: u16) -> u8 {
        self.ram.load(addr)
    }

    #[inline(always)]
    fn write(&mut self, addr: u16, v: u8) {
        if self.ram.read(addr) != v {
            let page = (addr >> 8) as usize;
            self.dirty[page / 64] |= 1 << (page % 64);
            self.ram.write(addr, v);
        }
    }
}
