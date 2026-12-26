//! The search of a frontier side: over the situations that reach its branch, the changes of
//! entry bits that may send a call the other way, tried in order until one does (see
//! `docs/synth.md`, *Candidates*).

use crate::situations::{reads, Bits, Bounds, Call, Change, Engine, Loads, Source};
use crate::taint::{FxMap, FxSet, REG};
use std::sync::Arc;

/// The tiers searched here, by their numbers in `docs/synth.md` from 0.
pub const TIERS: usize = 4;
/// Why a call that does not take the side is refused.
pub const MISSES: &str = "does not take the side";
/// Why a call that takes it but does not return is.
pub const CYCLES: &str = "does not return within the cycle budget";
/// Why a call that loads a volatile address is.
pub const VOLATILE: &str = "loads a volatile address";
/// Why a call that loads outside the bounds is.
pub const READS: &str = "reads outside the song set";
/// The most groups of refused candidates kept.
const GROUPS: usize = 32;

/// Cubes `(mask, bits)` of byte values.
pub type Cubes = Arc<[(u8, u8)]>;

/// Where a root of a side's condition lies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Place {
    /// At this address.
    Cell(u16),
    /// Where the load at this PC last reads, its address wrapped by the mask.
    Load(u16, u16),
    /// In this register location, if a call is entered with it.
    Register(Option<u32>),
    /// On the stack.
    Stack,
}

/// A root of a side's condition: its place, and whether its value and an address made from it
/// decide the side.
#[derive(Clone, Copy, Debug)]
pub struct Root {
    pub place: Place,
    pub value: bool,
    pub address: bool,
}

/// What a side needs: its roots, the cubes of its one value root's values that take it, or
/// for `related` value roots the first's as the others' values give them, and per value root
/// its deciding bits.
#[derive(Clone, Debug, Default)]
pub struct Need {
    pub roots: Vec<Root>,
    pub cubes: Vec<(u8, u8)>,
    pub related: bool,
    pub masks: Option<Vec<u8>>,
    /// Per load of a value root, the `(base, index)` pairs the song set reads through.
    pub bases: FxMap<u16, Vec<(u32, u32)>>,
}

impl Need {
    fn values(&self) -> impl Iterator<Item = &Root> {
        self.roots.iter().filter(|r| r.value)
    }
}

/// Per byte the values an entry may hold there.
#[derive(Default)]
pub struct Values {
    of: Vec<u32>,
    sets: Vec<[u64; 4]>,
}

impl Values {
    /// Per address of `of` its one-based set of `sets`, 0 for a byte that holds still.
    pub fn new(of: Vec<u32>, sets: Vec<[u64; 4]>) -> Self {
        assert!(of.len() == 0x10000 && of.iter().all(|&k| k as usize <= sets.len()));
        Values { of, sets }
    }

    fn holds(&self, a: u16, v: u8) -> bool {
        match self.of[a as usize] {
            0 => false,
            k => self.sets[k as usize - 1][v as usize >> 6] >> (v & 63) & 1 != 0,
        }
    }

    /// The values but `cur` byte `a` may hold that differ from it in `bits` only, ascending.
    fn within(&self, a: u16, cur: u8, bits: u8) -> impl Iterator<Item = u8> + '_ {
        let near = move |&v: &u8| v != cur && (v ^ cur) & !bits == 0;
        (0..=0xFF).filter(move |v| near(v) && self.holds(a, *v))
    }
}

/// A question asked of [`Values`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Asked {
    Holds(u16, u8),
    Within(u16, u8, u8),
}

/// The bytes a branch reads set from constants, and per situation whether its call does so.
#[derive(Clone)]
pub struct Settled {
    pub reads: Arc<[u16]>,
    pub calls: Arc<[bool]>,
}

/// What one step of a search rests on: the values it was told, and the taints of its branch's
/// way it took, empty where the call sets what the branch reads from constants.
#[derive(Clone, Default)]
pub struct Noted {
    values: Arc<Values>,
    asked: FxSet<Asked>,
    /// The addresses asked whether the bounds leave them alone, each with the answer.
    left: FxMap<u16, bool>,
    taints: FxMap<(usize, u32), Bits>,
    settled: FxMap<(usize, u32), Arc<[u16]>>,
    sources: Vec<Arc<Source>>,
    variable: Arc<Vec<bool>>,
}

impl Noted {
    /// Whether `values`, the bytes `bounds` leaves alone, or a taint of `branch`'s way over `engine`'s variable bytes, differs
    /// from what was noted.
    pub fn stale(
        &self,
        engine: &mut Engine,
        values: &Values,
        bounds: &Bounds,
        branch: u16,
    ) -> bool {
        let old = &self.values;
        let differs = |q: &Asked| match *q {
            Asked::Holds(a, v) => old.holds(a, v) != values.holds(a, v),
            Asked::Within(a, c, b) => !old.within(a, c, b).eq(values.within(a, c, b)),
        };
        let turned = |(&a, &was): (&u16, &bool)| bounds.is(a, Bounds::LEFT) != was;
        if self.asked.iter().any(differs) || self.left.iter().any(turned) {
            return true;
        }
        if self.taints.is_empty() || self.variable == engine.variable {
            return false;
        }
        let now = engine.variable.clone();
        let varied = |a: u16| self.variable[a as usize] != now[a as usize];
        self.taints.iter().any(|(at, bits)| {
            let source = &self.sources[at.0];
            let any = match self.settled.get(at) {
                Some(of) => of.iter().any(|&a| varied(a)),
                None => reads(source, at.1 as usize).any(varied),
            };
            any && engine.bits(source, at.1 as usize, branch) != *bits
        })
    }
}

/// What the search of a side has counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub situations: u64,
    pub keys: u64,
    pub untainted: u64,
    pub candidates: u64,
    pub repeats: u64,
    pub misses: u64,
    pub cycles: u64,
    pub volatile: u64,
    pub reads: u64,
}

/// Refused candidates by the locations they change and what refused them, with their number
/// and the first of them.
pub type Group = (Vec<u32>, String, u64, Vec<Change>);

/// Numbers for distinct values, in order of first sight.
struct Ids<T>(FxMap<Box<[T]>, u32>);

impl<T> Default for Ids<T> {
    fn default() -> Self {
        Ids(FxMap::default())
    }
}

impl<T: Clone + Eq + std::hash::Hash> Ids<T> {
    fn of(&mut self, v: &[T]) -> u32 {
        if let Some(&i) = self.0.get(v) {
            return i;
        }
        let i = self.0.len() as u32;
        self.0.insert(v.into(), i);
        i
    }
}

/// Where the search of one source stands.
struct Hunt {
    source: Arc<Source>,
    settled: Option<Settled>,
    /// Per register location, the values calls are entered with, ascending.
    entered: FxMap<u32, Vec<u8>>,
    calls: Vec<u32>,
    /// Per situation, the current tier's candidates.
    tries: Vec<Vec<Box<[Change]>>>,
    tier: usize,
    rank: usize,
    next: usize,
    changes: Ids<Change>,
    holding: Ids<(u32, u8)>,
    seen: FxSet<(u32, u32)>,
    alike: FxSet<(u32, u32)>,
}

/// The search of one side, over sources one after another.
pub struct Search {
    pub side: (u16, u16),
    pub need: Need,
    keys: FxSet<Box<[(i32, i32, i64)]>>,
    pub counts: Counts,
    pub groups: Vec<Group>,
    /// Per tier, the candidates proposed, where it proposed for any situation.
    pub proposed: [Option<u64>; TIERS],
    /// The addresses asked about that a situation's call stores before it reads them.
    pub overwritten: Vec<u16>,
    pub noted: Noted,
    /// The addresses calls were refused for loading.
    pub unread: FxSet<u16>,
    bounds: Option<Arc<Bounds>>,
    hunt: Option<Hunt>,
}

/// What a change may be made to: the engine's situation, the values its bytes and registers
/// may hold, and the notes of what was asked.
struct Domain<'a> {
    engine: &'a Engine,
    values: &'a Values,
    entered: &'a FxMap<u32, Vec<u8>>,
    asked: &'a mut FxSet<Asked>,
}

impl Domain<'_> {
    fn holds(&mut self, a: u16, v: u8) -> bool {
        self.asked.insert(Asked::Holds(a, v));
        self.values.holds(a, v)
    }

    fn within(&mut self, a: u16, cur: u8, bits: u8) -> Vec<u8> {
        self.asked.insert(Asked::Within(a, cur, bits));
        self.values.within(a, cur, bits).collect()
    }

    /// The changes of register location `loc` to the values `ok` calls are entered with.
    fn register(&self, loc: u32, ok: impl Fn(u8) -> bool) -> Vec<Change> {
        let cur = self.engine.value(loc);
        let mask = if loc <= REG + 2 { 0xFF } else { 1 };
        let of = self.entered.get(&loc).map_or(&[][..], |v| &v[..]);
        let kept = of.iter().filter(|&&v| v != cur && ok(v));
        kept.map(|&v| (loc, mask, v)).collect()
    }

    /// The change setting `loc`'s `mask` bits to `bits`, where it may hold that.
    fn set(&mut self, loc: u32, mask: u8, bits: u8) -> Vec<Change> {
        if loc >= REG {
            return self.register(loc, |v| v & mask == bits);
        }
        let cur = self.engine.value(loc);
        let v = cur & !mask | bits;
        let may = self.within(loc as u16, cur, mask).contains(&v);
        may.then_some((loc, mask, v)).into_iter().collect()
    }

    /// Each bit of `bits` of `loc` flipped alone, then all of them, where it may hold that.
    fn flips(&mut self, loc: u32, bits: u8) -> Vec<Change> {
        if loc >= REG {
            return self.register(loc, |_| true);
        }
        let cur = self.engine.value(loc);
        let may = self.within(loc as u16, cur, bits);
        let alone = (0..8).map(|i| 1u8 << i).filter(|f| bits & f != 0);
        let all = (!bits.is_power_of_two()).then_some(bits);
        let flips = alone.chain(all).filter(|f| may.contains(&(cur ^ f)));
        flips.map(|f| (loc, f, cur ^ f)).collect()
    }

    /// Every value `loc` may hold but its own.
    fn every(&mut self, loc: u32) -> Vec<Change> {
        if loc >= REG {
            return self.register(loc, |_| true);
        }
        let cur = self.engine.value(loc);
        let may = self.within(loc as u16, cur, 0xFF);
        may.into_iter().map(|v| (loc, 0xFF, v)).collect()
    }

    /// Whether `loc` may be set to `v`.
    fn may(&mut self, loc: u32, v: u32) -> bool {
        let Ok(v) = u8::try_from(v) else { return false };
        if v == self.engine.value(loc) {
            return true;
        }
        match loc >= REG {
            true => !self.register(loc, |x| x == v).is_empty(),
            false => self.holds(loc as u16, v),
        }
    }
}

/// The location `root` holds its value at in `call`.
fn place(root: &Root, call: Call) -> Option<u32> {
    match root.place {
        Place::Cell(a) => Some(a as u32),
        Place::Load(pc, _) => call.loaded(pc).map(u32::from),
        Place::Register(loc) => loc,
        Place::Stack => None,
    }
}

/// `loc` where `call` reads the value it is entered with.
fn unwritten(loc: Option<u32>, call: Call) -> Option<u32> {
    loc.filter(|&l| l >= REG || call.writer(l as u16).is_none())
}

/// The first value root's cubes for the others' values.
pub trait Cover {
    type Error;
    fn cover(&mut self, others: &[u8]) -> Result<Cubes, Self::Error>;
}

fn meets(v: u8, cubes: &[(u8, u8)]) -> bool {
    cubes.iter().any(|&(m, b)| v & m == b)
}

/// The candidates of one situation, each the changes it makes at once.
type Candidates = Vec<Box<[Change]>>;

/// A situation and the changes with which its call takes the side and returns.
pub type Taker = (u32, Box<[Change]>);

fn alone(changes: Vec<Change>) -> impl Iterator<Item = Box<[Change]>> {
    changes.into_iter().map(|c| Box::from([c]))
}

/// The first value root set to each cube of its cover, the others as they are.
fn solved<C: Cover>(
    need: &Need,
    call: Call,
    d: &mut Domain,
    c: &mut C,
) -> Result<Candidates, C::Error> {
    let at: Vec<_> = need
        .values()
        .map(|r| unwritten(place(r, call), call))
        .collect();
    let Some(&Some(first)) = at.first() else {
        return Ok(Vec::new());
    };
    let related: Cubes;
    let cubes = if need.related {
        let Some(at) = at[1..].iter().copied().collect::<Option<Vec<u32>>>() else {
            return Ok(Vec::new());
        };
        let others: Vec<u8> = at.iter().map(|&l| d.engine.value(l)).collect();
        related = c.cover(&others)?;
        &related[..]
    } else {
        &need.cubes[..]
    };
    Ok(cubes
        .iter()
        .flat_map(|&(m, b)| alone(d.set(first, m, b)))
        .collect())
}

/// For one load root, each index the song set reads its table at, set at an address root,
/// with the entry it reaches set to a cube of the cover where it is not in it already.
fn indexed(need: &Need, call: Call, d: &mut Domain) -> Candidates {
    let mut roots = need.values();
    let (Some(root), None) = (roots.next(), roots.next()) else {
        return Vec::new();
    };
    let Place::Load(pc, wrap) = root.place else {
        return Vec::new();
    };
    let pairs = need.bases.get(&pc).map_or(&[][..], |p| &p[..]);
    let here = place(root, call);
    let entry = |b: u32, i: u32| (b + i) & wrap as u32;
    let now: Vec<u32> = (pairs.iter().filter(|p| Some(entry(p.0, p.1)) == here))
        .map(|p| p.0)
        .collect();
    let mut out = Vec::new();
    for ar in need.roots.iter().filter(|r| r.address) {
        let Some(at) = unwritten(place(ar, call), call) else {
            continue;
        };
        let cur = d.engine.value(at) as u32;
        for &(b, i) in pairs {
            let to = entry(b, i);
            if !now.contains(&b)
                || Some(to) == here
                || !d.may(at, i)
                || call.writer(to as u16).is_some()
            {
                continue;
            }
            let index = (i != cur).then_some((at, 0xFF, i as u8));
            let held = d.engine.value(to);
            if meets(held, &need.cubes) {
                out.extend(index.map(|c| Box::from([c])));
                continue;
            }
            for &(m, bits) in &need.cubes {
                let v = held & !m | bits;
                if v != held && d.holds(to as u16, v) {
                    out.push(index.into_iter().chain([(to, m, v)]).collect());
                }
            }
        }
    }
    out
}

/// For load roots of one index, each index the song set reads every one's table at, set at an
/// address root, where the entries it reaches are in the relation's cover.
fn alike<C: Cover>(
    need: &Need,
    call: Call,
    d: &mut Domain,
    c: &mut C,
) -> Result<Candidates, C::Error> {
    let mut tables: Vec<(u32, u32)> = Vec::new();
    let mut common: Option<Vec<u32>> = None;
    for root in need.values() {
        let (Place::Load(pc, wrap), Some(here)) = (root.place, place(root, call)) else {
            return Ok(Vec::new());
        };
        let wrap = wrap as u32;
        let pairs = need.bases.get(&pc).map_or(&[][..], |p| &p[..]);
        let mut now = pairs.iter().filter(|p| (p.0 + p.1) & wrap == here);
        let Some(&(b, _)) = now.next() else {
            return Ok(Vec::new());
        };
        if now.any(|p| p.0 != b) {
            return Ok(Vec::new());
        }
        let of = pairs.iter().filter(|p| p.0 == b).map(|p| p.1);
        common = Some(match common {
            None => of.collect(),
            Some(had) => of.filter(|i| had.contains(i)).collect(),
        });
        tables.push((b, wrap));
    }
    let mut out = Vec::new();
    for ar in need.roots.iter().filter(|r| r.address) {
        let Some(at) = unwritten(place(ar, call), call) else {
            continue;
        };
        let cur = d.engine.value(at) as u32;
        for &i in common.iter().flatten() {
            if i == cur || !d.may(at, i) {
                continue;
            }
            let entries: Vec<u32> = tables.iter().map(|&(b, wrap)| (b + i) & wrap).collect();
            if entries.iter().any(|&e| call.writer(e as u16).is_some()) {
                continue;
            }
            let held: Vec<u8> = entries.iter().map(|&e| d.engine.value(e)).collect();
            if meets(held[0], &c.cover(&held[1..])?) {
                out.push(Box::from([(at, 0xFF, i as u8)]));
            }
        }
    }
    Ok(out)
}

/// Each other value root of a relation over its values where the first, as it is, is in the
/// cover they give.
fn others<C: Cover>(
    need: &Need,
    call: Call,
    d: &mut Domain,
    c: &mut C,
) -> Result<Candidates, C::Error> {
    let at: Option<Vec<u32>> = need
        .values()
        .map(|r| unwritten(place(r, call), call))
        .collect();
    let Some(at) = at.filter(|at| need.related && at.len() > 1) else {
        return Ok(Vec::new());
    };
    let held: Vec<u8> = at.iter().map(|&l| d.engine.value(l)).collect();
    let mut out = Vec::new();
    for k in 1..at.len() {
        for change in d.every(at[k]) {
            let mut key = held[1..].to_vec();
            key[k - 1] = change.2;
            if meets(held[0], &c.cover(&key)?) {
                out.push(Box::from([change]));
            }
        }
    }
    Ok(out)
}

/// Each location of `bits` set to each cube of a single value root whose mask its bits hold.
fn passed(need: &Need, bits: &Bits, d: &mut Domain) -> Candidates {
    if need.related {
        return Vec::new();
    }
    let mut out = Vec::new();
    for &(loc, b) in bits.iter() {
        for &(m, v) in need.cubes.iter().filter(|c| c.0 != 0 && b & c.0 == c.0) {
            out.extend(alone(d.set(loc, m, v)));
        }
    }
    out
}

/// What a source's situations of a side are taken by: the instructions one accesses data at,
/// and the addresses [`Search::overwritten`] looks at.
pub struct Reach<'a> {
    pub pcs: &'a [u16],
    pub chain: &'a [u16],
}

impl Search {
    /// The search of `side`, nothing tried.
    pub fn new(side: (u16, u16)) -> Self {
        Search {
            side,
            need: Need::default(),
            keys: FxSet::default(),
            counts: Counts::default(),
            groups: Vec::new(),
            proposed: [None; TIERS],
            overwritten: Vec::new(),
            noted: Noted::default(),
            unread: FxSet::default(),
            bounds: None,
            hunt: None,
        }
    }

    /// This search as it stands between two sources, what its last step rests on left out.
    pub fn snapshot(&self) -> Self {
        Search {
            need: self.need.clone(),
            keys: self.keys.clone(),
            groups: self.groups.clone(),
            overwritten: self.overwritten.clone(),
            noted: Noted::default(),
            unread: self.unread.clone(),
            bounds: None,
            hunt: None,
            ..*self
        }
    }

    /// Start a step: what it rests on noted anew, or beside `noted`, what the steps it goes on
    /// from rest on.
    pub fn begin(
        &mut self,
        engine: &Engine,
        values: Arc<Values>,
        bounds: Arc<Bounds>,
        noted: Option<Noted>,
    ) {
        self.bounds = Some(bounds);
        self.noted = noted.unwrap_or_default();
        (self.noted.values, self.noted.variable) = (values, engine.variable.clone());
    }

    /// Per situation of `calls` of `source`, per value root its location (-1 where none), the
    /// instruction that last stores it before the call reads it (-1 where none does) and what
    /// decides there: the situation itself where one does, else its deciding bits' values.
    pub fn key(need: &Need, source: &Source, k: u32) -> Box<[(i32, i32, i64)]> {
        let call = source.call(k as usize);
        let root = |(i, r): (usize, &Root)| {
            let Some(loc) = place(r, call) else {
                return (-1, -1, -1);
            };
            let writer = (loc < REG).then(|| call.writer(loc as u16)).flatten();
            let mask = need
                .masks
                .as_ref()
                .map_or(0xFF, |m| m.get(i).copied().unwrap_or(0xFF));
            let held = || (source.value(k as usize, loc) & mask) as i64;
            let decides = writer.map_or_else(held, |_| k as i64);
            (loc as i32, writer.map_or(-1, i32::from), decides)
        };
        need.values().enumerate().map(root).collect()
    }

    /// Search `source` next: its situations not seen before, one per [`Search::key`].
    pub fn start(
        &mut self,
        source: Arc<Source>,
        reach: Reach,
        settled: Option<Settled>,
        entered: FxMap<u32, Vec<u8>>,
    ) {
        let reaching = source.reaching(reach.pcs, self.side.0);
        self.counts.situations += reaching.len() as u64;
        let mut calls = Vec::new();
        for k in reaching {
            if self.keys.insert(Search::key(&self.need, &source, k)) {
                calls.push(k);
            }
        }
        self.counts.keys += calls.len() as u64;
        for &a in reach.chain {
            let stores = |&k: &u32| source.call(k as usize).writer(a).is_some();
            if !self.overwritten.contains(&a) && calls.iter().any(stores) {
                self.overwritten.push(a);
            }
        }
        self.noted.sources.push(source.clone());
        self.hunt = Some(Hunt {
            source,
            settled,
            entered,
            tries: vec![Vec::new(); calls.len()],
            calls,
            tier: 0,
            rank: 0,
            next: 0,
            changes: Ids::default(),
            holding: Ids::default(),
            seen: FxSet::default(),
            alike: FxSet::default(),
        });
    }

    /// The situations of the source searched, by number.
    pub fn calls(&self) -> &[u32] {
        self.hunt.as_ref().map_or(&[], |h| &h.calls)
    }

    /// Whether `changes` were a candidate of situation `k` of the source searched.
    pub fn tried(&mut self, k: u32, changes: &[Change]) -> bool {
        let hunt = self.hunt.as_mut().expect("a source searched");
        hunt.changes
            .0
            .get(changes)
            .is_some_and(|&c| hunt.seen.contains(&(k, c)))
    }

    /// The next candidate, with its situation, whose call takes the side and returns: tier by
    /// tier each situation's first candidate before any's second, a situation's candidates of
    /// a tier made when its first is due. One whose call loads outside the bounds is refused
    /// here, unless `misread` asks for those too or the bounds leave alone each byte so loaded,
    /// it holds its image value and it is read through a base of its instruction's. None once
    /// the tiers are through.
    pub fn next<C: Cover>(
        &mut self,
        engine: &mut Engine,
        cover: &mut C,
        misread: bool,
    ) -> Result<Option<Taker>, C::Error> {
        let Some(mut h) = self.hunt.take() else {
            return Ok(None);
        };
        let got = self.go(&mut h, engine, cover, misread);
        self.hunt = Some(h);
        got
    }

    fn go<C: Cover>(
        &mut self,
        h: &mut Hunt,
        engine: &mut Engine,
        cover: &mut C,
        misread: bool,
    ) -> Result<Option<Taker>, C::Error> {
        while h.tier < TIERS {
            while h.next < h.calls.len() {
                let i = h.next;
                if h.rank == 0 {
                    h.tries[i] = self.propose(h, i, engine, cover)?;
                }
                h.next += 1;
                let Some(changes) = h.tries[i].get(h.rank) else {
                    continue;
                };
                engine.enter(&h.source, h.calls[i] as usize);
                self.counts.candidates += 1;
                let changes = changes.clone();
                match engine.way(&changes, self.side) {
                    (true, true) => {
                        if self.screen(&changes, engine, misread) {
                            return Ok(Some((h.calls[i], changes)));
                        }
                    }
                    (true, false) => {
                        self.counts.cycles += 1;
                        self.refused(&changes, CYCLES);
                    }
                    _ => {
                        self.counts.misses += 1;
                        self.refused(&changes, MISSES);
                    }
                }
            }
            (h.rank, h.next) = (h.rank + 1, 0);
            if h.tries.iter().all(|t| t.len() <= h.rank) {
                (h.tier, h.rank) = (h.tier + 1, 0);
            }
        }
        Ok(None)
    }

    /// [`Search::screen`] for situation `k` of the source searched.
    pub fn screened(
        &mut self,
        k: u32,
        changes: &[Change],
        engine: &mut Engine,
        misread: bool,
    ) -> bool {
        let source = &self.hunt.as_ref().expect("a source searched").source;
        engine.enter(source, k as usize);
        self.screen(changes, engine, misread)
    }

    /// Whether the call of `changes`, which takes the side and returns, may be accepted by its
    /// loads, else refused.
    fn screen(&mut self, changes: &[Change], engine: &mut Engine, misread: bool) -> bool {
        let bounds = self.bounds.clone().expect("a step begun");
        let bad = match engine.loads(changes, &bounds) {
            Loads::Within => return true,
            Loads::Volatile => {
                self.counts.volatile += 1;
                self.refused(changes, VOLATILE);
                return false;
            }
            Loads::Outside(bad) => bad,
        };
        let mut left = |a: u16| {
            let left = bounds.is(a, Bounds::LEFT);
            self.noted.left.insert(a, left);
            let changed = changes.iter().any(|c| c.0 == a as u32);
            left && !changed && engine.value(a as u32) == bounds.image[a as usize]
        };
        if misread || bad.iter().all(|&a| left(a)) && engine.based(changes, &bad, &bounds) {
            return true;
        }
        self.counts.reads += 1;
        self.unread.extend(bad);
        self.refused(changes, READS);
        false
    }

    /// Count `changes`, refused for `why`, in their group.
    pub fn refused(&mut self, changes: &[Change], why: &str) {
        let same = |g: &&mut Group| {
            g.1 == why
                && g.0.len() == changes.len()
                && g.0.iter().zip(changes).all(|e| *e.0 == e.1 .0)
        };
        if let Some(g) = self.groups.iter_mut().find(same) {
            g.2 += 1;
        } else if self.groups.len() < GROUPS {
            let locs = changes.iter().map(|c| c.0).collect();
            self.groups.push((locs, why.into(), 1, changes.to_vec()));
        }
    }

    /// The entry bits the branch's way depends on in situation `k`, noted.
    fn taint(&mut self, h: &Hunt, k: u32, engine: &mut Engine) -> Bits {
        let at = (self.noted.sources.len() - 1, k);
        if let Some(bits) = self.noted.taints.get(&at) {
            return bits.clone();
        }
        let settled = h.settled.as_ref().filter(|s| s.calls[k as usize]);
        let bits = match settled {
            Some(s) => {
                self.noted.settled.insert(at, s.reads.clone());
                Box::default()
            }
            None => engine.bits(&h.source, k as usize, self.side.0),
        };
        self.noted.taints.insert(at, bits.clone());
        bits
    }

    /// The candidates of the current tier for situation `i` of those searched, less those
    /// tried there and those another with the same values of the bits deciding the branch had.
    fn propose<C: Cover>(
        &mut self,
        h: &mut Hunt,
        i: usize,
        engine: &mut Engine,
        cover: &mut C,
    ) -> Result<Candidates, C::Error> {
        let k = h.calls[i];
        let mut bits = match h.tier {
            1 | 3 => Some(self.taint(h, k, engine)),
            _ => None,
        };
        engine.enter(&h.source, k as usize);
        let call = h.source.call(k as usize);
        let mut d = Domain {
            engine,
            values: &self.noted.values,
            entered: &h.entered,
            asked: &mut self.noted.asked,
        };
        let need = &self.need;
        let mut all = match (h.tier, &bits) {
            (0, _) => {
                let mut out = solved(need, call, &mut d, cover)?;
                out.extend(match need.related {
                    true if need.values().count() > 1 => alike(need, call, &mut d, cover)?,
                    _ => indexed(need, call, &mut d),
                });
                out
            }
            (1, Some(bits)) => {
                self.counts.untainted += bits.is_empty() as u64;
                let flips = bits.iter().flat_map(|&(loc, b)| alone(d.flips(loc, b)));
                flips.collect()
            }
            (2, _) => others(need, call, &mut d, cover)?,
            (_, Some(bits)) => passed(need, bits, &mut d),
            (_, None) => Vec::new(),
        };
        let ids: Vec<u32> = all.iter().map(|c| h.changes.of(c)).collect();
        let mut fresh = ids.iter().map(|&c| !h.seen.contains(&(k, c)));
        let mut keep: Vec<bool> = fresh.by_ref().collect();
        if h.tier > 0 && keep.contains(&true) {
            let bits = match bits.take() {
                Some(b) => b,
                None => self.taint(h, k, engine),
            };
            engine.enter(&h.source, k as usize);
            let held = |&(loc, b): &(u32, u8)| (loc, engine.value(loc) & b);
            let held = h.holding.of(&bits.iter().map(held).collect::<Vec<_>>());
            for (keep, &c) in keep.iter_mut().zip(&ids).filter(|e| *e.0) {
                *keep = !h.alike.contains(&(held, c));
                self.counts.repeats += !*keep as u64;
            }
            h.alike
                .extend(ids.iter().zip(&keep).filter(|e| *e.1).map(|e| (held, *e.0)));
        }
        h.seen.extend(ids.iter().map(|&c| (k, c)));
        let mut at = keep.iter();
        all.retain(|_| *at.next().unwrap());
        *self.proposed[h.tier].get_or_insert(0) += all.len() as u64;
        Ok(all)
    }
}
