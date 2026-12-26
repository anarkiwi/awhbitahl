//! The search of frontier sides for Python (`awhbitahl_core::search`).

use std::sync::Arc;

use awhbitahl_core::search::{
    Cover, Cubes, Need, Noted, Place, Reach, Root, Search, Settled, Values,
};
use awhbitahl_core::situations::{Bounds, Change, Engine, Regs, Source};
use awhbitahl_core::taint::FxMap;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

use crate::PyCensus;

fn whole(image: &[u8]) -> PyResult<&[u8; 0x10000]> {
    let short = |_| PyValueError::new_err("an image is the whole address space");
    image.try_into().map_err(short)
}

fn mask(of: &[u8]) -> Vec<bool> {
    of.iter().map(|&b| b != 0).collect()
}

/// Entry states of one routine's calls: ``Situations.of_census(image, census, pc, max_cycles)``
/// the first call of each class of ``census``, whose calls started from ``image``, or
/// ``Situations.of_entries(entries, pc, max_cycles)`` the ``(memory, (x, y, p))`` of ``entries``;
/// each with the accesses and instructions of its call.
#[pyclass(module = "awhbitahl._native", name = "Situations", frozen)]
pub struct PySituations(Arc<Source>);

impl PySituations {
    fn at(&self, k: usize) -> PyResult<usize> {
        if k < self.0.len() {
            return Ok(k);
        }
        Err(PyIndexError::new_err("no such situation"))
    }
}

#[pymethods]
impl PySituations {
    #[staticmethod]
    fn of_census(
        py: Python<'_>,
        image: &[u8],
        census: &Bound<'_, PyCensus>,
        pc: u16,
        max_cycles: u64,
    ) -> PyResult<Self> {
        let (base, census) = (Box::new(*whole(image)?), census.borrow());
        let census = &census.0;
        let got = py.detach(|| Source::of_census(base, census, pc, max_cycles));
        Ok(PySituations(Arc::new(got)))
    }

    #[staticmethod]
    fn of_entries(
        entries: Vec<(Bound<'_, PyBytes>, Regs)>,
        pc: u16,
        max_cycles: u64,
    ) -> PyResult<Self> {
        let mut of = Vec::with_capacity(entries.len());
        for (m, r) in &entries {
            of.push((whole(m.as_bytes())?, *r));
        }
        let got = Source::of_entries(of, pc, max_cycles);
        Ok(PySituations(Arc::new(got)))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The memory of situation ``k``.
    fn memory<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.0.memory(self.at(k)?)[..]))
    }

    /// The ``(x, y, p)`` situation ``k`` is entered with.
    fn regs(&self, k: usize) -> PyResult<(u8, u8, u8)> {
        let [x, y, p] = self.0.regs(self.at(k)?);
        Ok((x, y, p))
    }

    /// The values of the locations ``locs`` in situation ``k``.
    fn peek(&self, k: usize, locs: Vec<u32>) -> PyResult<Vec<u32>> {
        let k = self.at(k)?;
        Ok(locs.iter().map(|&l| self.0.value(k, l) as u32).collect())
    }

    /// ``(pcs, store, addr, ends)``: the calls' accesses in order, call after call, as
    /// little-endian uint16, bool and uint16, and where each call's end as uint64.
    #[allow(clippy::type_complexity)]
    fn accesses<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    ) {
        let words = |v: &[u16]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let ends = self.0.ends.iter().flat_map(|&e| (e as u64).to_le_bytes());
        let store: Vec<u8> = self.0.store.iter().map(|&s| s as u8).collect();
        (
            PyBytes::new(py, &words(&self.0.pcs)),
            PyBytes::new(py, &store),
            PyBytes::new(py, &words(&self.0.addr)),
            PyBytes::new(py, &ends.collect::<Vec<u8>>()),
        )
    }

    /// The situations whose call accesses data at one of ``pcs``, or with none given,
    /// executes ``branch``.
    fn reaching(&self, pcs: Vec<u16>, branch: u16) -> Vec<u32> {
        self.0.reaching(&pcs, branch)
    }

    /// Per situation of ``calls``, what makes it one of its own for ``need``
    /// (``awhbitahl_core::search::Search::key``).
    fn keys<'py>(
        &self,
        py: Python<'py>,
        need: &PyNeed,
        calls: Vec<u32>,
    ) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        let key = |&k: &u32| {
            self.at(k as usize)?;
            PyTuple::new(py, Search::key(&need.need, &self.0, k).iter().copied())
        };
        calls.iter().map(key).collect()
    }
}

/// Per address the little-endian uint32 of ``of``, each at most ``rows``.
fn rows_of(of: &[u8], rows: usize) -> PyResult<Vec<u32>> {
    let of: Vec<u32> = (of.as_chunks().0.iter())
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    if of.len() != 0x10000 || of.iter().any(|&k| k as usize > rows) {
        return Err(PyValueError::new_err("one row of the sets per address"));
    }
    Ok(of)
}

/// ``Values(of, sets)``: per address the one-based row of ``sets`` (32-byte little-endian value
/// bitsets) an entry's byte may hold, 0 for a byte that holds still; ``of`` uint32.
#[pyclass(module = "awhbitahl._native", name = "Values", frozen)]
pub struct PyValues(Arc<Values>);

#[pymethods]
impl PyValues {
    #[new]
    fn new(of: &[u8], sets: &[u8]) -> PyResult<Self> {
        let words = |s: &[u8; 32]| {
            let (w, _) = s.as_chunks::<8>();
            std::array::from_fn(|i| u64::from_le_bytes(w[i]))
        };
        let sets: Vec<[u64; 4]> = sets.as_chunks().0.iter().map(words).collect();
        let of = rows_of(of, sets.len())?;
        Ok(PyValues(Arc::new(Values::new(of, sets))))
    }
}

/// ``Bounds(marks, of, reach, image, bases)``: where calls may load. ``marks`` a byte of the class's
/// flags per address, ``of`` per instruction the one-based row of ``reach`` its loads keep to
/// as uint32 (0 for none), ``reach`` lists of addresses, ``image`` the song set's image,
/// ``bases`` ``{instruction: bases}`` the song set reads through.
#[pyclass(module = "awhbitahl._native", name = "Bounds", frozen)]
pub struct PyBounds(Arc<Bounds>);

#[pymethods]
impl PyBounds {
    #[classattr]
    const VOLATILE: u8 = Bounds::VOLATILE;
    #[classattr]
    const STORABLE: u8 = Bounds::STORABLE;
    #[classattr]
    const CONSTANT: u8 = Bounds::CONSTANT;
    #[classattr]
    const MET: u8 = Bounds::MET;
    #[classattr]
    const LEFT: u8 = Bounds::LEFT;
    #[classattr]
    const NAMED: u8 = Bounds::NAMED;

    #[new]
    fn new(
        marks: &[u8],
        of: &[u8],
        reach: Vec<Vec<u16>>,
        image: &[u8],
        bases: std::collections::HashMap<u16, Vec<u16>>,
    ) -> PyResult<Self> {
        let of = rows_of(of, reach.len())?;
        Ok(PyBounds(Arc::new(Bounds {
            marks: whole(marks)?.to_vec(),
            of,
            reach: reach.into_iter().map(|r| r.into_iter().collect()).collect(),
            image: Box::new(*whole(image)?),
            bases: bases.into_iter().collect(),
        })))
    }
}

/// ``Engine(pc, max_cycles)``: runs calls of ``pc`` from situations with some bytes changed.
#[pyclass(module = "awhbitahl._native", name = "Engine")]
pub struct PyEngine(Engine);

#[pymethods]
impl PyEngine {
    #[new]
    fn new(pc: u16, max_cycles: u64) -> Self {
        PyEngine(Engine::new(pc, max_cycles))
    }

    /// The calls run with changes made.
    #[getter]
    fn ways(&self) -> u64 {
        self.0.ways
    }

    /// The calls learned for the taint of their branches.
    #[getter]
    fn learned(&self) -> u64 {
        self.0.learned
    }

    /// Take the bytes of the bool mask ``variable`` as those an entry may vary.
    fn vary(&mut self, variable: &[u8]) -> PyResult<()> {
        if variable.len() != 0x10000 {
            return Err(PyValueError::new_err("a mask of the address space"));
        }
        self.0.vary(mask(variable));
        Ok(())
    }

    /// ``(taken, returned)``: whether the call of situation ``k`` of ``source`` with
    /// ``changes`` made goes from ``side[0]`` to ``side[1]``, and whether it returns.
    fn way(
        &mut self,
        source: &PySituations,
        k: usize,
        changes: Vec<Change>,
        side: (u16, u16),
    ) -> PyResult<(bool, bool)> {
        self.0.enter(&source.0, source.at(k)?);
        Ok(self.0.way(&changes, side))
    }

    /// The address the instruction at ``site`` next loads its data from after first loading
    /// ``a`` in the call of situation ``k`` of ``source`` with ``changes`` made, or None;
    /// ``indirect``: its first two loads are its pointer's.
    #[allow(clippy::too_many_arguments)]
    fn after(
        &mut self,
        source: &PySituations,
        k: usize,
        changes: Vec<Change>,
        site: u16,
        a: u16,
        indirect: bool,
    ) -> PyResult<Option<u16>> {
        self.0.enter(&source.0, source.at(k)?);
        Ok(self.0.after(&changes, site, a, indirect))
    }

    /// Whether the call of situation ``k`` of ``source`` with ``changes`` made takes ``side``,
    /// returns, and each of its loads at ``pcs`` reads where ``bounds`` has it reach.
    fn lands(
        &mut self,
        source: &PySituations,
        k: usize,
        changes: Vec<Change>,
        side: (u16, u16),
        pcs: Vec<u16>,
        bounds: &PyBounds,
    ) -> PyResult<bool> {
        self.0.enter(&source.0, source.at(k)?);
        Ok(self.0.lands(&changes, side, &pcs, &bounds.0))
    }

    /// ``{loc: bits}``: the entry bits the way from ``branch`` depends on, by data and
    /// address, in the call of situation ``k`` of ``source``.
    fn bits<'py>(
        &mut self,
        py: Python<'py>,
        source: &PySituations,
        k: usize,
        branch: u16,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for &(loc, bits) in self.0.bits(&source.0, source.at(k)?, branch).iter() {
            out.set_item(loc, bits)?;
        }
        Ok(out)
    }
}

/// ``Need(roots, cubes, relation, masks, bases)``: what a side needs. ``roots`` ``(kind, at,
/// wrap, value, address)`` with ``kind`` ``"cell"`` (at an address), ``"load"`` (of the load
/// at a PC, its address wrapped by ``wrap``), ``"register"`` (a register location or None) or
/// ``"stack"``; ``relation`` a mapping from the other value roots' values to the first's
/// ``cubes``, or None; ``bases`` ``{load: [(base, index)]}``, ascending.
#[pyclass(module = "awhbitahl._native", name = "Need", frozen)]
pub struct PyNeed {
    need: Need,
    relation: Option<Py<PyAny>>,
}

#[pymethods]
impl PyNeed {
    #[new]
    #[allow(clippy::type_complexity)]
    fn new(
        roots: Vec<(String, Option<u32>, u16, bool, bool)>,
        cubes: Vec<(u8, u8)>,
        relation: Option<Py<PyAny>>,
        masks: Option<Vec<u8>>,
        bases: std::collections::HashMap<u16, Vec<(u32, u32)>>,
    ) -> PyResult<Self> {
        let root = |(kind, at, wrap, value, address): (String, Option<u32>, u16, bool, bool)| {
            let addr = || {
                at.and_then(|a| u16::try_from(a).ok())
                    .ok_or_else(|| PyValueError::new_err("a root without its address"))
            };
            let place = match kind.as_str() {
                "cell" => Place::Cell(addr()?),
                "load" => Place::Load(addr()?, wrap),
                "register" => Place::Register(at),
                "stack" => Place::Stack,
                _ => return Err(PyValueError::new_err(format!("no root kind {kind}"))),
            };
            Ok(Root {
                place,
                value,
                address,
            })
        };
        let need = Need {
            roots: roots.into_iter().map(root).collect::<PyResult<_>>()?,
            cubes,
            related: relation.is_some(),
            masks,
            bases: bases.into_iter().collect(),
        };
        Ok(PyNeed { need, relation })
    }
}

/// The covers of a relation, each asked of it once.
struct Covers<'a, 'py> {
    py: Python<'py>,
    relation: Option<&'a Py<PyAny>>,
    kept: &'a mut FxMap<Box<[u8]>, Cubes>,
}

impl Cover for Covers<'_, '_> {
    type Error = PyErr;

    fn cover(&mut self, others: &[u8]) -> PyResult<Cubes> {
        if let Some(got) = self.kept.get(others) {
            return Ok(got.clone());
        }
        let key = PyTuple::new(self.py, others.iter().map(|&v| v as u32))?;
        let got: Vec<(u8, u8)> = match self.relation.map(|r| r.bind(self.py).get_item(key)) {
            None => Vec::new(),
            Some(Ok(cubes)) => cubes
                .try_iter()?
                .map(|c| c.and_then(|c| c.extract()))
                .collect::<PyResult<_>>()?,
            Some(Err(e)) if e.is_instance_of::<PyKeyError>(self.py) => Vec::new(),
            Some(Err(e)) => return Err(e),
        };
        let got: Cubes = got.into();
        self.kept.insert(others.into(), got.clone());
        Ok(got)
    }
}

/// What a step of a search rests on (``awhbitahl_core::search::Noted``).
#[pyclass(module = "awhbitahl._native", name = "Noted", frozen)]
pub struct PyNoted(Noted);

#[pymethods]
impl PyNoted {
    /// Whether ``values``, the bytes ``bounds`` leaves alone, or a taint of ``branch``'s way
    /// over ``engine``'s variable bytes, differs from what was noted.
    fn stale(
        &self,
        engine: &mut PyEngine,
        values: &PyValues,
        bounds: &PyBounds,
        branch: u16,
    ) -> bool {
        self.0.stale(&mut engine.0, &values.0, &bounds.0, branch)
    }
}

/// ``Search(side)``: the search of a side's candidates over sources of situations, one after
/// another (``awhbitahl_core::search::Search``).
#[pyclass(module = "awhbitahl._native", name = "Search")]
pub struct PySearch {
    search: Search,
    relation: Option<Py<PyAny>>,
    covers: FxMap<Box<[u8]>, Cubes>,
}

#[pymethods]
impl PySearch {
    #[new]
    fn new(side: (u16, u16)) -> Self {
        PySearch {
            search: Search::new(side),
            relation: None,
            covers: FxMap::default(),
        }
    }

    /// This search as it stands between two sources, what its last step rests on left out.
    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        PySearch {
            search: self.search.snapshot(),
            relation: self.relation.as_ref().map(|r| r.clone_ref(py)),
            covers: self.covers.clone(),
        }
    }

    /// Start a step for ``need`` where entries may hold ``values`` and calls load within
    /// ``bounds``, on from ``noted``, what
    /// the steps before it rest on, where given.
    #[pyo3(signature = (engine, need, values, bounds, noted=None))]
    fn begin(
        &mut self,
        py: Python<'_>,
        engine: &PyEngine,
        need: &PyNeed,
        values: &PyValues,
        bounds: &PyBounds,
        noted: Option<&PyNoted>,
    ) {
        self.search.need = need.need.clone();
        self.relation = need.relation.as_ref().map(|r| r.clone_ref(py));
        self.covers.clear();
        let noted = noted.map(|n| n.0.clone());
        let (values, bounds) = (values.0.clone(), bounds.0.clone());
        self.search.begin(&engine.0, values, bounds, noted);
    }

    /// Search the situations of ``source`` whose call accesses data at one of ``pcs`` (with
    /// none given, executes the branch) next. ``chain`` the addresses :attr:`overwritten`
    /// is told of; ``settled`` ``(reads, calls)`` the bytes the branch reads and a bool per
    /// situation whose call sets them from constants; ``entered`` ``{loc: values}`` what
    /// calls are entered with, ascending.
    fn start(
        &mut self,
        source: &PySituations,
        pcs: Vec<u16>,
        chain: Vec<u16>,
        settled: Option<(Vec<u16>, Vec<u8>)>,
        entered: std::collections::HashMap<u32, Vec<u8>>,
    ) -> PyResult<()> {
        if settled
            .as_ref()
            .is_some_and(|s| s.1.len() != source.0.len())
        {
            return Err(PyValueError::new_err("one entry per situation"));
        }
        let settled = settled.map(|(reads, calls)| Settled {
            reads: reads.into(),
            calls: mask(&calls).into(),
        });
        let reach = Reach {
            pcs: &pcs,
            chain: &chain,
        };
        let entered = entered.into_iter().collect();
        self.search.start(source.0.clone(), reach, settled, entered);
        Ok(())
    }

    /// ``(situation, changes)`` of the next candidate whose call takes the side and returns,
    /// or None; with ``misread``, those loading outside the bounds too.
    fn next<'py>(
        &mut self,
        py: Python<'py>,
        engine: &mut PyEngine,
        misread: bool,
    ) -> PyResult<Option<(u32, Bound<'py, PyTuple>)>> {
        let mut covers = Covers {
            py,
            relation: self.relation.as_ref(),
            kept: &mut self.covers,
        };
        let Some((k, changes)) = self.search.next(&mut engine.0, &mut covers, misread)? else {
            return Ok(None);
        };
        Ok(Some((k, PyTuple::new(py, changes.iter().copied())?)))
    }

    /// The situations of the source searched.
    #[getter]
    fn calls(&self) -> Vec<u32> {
        self.search.calls().to_vec()
    }

    /// Whether ``changes`` were a candidate of situation ``k`` of the source searched.
    fn tried(&mut self, k: u32, changes: Vec<Change>) -> bool {
        self.search.tried(k, &changes)
    }

    /// Whether the call of situation ``k`` of the source searched with ``changes`` made, which
    /// takes the side and returns, may be accepted by its loads (or, with ``misread``, loads no
    /// volatile byte); else it is counted refused.
    fn screened(
        &mut self,
        engine: &mut PyEngine,
        k: u32,
        changes: Vec<Change>,
        misread: bool,
    ) -> bool {
        self.search.screened(k, &changes, &mut engine.0, misread)
    }

    /// Count ``changes``, refused for ``why``, in their group.
    fn refused(&mut self, changes: Vec<Change>, why: &str) {
        self.search.refused(&changes, why);
    }

    /// ``(counts, proposed, overwritten)`` since last taken: ``{"situations", "keys",
    /// "untainted", "candidates", "repeats", "misses", "cycles", "volatile",
    /// "reads"}``, ``{tier: candidates proposed}`` and the addresses of the chains given that a situation's call stores before
    /// it reads them.
    #[allow(clippy::type_complexity)]
    fn take<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>, Vec<u16>)> {
        let c = std::mem::take(&mut self.search.counts);
        let (counts, proposed) = (PyDict::new(py), PyDict::new(py));
        for (name, n) in [
            ("situations", c.situations),
            ("keys", c.keys),
            ("untainted", c.untainted),
            ("candidates", c.candidates),
            ("repeats", c.repeats),
            ("misses", c.misses),
            ("cycles", c.cycles),
            ("volatile", c.volatile),
            ("reads", c.reads),
        ] {
            counts.set_item(name, n)?;
        }
        for (k, n) in std::mem::take(&mut self.search.proposed).iter().enumerate() {
            if let Some(n) = n {
                proposed.set_item(k, n)?;
            }
        }
        let overwritten = std::mem::take(&mut self.search.overwritten);
        Ok((counts, proposed, overwritten))
    }

    /// ``[(locations, why, count, first changes)]`` of the refused candidates.
    #[getter]
    #[allow(clippy::type_complexity)]
    fn groups<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<(Bound<'py, PyTuple>, String, u64, Bound<'py, PyTuple>)>> {
        let group = |(locs, why, n, first): &(Vec<u32>, String, u64, Vec<Change>)| {
            let locs = PyTuple::new(py, locs)?;
            Ok((
                locs,
                why.clone(),
                *n,
                PyTuple::new(py, first.iter().copied())?,
            ))
        };
        self.search.groups.iter().map(group).collect()
    }

    /// The addresses calls were refused for loading.
    #[getter]
    fn unread(&self) -> Vec<u16> {
        self.search.unread.iter().copied().collect()
    }

    /// What the step rests on.
    fn noted(&self) -> PyNoted {
        PyNoted(self.search.noted.clone())
    }
}

/// Register the search's classes.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySituations>()?;
    m.add_class::<PyValues>()?;
    m.add_class::<PyBounds>()?;
    m.add_class::<PyEngine>()?;
    m.add_class::<PyNeed>()?;
    m.add_class::<PyNoted>()?;
    m.add_class::<PySearch>()
}
