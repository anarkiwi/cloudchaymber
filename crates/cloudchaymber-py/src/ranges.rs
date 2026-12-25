//! `_native.ranges`: `cloudchaymber.ranges.solved` whole on cloudchaymber-ranges, its `Code`
//! read once and its states given back as `ranges.State`.

use crate::image::Image;
use cloudchaymber_ranges::code::{
    Code, Ctrl, Form, Graph, MFrom, Memory, Mode, Op, Role, Stack, Value,
};
use cloudchaymber_ranges::links::{Entries, Slot};
use cloudchaymber_ranges::solve::{resume, Solution};
use cloudchaymber_ranges::state::{Item, Mem, State};
use cloudchaymber_ranges::transfer::{Analysis, Tables};
use cloudchaymber_ranges::why::{Reasons, Why};
use cloudchaymber_ranges::FxHashMap;
use cloudchaymber_ranges::{name, Set, NAME};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFrozenSet, PyInt, PyList, PyString, PyTuple};
use std::cell::Cell;

fn unsupported(what: impl std::fmt::Display) -> PyErr {
    PyNotImplementedError::new_err(format!("the native range analysis takes no {what}"))
}

/// A value set from Python int `x` (at most 256 bits).
fn set_of(x: &Bound<'_, PyAny>) -> PyResult<Set> {
    if let Ok(v) = x.extract::<u64>() {
        return Ok([v, 0, 0, 0]);
    }
    let py = x.py();
    let b = x
        .call_method1(intern!(py, "to_bytes"), (32, intern!(py, "little")))
        .map_err(|_| unsupported("value set past a byte's"))?;
    let b = b.cast::<PyBytes>()?.as_bytes();
    let mut s = [0u64; 4];
    for (w, c) in s.iter_mut().zip(b.as_chunks::<8>().0) {
        *w = u64::from_le_bytes(*c);
    }
    Ok(s)
}

/// Python int of the little-endian `words`.
fn int_of<'py>(py: Python<'py>, words: &[u64]) -> PyResult<Bound<'py, PyAny>> {
    if words[1..].iter().all(|&w| w == 0) {
        return Ok(words[0].into_pyobject(py)?.into_any());
    }
    let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    py.get_type::<PyInt>().call_method1(
        intern!(py, "from_bytes"),
        (PyBytes::new(py, &b), intern!(py, "little")),
    )
}

fn addr(x: &Bound<'_, PyAny>) -> PyResult<u32> {
    x.extract::<u32>()
        .map_err(|_| unsupported(format!("node or address {x}")))
}

fn code_of(n: &str) -> PyResult<u8> {
    name(n).ok_or_else(|| unsupported(format!("value name {n}")))
}

/// Dense node ids and the graph by them, grown as nodes are seen.
#[derive(Default)]
struct Ids {
    ids: FxHashMap<u32, u32>,
    g: Graph,
}

impl Ids {
    fn id(&mut self, x: &Bound<'_, PyAny>) -> PyResult<u32> {
        let pc = addr(x)?;
        if let Some(&i) = self.ids.get(&pc) {
            return Ok(i);
        }
        let i = self.g.pcs.len() as u32;
        self.ids.insert(pc, i);
        let g = &mut self.g;
        g.pcs.push(pc);
        g.node.push(false);
        g.succ.push(Vec::new());
        g.forms.push(Vec::new());
        g.calls.push(None);
        g.rets.push(None);
        g.maydef.push(None);
        g.rank.push(0);
        g.pred.push(Vec::new());
        g.callers.push(Vec::new());
        Ok(i)
    }

    fn all(&mut self, xs: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
        xs.try_iter()?.map(|x| self.id(&x?)).collect()
    }
}

/// The forms of a code, each distinct form once, and the roles and opcodes they name.
struct Forms<'py> {
    keys: FxHashMap<(String, String, Option<u32>), usize>,
    forms: Vec<Form>,
    roles: Vec<Role>,
    role_keys: FxHashMap<(String, String), usize>,
    ops: Vec<OpSpec<'py>>,
    op_keys: FxHashMap<u32, usize>,
}

/// An opcode's value semantics as Python gives them.
struct OpSpec<'py> {
    image: Bound<'py, Image>,
    kin: usize,
    inputs: Vec<u8>,
    outs: Vec<(u8, Option<Vec<u8>>)>,
    copies: Vec<(u8, u8)>,
    m: MFrom,
    rels: Vec<(u8, u8)>,
}

fn names(x: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    x.try_iter()?
        .map(|a| code_of(&a?.extract::<String>()?))
        .collect()
}

impl<'py> Forms<'py> {
    fn form(&mut self, roles: &Bound<'py, PyAny>, f: &Bound<'py, PyAny>) -> PyResult<usize> {
        let (mn, mode, opd): (String, String, Option<Bound<'py, PyAny>>) = f.extract()?;
        let opd = match opd {
            Some(o) if !o.is_none() => Some(addr(&o)?),
            _ => None,
        };
        if mode == "imm" && opd.is_some_and(|o| o > 0xFF) {
            return Err(unsupported("immediate past a byte"));
        }
        let key = (mn.clone(), mode.clone(), opd);
        if let Some(&k) = self.keys.get(&key) {
            return Ok(k);
        }
        let role = self.role(roles, &mn, &mode)?;
        let k = self.forms.len();
        self.forms.push(Form {
            role,
            unknown: mn == "?",
            mode: Mode::named(&mode),
            opd,
        });
        self.keys.insert(key, k);
        Ok(k)
    }

    fn role(&mut self, roles: &Bound<'py, PyAny>, mn: &str, mode: &str) -> PyResult<usize> {
        let key = (mn.to_string(), mode.to_string());
        if let Some(&k) = self.role_keys.get(&key) {
            return Ok(k);
        }
        let spec = roles.call1((mn, mode))?;
        let spec = spec.cast::<PyTuple>()?;
        let item = |k: usize| spec.get_item(k);
        let ctrl = match item(2)?.extract::<String>()?.as_str() {
            "rti" => Ctrl::Rti,
            "rts" => Ctrl::Rts,
            "jsr" => Ctrl::Jsr,
            "jmp" => Ctrl::Jmp,
            "br" => Ctrl::Br,
            _ => Ctrl::Other,
        };
        let br: Option<(usize, u8)> = item(3)?.extract()?;
        let value = match item(4)?.extract::<String>()?.as_str() {
            "compare" => Value::Compare,
            "load" => Value::Load,
            "lax" => Value::Lax,
            "move" => Value::Move,
            "sp" => Value::Sp,
            "arith" => Value::Arith,
            _ => Value::Other,
        };
        let stack = match item(9)?.extract::<Option<String>>()?.as_deref() {
            Some("push") => Stack::Push,
            Some("pull") => Stack::Pull,
            _ => Stack::None,
        };
        let opspec = item(10)?;
        let op = if opspec.is_none() {
            None
        } else {
            Some(self.op(&opspec)?)
        };
        let role = Role {
            mn: item(0)?.extract()?,
            mode: Mode::named(&item(1)?.extract::<String>()?),
            ctrl,
            br,
            value,
            arg: names(&item(5)?)?,
            rmw: item(6)?.is_truthy()?,
            stores: item(7)?.is_truthy()?,
            stack,
            wild: item(8)?.is_truthy()?,
            op,
        };
        let k = self.roles.len();
        self.roles.push(role);
        self.role_keys.insert(key, k);
        Ok(k)
    }

    fn op(&mut self, spec: &Bound<'py, PyAny>) -> PyResult<usize> {
        let op: u32 = spec.get_item(0)?.extract()?;
        if let Some(&k) = self.op_keys.get(&op) {
            return Ok(k);
        }
        let kin: usize = spec.get_item(1)?.extract()?;
        let image = spec.get_item(2)?.cast_into::<Image>()?;
        let mut outs = Vec::new();
        for o in spec.get_item(4)?.try_iter()? {
            let (n, axes): (String, Option<Bound<'py, PyAny>>) = o?.extract()?;
            let axes = match axes {
                Some(a) if !a.is_none() => Some(names(&a)?),
                _ => None,
            };
            outs.push((code_of(&n)?, axes));
        }
        let pairs = |x: Bound<'py, PyAny>| -> PyResult<Vec<(u8, u8)>> {
            x.try_iter()?
                .map(|p| {
                    let (a, b): (String, String) = p?.extract()?;
                    Ok((code_of(&a)?, code_of(&b)?))
                })
                .collect()
        };
        let m = match spec.get_item(6)?.extract::<Option<String>>()?.as_deref() {
            Some("stack") => MFrom::Stack,
            None => MFrom::None,
            _ => MFrom::Operand,
        };
        let k = self.ops.len();
        self.ops.push(OpSpec {
            image,
            kin,
            inputs: names(&spec.get_item(3)?)?,
            outs,
            copies: pairs(spec.get_item(5)?)?,
            m,
            rels: pairs(spec.get_item(7)?)?,
        });
        self.op_keys.insert(op, k);
        Ok(k)
    }
}

fn sets_by<'py>(d: &Bound<'py, PyAny>) -> PyResult<FxHashMap<u32, Set>> {
    let d = d.cast::<PyDict>()?;
    d.iter()
        .map(|(k, v)| Ok((addr(&k)?, set_of(&v)?)))
        .collect()
}

fn memory(m: &Bound<'_, PyAny>) -> PyResult<Memory> {
    let py = m.py();
    let consts = m.getattr(intern!(py, "consts"))?;
    let consts = consts.cast::<PyDict>()?;
    let mut rows = FxHashMap::default();
    for (k, v) in m.getattr(intern!(py, "rows"))?.cast::<PyDict>()?.iter() {
        let row: Vec<Set> = v
            .try_iter()?
            .map(|x| set_of(&x?))
            .collect::<PyResult<_>>()?;
        if row.len() != 256 {
            return Err(unsupported("table rows of other than 256 entries"));
        }
        rows.insert(addr(&k)?, row);
    }
    let mut volatile = Vec::new();
    for r in m.getattr(intern!(py, "volatile"))?.try_iter()? {
        volatile.push(r?.extract::<(i64, i64)>()?);
    }
    Ok(Memory {
        consts: consts
            .iter()
            .map(|(k, v)| match v.extract::<u8>() {
                Ok(b) => Ok((addr(&k)?, b as u32)),
                Err(_) => Err(unsupported("constant past a byte")),
            })
            .collect::<PyResult<_>>()?,
        values: sets_by(&m.getattr(intern!(py, "values"))?)?,
        rows,
        stores: sets_by(&m.getattr(intern!(py, "stores"))?)?,
        data: sets_by(&m.getattr(intern!(py, "data"))?)?,
        volatile,
    })
}

/// The graph of `graph` by dense ids, its forms' roles from `roles(mn, mode)`.
fn graph<'py>(
    graph: &Bound<'py, PyAny>,
    roles: &Bound<'py, PyAny>,
    callers: &Bound<'py, PyDict>,
    forms: &mut Forms<'py>,
) -> PyResult<Ids> {
    let py = graph.py();
    let mut ids = Ids::default();
    for n in graph.getattr(intern!(py, "nodes"))?.try_iter()? {
        let i = ids.id(&n?)?;
        ids.g.node[i as usize] = true;
        ids.g.order.push(i);
    }
    ids.g.entries = ids.all(&graph.getattr(intern!(py, "entries"))?)?;
    for (n, qs) in graph.getattr(intern!(py, "succ"))?.cast::<PyDict>()?.iter() {
        let i = ids.id(&n)? as usize;
        ids.g.succ[i] = ids.all(&qs)?;
    }
    for (n, fs) in graph
        .getattr(intern!(py, "forms"))?
        .cast::<PyDict>()?
        .iter()
    {
        let i = ids.id(&n)? as usize;
        let mut got = Vec::new();
        for f in fs.try_iter()? {
            got.push(forms.form(roles, &f?)?);
        }
        ids.g.forms[i] = got;
    }
    for (n, call) in graph
        .getattr(intern!(py, "calls"))?
        .cast::<PyDict>()?
        .iter()
    {
        let i = ids.id(&n)? as usize;
        let callees = ids.all(&call.get_item(0)?)?;
        let ret = ids.id(&call.get_item(1)?)?;
        ids.g.calls[i] = Some((callees, ret));
    }
    for (n, fs) in graph.getattr(intern!(py, "rets"))?.cast::<PyDict>()?.iter() {
        let i = ids.id(&n)? as usize;
        ids.g.rets[i] = Some(ids.all(&fs)?);
    }
    for (f, regs) in graph
        .getattr(intern!(py, "maydef"))?
        .cast::<PyDict>()?
        .iter()
    {
        let i = ids.id(&f)? as usize;
        let mut may = [false; 3];
        for r in regs.try_iter()? {
            if let Some(m) = may.get_mut(r?.extract::<usize>()?) {
                *m = true;
            }
        }
        ids.g.maydef[i] = Some(may);
    }
    let index = graph.getattr(intern!(py, "index"))?;
    let index = index.cast::<PyDict>()?;
    let len = index.len() as u32;
    for r in ids.g.rank.iter_mut() {
        *r = len;
    }
    for (n, r) in index.iter() {
        let i = ids.id(&n)? as usize;
        ids.g.rank[i] = r.extract()?;
    }
    for (n, ps) in graph.getattr(intern!(py, "pred"))?.cast::<PyDict>()?.iter() {
        let i = ids.id(&n)? as usize;
        ids.g.pred[i] = ids.all(&ps)?;
    }
    for (f, qs) in callers.iter() {
        let i = ids.id(&f)? as usize;
        ids.g.callers[i] = ids.all(&qs)?;
    }
    for i in 0..ids.g.pcs.len() {
        if ids.g.node[i] && ids.g.forms[i].is_empty() && ids.g.calls[i].is_none() {
            return Err(unsupported("node without forms"));
        }
    }
    Ok(ids)
}

/// A state's entries and their Python dict.
type Shared<'py> = (Entries, Bound<'py, PyAny>);

/// Python objects of the states of one solve, each shared part made once.
struct Py3<'py> {
    py: Python<'py>,
    state: Bound<'py, PyAny>,
    texts: FxHashMap<u32, Bound<'py, PyString>>,
    whys: FxHashMap<Why, Bound<'py, PyAny>>,
    sets: FxHashMap<Set, Bound<'py, PyAny>>,
    entries: FxHashMap<*const Vec<(u8, Set)>, Shared<'py>>,
    names: Vec<Bound<'py, PyString>>,
}

impl<'py> Py3<'py> {
    fn new(py: Python<'py>, state: Bound<'py, PyAny>) -> Self {
        Py3 {
            py,
            state,
            texts: FxHashMap::default(),
            whys: FxHashMap::default(),
            sets: FxHashMap::default(),
            entries: FxHashMap::default(),
            names: NAME.iter().map(|n| PyString::intern(py, n)).collect(),
        }
    }

    fn set(&mut self, s: Set) -> PyResult<Bound<'py, PyAny>> {
        if let Some(x) = self.sets.get(&s) {
            return Ok(x.clone());
        }
        let x = int_of(self.py, &s)?;
        self.sets.insert(s, x.clone());
        Ok(x)
    }

    fn why(&mut self, w: Why, r: &Reasons) -> PyResult<Bound<'py, PyAny>> {
        if let Some(x) = self.whys.get(&w) {
            return Ok(x.clone());
        }
        let mut items = Vec::new();
        for &t in r.members(w) {
            let s = self
                .texts
                .entry(t)
                .or_insert_with(|| PyString::new(self.py, r.text(t)))
                .clone();
            items.push(s);
        }
        let x = PyFrozenSet::new(self.py, &items)?.into_any();
        self.whys.insert(w, x.clone());
        Ok(x)
    }

    fn item(&mut self, (v, w): Item, r: &Reasons) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyTuple::new(self.py, [self.set(v)?, self.why(w, r)?])?.into_any())
    }

    fn slot(&self, k: Slot) -> PyResult<Bound<'py, PyAny>> {
        let py = self.py;
        Ok(match k {
            Slot::Reg(i) => self.names[i as usize].clone().into_any(),
            Slot::Stack(k) => (intern!(py, "s"), k).into_pyobject(py)?.into_any(),
            Slot::Mem(a) => (intern!(py, "m"), a).into_pyobject(py)?.into_any(),
        })
    }

    fn rid(&self, (pc, a): (u32, u8)) -> PyResult<Bound<'py, PyAny>> {
        Ok((pc, self.names[a as usize].clone())
            .into_pyobject(self.py)?
            .into_any())
    }

    fn entries(&mut self, e: &Entries) -> PyResult<Bound<'py, PyAny>> {
        if let Some((_, x)) = self.entries.get(&std::rc::Rc::as_ptr(e)) {
            return Ok(x.clone());
        }
        let d = PyDict::new(self.py);
        for &(r, v) in e.iter() {
            d.set_item(r, self.set(v)?)?;
        }
        let x = d.into_any();
        self.entries
            .insert(std::rc::Rc::as_ptr(e), (e.clone(), x.clone()));
        Ok(x)
    }

    fn mem(&mut self, mem: &Mem, r: &Reasons) -> PyResult<Bound<'py, PyAny>> {
        let d = PyDict::new(self.py);
        for &(a, v, w) in mem {
            d.set_item(a, self.item((v, w), r)?)?;
        }
        Ok(d.into_any())
    }

    fn state(&mut self, s: &State, r: &Reasons) -> PyResult<Bound<'py, PyAny>> {
        let py = self.py;
        let regs = PyTuple::new(
            py,
            s.regs
                .iter()
                .map(|&x| self.set(x))
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        let why = PyTuple::new(
            py,
            s.why
                .iter()
                .map(|&w| self.why(w, r))
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        let rel = int_of(py, s.rel.as_flattened())?;
        let fsrc = PyTuple::new(
            py,
            s.fsrc
                .iter()
                .map(|c| match c {
                    None => Ok(py.None().into_bound(py)),
                    Some(c) => Ok((c.pc, self.names[c.arg as usize].clone(), c.opd)
                        .into_pyobject(py)?
                        .into_any()),
                })
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        let stack = match &s.stack {
            None => py.None().into_bound(py),
            Some(st) => {
                let items = st
                    .iter()
                    .map(|&x| self.item(x, r))
                    .collect::<PyResult<Vec<_>>>()?;
                PyTuple::new(py, items)?.into_any()
            }
        };
        let mem = self.mem(&s.mem, r)?;
        let src = PyTuple::new(
            py,
            s.src
                .iter()
                .map(|x| match x {
                    None => Ok(py.None().into_bound(py)),
                    Some(x) => {
                        let ats = PyFrozenSet::new(py, x.ats.iter())?;
                        Ok((x.j, ats).into_pyobject(py)?.into_any())
                    }
                })
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        let roots = PyDict::new(py);
        for &(rid, v) in s.links.roots.iter() {
            roots.set_item(self.rid(rid)?, self.set(v)?)?;
        }
        let links = PyDict::new(py);
        for (k, l) in s.links.links.iter() {
            let e = self.entries(&l.entries)?;
            links.set_item(self.slot(*k)?, PyTuple::new(py, [self.rid(l.rid)?, e])?)?;
        }
        let links = PyTuple::new(py, [roots.into_any(), links.into_any()])?;
        self.state
            .call1((regs, why, rel, s.d, fsrc, stack, mem, src, links))
    }
}

thread_local! {
    /// The opcode images of the solves of this thread so far.
    static TABLES: Cell<Tables> = Cell::default();
}

/// A completed solve that others of its graph may go on from, itself unchanged.
#[pyclass(unsendable, frozen)]
#[derive(Default)]
struct Rounds {
    prior: Option<(Vec<u32>, Solution, Reasons)>,
}

/// `solve`'s answer: the states, the exits, the steps and the solve to go on from.
type Solved<'py> = (
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
    Bound<'py, PyList>,
    Option<Rounds>,
);

#[pymethods]
impl Rounds {
    #[new]
    fn new() -> Self {
        Self::default()
    }
}

/// `(IN, exit, steps, rounds)` of the range analysis of `code` (a `ranges.Code`) as
/// `flow.solve.solve` gives them, its forms' roles from `roles(mn, mode)` and each callee's
/// call nodes `callers`; `orphans` whether a node no reached node leads to starts knowing
/// nothing; `stop` `(nodes, until)` ends it once `until(n, state)` is true of a state joined at
/// one of `nodes`; each state a `state`; with `rounds` it goes on from that solve, `changed` the
/// nodes to step again and the states and exits to drop, and the `rounds` it gives is this one's,
/// else None; with `only` the
/// states of those nodes alone, no exits. A code it does not take raises NotImplementedError.
#[pyfunction]
#[pyo3(signature = (code, roles, callers, orphans, state, stop=None, rounds=None, changed=None, only=None))]
#[allow(clippy::too_many_arguments)]
fn solve<'py>(
    py: Python<'py>,
    code: &Bound<'py, PyAny>,
    roles: &Bound<'py, PyAny>,
    callers: &Bound<'py, PyDict>,
    orphans: bool,
    state: Bound<'py, PyAny>,
    stop: Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    rounds: Option<PyRef<'py, Rounds>>,
    changed: Option<(
        Vec<u32>,
        std::collections::HashSet<u32>,
        std::collections::HashSet<u32>,
    )>,
    only: Option<std::collections::HashSet<u32>>,
) -> PyResult<Solved<'py>> {
    let mut forms = Forms {
        keys: FxHashMap::default(),
        forms: Vec::new(),
        roles: Vec::new(),
        role_keys: FxHashMap::default(),
        ops: Vec::new(),
        op_keys: FxHashMap::default(),
    };
    let ids = graph(
        &code.getattr(intern!(py, "graph"))?,
        roles,
        callers,
        &mut forms,
    )?;
    let memory = memory(&code.getattr(intern!(py, "memory"))?)?;
    let decimal = code.getattr(intern!(py, "decimal"))?.is_truthy()?;
    let mut watched = vec![false; ids.g.pcs.len()];
    let mut until = None;
    if let Some((nodes, f)) = stop {
        for n in nodes.try_iter()? {
            if let Some(&i) = n?.extract::<u32>().ok().and_then(|pc| ids.ids.get(&pc)) {
                watched[i as usize] = true;
            }
        }
        until = Some(f);
    }
    let ops = forms
        .ops
        .iter()
        .map(|o| {
            Op::new(
                &o.image.get().0,
                o.kin,
                o.inputs.clone(),
                o.outs.clone(),
                &o.copies,
                o.m,
                o.rels.clone(),
            )
        })
        .collect();
    let code = Code {
        graph: ids.g,
        roles: forms.roles,
        forms: forms.forms,
        ops,
        memory,
        decimal,
    };
    let mut a = Analysis::with(&code, TABLES.take());
    let mut out = Py3::new(py, state);
    let pcs = &code.graph.pcs;
    let mut call = |n: u32, s: &State, a: &Analysis| -> PyResult<bool> {
        match &until {
            Some(f) => {
                let s = out.state(s, &a.why)?;
                f.call1((pcs[n as usize], s))?.is_truthy()
            }
            None => Ok(false),
        }
    };
    let (seeds, invalid, exits) = changed.unwrap_or_default();
    let prior =
        rounds
            .as_ref()
            .and_then(|r| r.prior.clone())
            .and_then(|(old, mut solution, reasons)| {
                if old != *pcs {
                    return None;
                }
                solution.reached.retain(|&n| {
                    if invalid.contains(&pcs[n as usize]) {
                        solution.inn[n as usize] = None;
                        return false;
                    }
                    true
                });
                solution.left.retain(|&n| !exits.contains(&pcs[n as usize]));
                a.why = reasons;
                Some(solution)
            });
    let dirty: Vec<_> = seeds
        .into_iter()
        .filter_map(|pc| ids.ids.get(&pc).copied())
        .collect();
    let got = resume(&mut a, orphans, &watched, &mut call, prior, &dirty)?;
    let inn = PyDict::new(py);
    let given = |n: &&u32| only.as_ref().is_none_or(|o| o.contains(&pcs[**n as usize]));
    for &n in got.reached.iter().filter(given) {
        let s = got.inn[n as usize]
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("unreached"))?;
        inn.set_item(pcs[n as usize], out.state(s, &a.why)?)?;
    }
    let exit = PyDict::new(py);
    for &f in got.left.iter().filter(|_| only.is_none()) {
        let s = got.exit[f as usize]
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no exit"))?;
        exit.set_item(pcs[f as usize], out.state(s, &a.why)?)?;
    }
    let steps = PyList::empty(py);
    for &(n, k) in &got.steps {
        steps.append((pcs[n as usize], k))?;
    }
    TABLES.set(std::mem::take(&mut a.tables).trimmed());
    let next = rounds.map(|_| Rounds {
        prior: Some((pcs.clone(), got, a.why)),
    });
    Ok((inn, exit, steps, next))
}

/// `_native.ranges`.
pub fn module<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyModule>> {
    let m = PyModule::new(py, "ranges")?;
    m.add_class::<Rounds>()?;
    m.add_function(wrap_pyfunction!(solve, &m)?)?;
    Ok(m)
}
