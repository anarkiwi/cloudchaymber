//! `cloudchaymber.vsa.smc`'s fixpoint on cloudchaymber-sem, value sets Python ints.

use std::collections::HashMap;

use cloudchaymber_sem::vsa::set::{dense, dense_bytes, Dense, Set, B8, WORDS};
use cloudchaymber_sem::vsa::smc::Smc;
use cloudchaymber_sem::vsa::step::{Regs, Res};
use pyo3::exceptions::{PyArithmeticError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

use crate::vsa::{check, int_of, set_int};

fn byte_int<'py>(py: Python<'py>, s: &B8) -> PyResult<Bound<'py, PyAny>> {
    set_int(py, &Set::Small(*s))
}

fn regs_of(sets: Vec<[u8; 32]>) -> PyResult<Regs> {
    let regs: Vec<B8> = sets
        .iter()
        .map(|b| [0, 8, 16, 24].map(|k| u64::from_le_bytes(b[k..k + 8].try_into().unwrap())))
        .collect();
    regs.try_into()
        .map_err(|_| PyValueError::new_err("regs must be 16 sets"))
}

fn mask(b: &[u8]) -> PyResult<Box<Dense>> {
    if b.len() != WORDS * 8 {
        return Err(PyValueError::new_err("a mask must be 8192 bytes"));
    }
    let mut d = dense();
    for (w, c) in d.iter_mut().zip(b.as_chunks::<8>().0) {
        *w = u64::from_le_bytes(*c);
    }
    Ok(d)
}

/// A state only the Python reference follows.
fn followed<T>(r: Res<T>) -> PyResult<T> {
    r.map_err(|_| PyArithmeticError::new_err("a state only the reference follows"))
}

/// ``NativeSmc(image, sp, vectors, unmapped, hidden)``: `smc._Analysis`'s tables and
/// worklist over the 65536 bytes ``image``. ``unmapped`` holds per instruction address the
/// index in ``hidden`` of the 8192-byte masks of the addresses that are not memory to it;
/// ``stored``, when given, the masks of the addresses each computed store writes.
/// ``code`` tells per address whether it is the program's.
#[pyclass(unsendable)]
pub struct NativeSmc(Smc);

#[pymethods]
impl NativeSmc {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        image: &[u8],
        sp: u8,
        vectors: Vec<u16>,
        unmapped: &[u8],
        hidden: Vec<Vec<u8>>,
        stored: Option<HashMap<u16, Vec<u8>>>,
        code: &[u8],
        widen: bool,
    ) -> PyResult<Self> {
        check("image", image)?;
        check("unmapped", unmapped)?;
        check("code", code)?;
        let masks = hidden
            .iter()
            .map(|b| mask(b))
            .collect::<PyResult<Vec<_>>>()?;
        let stored = stored
            .map(|m| {
                m.iter()
                    .map(|(&pc, b)| Ok((pc, Set::norm(mask(b)?))))
                    .collect::<PyResult<_>>()
            })
            .transpose()?;
        if unmapped.iter().any(|&k| k as usize >= masks.len()) {
            return Err(PyValueError::new_err("unmapped names no mask"));
        }
        Ok(NativeSmc(Smc::new(
            image,
            sp,
            vectors,
            unmapped.to_vec(),
            masks,
            stored,
            code.iter().map(|&b| b != 0).collect(),
            widen,
        )))
    }

    fn enter(&mut self, addr: u16, regs: Vec<[u8; 32]>, irq: bool) -> PyResult<()> {
        self.0.entry(addr, regs_of(regs)?, irq, None);
        Ok(())
    }

    fn enter_unknown(&mut self, addr: u16, regs: Vec<[u8; 32]>) -> PyResult<()> {
        self.0.seed(addr, regs_of(regs)?);
        Ok(())
    }

    fn observe(&mut self, src: u16, dst: u16) {
        self.0.observe(src, dst);
    }

    fn interrupt(&mut self, h: u16, v: u16) {
        self.0.interrupt(h, v);
    }

    fn image_handlers(&mut self) -> PyResult<bool> {
        followed(self.0.image_handlers())
    }

    fn started(&self, a: u16) -> bool {
        self.0.starts.contains_key(&a)
    }

    /// ``(taken, waiting)`` after at most ``n`` instructions.
    fn run(&mut self, n: usize) -> PyResult<(usize, usize)> {
        Ok((followed(self.0.run(n))?, self.0.waiting()))
    }

    /// The tables by the reference's attribute names.
    fn tables<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let an = &self.0;
        let out = PyDict::new(py);
        let bytes = |m: &std::collections::BTreeMap<u16, B8>| {
            let d = PyDict::new(py);
            for (a, s) in m {
                d.set_item(a, byte_int(py, s)?)?;
            }
            Ok::<_, PyErr>(d)
        };
        out.set_item("starts", bytes(&an.starts)?)?;
        out.set_item("opcodes", bytes(&an.opcodes)?)?;
        out.set_item("branches", an.branches.clone())?;
        let edges: Vec<(u16, u16)> = an.edges.iter().copied().collect();
        out.set_item("edges", edges)?;
        let stores = PyDict::new(py);
        for (pc, s) in &an.stores {
            let addrs = int_of(py, &dense_bytes(&s.addrs))?;
            stores.set_item(pc, (addrs, byte_int(py, &s.vals)?))?;
        }
        out.set_item("stores", stores)?;
        out.set_item("unresolved", an.unresolved.clone())?;
        let transfers = PyDict::new(py);
        for (pc, t) in &an.transfers {
            transfers.set_item(pc, set_int(py, t)?)?;
        }
        out.set_item("transfers", transfers)?;
        let le = |rows: &[B8]| -> Vec<u8> {
            rows.iter()
                .flatten()
                .flat_map(|w| w.to_le_bytes())
                .collect()
        };
        out.set_item("values", PyBytes::new(py, &le(&an.values)))?;
        out.set_item("executed", PyBytes::new(py, &le(&an.executed)))?;
        let data: Vec<u8> = an.data.iter().map(|&b| b as u8).collect();
        out.set_item("data", PyBytes::new(py, &data))?;
        let regs = PyDict::new(py);
        for (pc, r) in an.registers() {
            let row: Vec<_> = r.iter().map(|s| byte_int(py, s)).collect::<PyResult<_>>()?;
            regs.set_item(pc, PyTuple::new(py, row)?)?;
        }
        out.set_item("registers", regs)?;
        out.set_item("handlers", an.handlers.clone())?;
        out.set_item("chain", an.chain.clone())?;
        out.set_item("exposed", an.exposed.clone())?;
        out.set_item("pairs", an.pairs.clone())?;
        Ok(out)
    }
}
