//! `cloudchaymber.vsa.resolve`'s forward runs on cloudchaymber-sem, value sets Python ints.

use std::collections::HashMap;

use cloudchaymber_sem::vsa::resolve::{Out, Tables, Trace};
use cloudchaymber_sem::vsa::set::{dense_bytes, Set};
use cloudchaymber_sem::vsa::step::Mem;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyInt, PyList, PyTuple};

/// The Python int of little-endian `bytes`.
pub(crate) fn int_of<'py>(py: Python<'py>, bytes: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    if bytes.len() <= 8 {
        let mut b = [0u8; 8];
        b[..bytes.len()].copy_from_slice(bytes);
        return Ok(u64::from_le_bytes(b).into_pyobject(py)?.into_any());
    }
    py.get_type::<PyInt>().call_method1(
        intern!(py, "from_bytes"),
        (PyBytes::new(py, bytes), intern!(py, "little")),
    )
}

pub(crate) fn set_int<'py>(py: Python<'py>, s: &Set) -> PyResult<Bound<'py, PyAny>> {
    int_of(py, &s.to_le_bytes())
}

fn out_item<'py>(py: Python<'py>, o: &Out) -> PyResult<Bound<'py, PyAny>> {
    let key = PyTuple::new(py, o.key.iter().copied())?;
    let cells = PyTuple::new(
        py,
        o.cells
            .iter()
            .map(|&(a, own)| (a, own).into_pyobject(py))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    Ok((key, set_int(py, &o.targets)?, cells)
        .into_pyobject(py)?
        .into_any())
}

fn trace_item<'py>(py: Python<'py>, t: &Trace) -> PyResult<Bound<'py, PyAny>> {
    Ok((
        int_of(py, &dense_bytes(&t.reads))?,
        int_of(py, &dense_bytes(&t.writes))?,
        t.first,
    )
        .into_pyobject(py)?
        .into_any())
}

/// A run's results and its trace when traced.
type Fresh<'py> = (Bound<'py, PyList>, Option<Bound<'py, PyList>>);

pub(crate) fn check(name: &str, b: &[u8]) -> PyResult<()> {
    if b.len() != 0x10000 {
        return Err(PyValueError::new_err(format!("{name} must be 65536 bytes")));
    }
    Ok(())
}

/// ``resolve_fresh(m, const, written, owned, path, split, traced, splits)``:
/// ``Tables._fresh``'s ``(out, trace)`` (``trace`` None unless ``traced``, no result past
/// ``splits`` states) from the resolver's 65536 bytes each, or None for a state only the
/// Python reference follows.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn resolve_fresh<'py>(
    py: Python<'py>,
    m: &[u8],
    cnst: &[u8],
    written: &[u8],
    owned: &[u8],
    path: Vec<(u16, Option<i64>)>,
    split: HashMap<usize, i64>,
    traced: bool,
    splits: usize,
) -> PyResult<Option<Fresh<'py>>> {
    for (name, b) in [
        ("m", m),
        ("const", cnst),
        ("written", written),
        ("owned", owned),
    ] {
        check(name, b)?;
    }
    let tables = Tables {
        mem: Mem { m, cnst },
        written,
        owned,
    };
    let split: Vec<(usize, i64)> = split.into_iter().collect();
    let Ok((out, trace)) = tables.fresh(&path, &split, traced, splits) else {
        return Ok(None);
    };
    let out = PyList::new(
        py,
        out.iter()
            .map(|o| out_item(py, o))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    let trace = if traced {
        Some(PyList::new(
            py,
            trace
                .iter()
                .map(|t| trace_item(py, t))
                .collect::<PyResult<Vec<_>>>()?,
        )?)
    } else {
        None
    };
    Ok(Some((out, trace)))
}
