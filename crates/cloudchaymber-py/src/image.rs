//! `_native.Image`: cloudchaymber-sem's value-set images for `cloudchaymber.flow.semantics`,
//! a value set a Python int (a byte's 256 bits, a flag's two).

use cloudchaymber_sem::image::{Arg, Image as Core, Mn, Out, Reg, Set, Step};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyInt, PyList, PyTuple};

/// A value set from Python int `x` (at most 256 bits).
fn set_of(x: &Bound<'_, PyAny>) -> PyResult<Set> {
    if let Ok(v) = x.extract::<u64>() {
        return Ok([v, 0, 0, 0]);
    }
    let py = x.py();
    let b = x.call_method1(intern!(py, "to_bytes"), (32, intern!(py, "little")))?;
    let b = b.cast::<PyBytes>()?.as_bytes();
    let mut s = [0u64; 4];
    for (w, c) in s.iter_mut().zip(b.as_chunks::<8>().0) {
        *w = u64::from_le_bytes(*c);
    }
    Ok(s)
}

/// Value set `s` as a Python int.
fn int_of<'py>(py: Python<'py>, s: Set) -> PyResult<Bound<'py, PyAny>> {
    if s[1..] == [0, 0, 0] {
        return Ok(s[0].into_pyobject(py)?.into_any());
    }
    let mut b = [0u8; 32];
    for (c, w) in b.as_chunks_mut::<8>().0.iter_mut().zip(s) {
        *c = w.to_le_bytes();
    }
    py.get_type::<PyInt>().call_method1(
        intern!(py, "from_bytes"),
        (PyBytes::new(py, &b), intern!(py, "little")),
    )
}

fn sets_of(sets: &Bound<'_, PyTuple>) -> PyResult<Vec<Set>> {
    sets.iter().map(|x| set_of(&x)).collect()
}

fn arg((kind, v): (String, i64)) -> PyResult<Arg> {
    Ok(match kind.as_str() {
        "k" => Arg::K(v),
        "in" => Arg::In(v as usize),
        "v" => Arg::V(v as usize),
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown operand kind {kind}"
            )))
        }
    })
}

/// The image of one opcode's compiled value semantics: `Image(sizes, steps, outs, rels)` from
/// its inputs' sizes (256 or 2), its steps `(slot, mnemonic, a, b, insize, outsize)` (an
/// operand `("k", constant)`, `("in", input)` or `("v", slot)`), its outputs `(axes or None,
/// slot, flag)` and its relations `(flag output, register is an output, register)`.
#[pyclass(frozen, module = "cloudchaymber._native")]
pub struct Image(pub(crate) Core);

type StepSpec = (usize, String, (String, i64), (String, i64), u8, u8);
type OutSpec = (Option<Vec<usize>>, (String, i64), bool);

#[pymethods]
impl Image {
    #[new]
    fn new(
        sizes: Vec<usize>,
        steps: Vec<StepSpec>,
        outs: Vec<OutSpec>,
        rels: Vec<(usize, bool, usize)>,
    ) -> PyResult<Self> {
        let steps = steps
            .into_iter()
            .map(|(slot, mn, a, b, insize, outsize)| {
                Ok(Step {
                    slot,
                    mn: Mn::parse(&mn)
                        .ok_or_else(|| PyValueError::new_err(format!("unknown step {mn}")))?,
                    a: arg(a)?,
                    b: arg(b)?,
                    insize,
                    outsize,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let outs = outs
            .into_iter()
            .map(|(axes, slot, flag)| {
                Ok(Out {
                    axes,
                    slot: arg(slot)?,
                    flag,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let rels: Vec<(usize, Reg)> = rels
            .into_iter()
            .map(|(f, out, r)| (f, if out { Reg::Out(r) } else { Reg::In(r) }))
            .collect();
        Ok(Image(Core::new(sizes, steps, outs, &rels)))
    }

    /// `(outs, rels)` from the input value `sets`: per output its values, per relation
    /// `(where the flag is 0, where it is 1)`, none where some input has no value or the
    /// combinations are past the limit.
    fn image<'py>(
        &self,
        py: Python<'py>,
        sets: &Bound<'py, PyTuple>,
    ) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
        let (outs, rels) = self.0.image(&self.check(sets)?);
        let outs = outs
            .into_iter()
            .map(|s| int_of(py, s))
            .collect::<PyResult<Vec<_>>>()?;
        let rels = rels
            .into_iter()
            .map(|(p0, p1)| PyTuple::new(py, [int_of(py, p0)?, int_of(py, p1)?]))
            .collect::<PyResult<Vec<_>>>()?;
        Ok((PyList::new(py, outs)?, PyList::new(py, rels)?))
    }

    /// Output `out`'s values from each of the input value sets of `many`.
    fn outputs<'py>(
        &self,
        py: Python<'py>,
        out: usize,
        many: &Bound<'py, PyList>,
    ) -> PyResult<Bound<'py, PyList>> {
        if out >= self.0.outputs() {
            return Err(PyValueError::new_err(format!("no output {out}")));
        }
        let got = many
            .iter()
            .map(|sets| {
                let sets = self.check(sets.cast::<PyTuple>()?)?;
                int_of(py, self.0.output(out, &sets))
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, got)
    }
}

impl Image {
    fn check(&self, sets: &Bound<'_, PyTuple>) -> PyResult<Vec<Set>> {
        let got = sets_of(sets)?;
        if got.len() != self.0.inputs() {
            return Err(PyValueError::new_err(format!(
                "{} sets for {} inputs",
                got.len(),
                self.0.inputs()
            )));
        }
        Ok(got)
    }
}
