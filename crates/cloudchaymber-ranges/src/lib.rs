//! The index-range analysis of `cloudchaymber.ranges`, whole: its states ([`state::State`]),
//! their lattice, each opcode's transfer by its value-set image (cloudchaymber-sem's
//! [`cloudchaymber_sem::image::Image`]), the branch edges' refinements, the call summaries and
//! the worklist (cloudchaymber-flow's), giving the fixpoint `cloudchaymber.ranges.solved` gives.
//!
//! A byte set is a [`Set`]; a register's or flag's input or output a name code ([`A`] ..
//! [`S`]); a reason an interned string and a set of them an interned id ([`why::Reasons`]).

pub mod code;
pub mod links;
pub mod solve;
pub mod state;
pub mod transfer;
pub mod why;

pub use cloudchaymber_sem::image::{Set, FULL};
pub use rustc_hash::FxHashMap;

/// No byte.
pub const ZERO: Set = [0; 4];

/// Name codes of the value inputs and outputs (`cloudchaymber.flow.semantics.INPUTS`, `OUTPUTS`).
pub const A: u8 = 0;
pub const X: u8 = 1;
pub const Y: u8 = 2;
pub const SP: u8 = 3;
pub const M: u8 = 4;
pub const C: u8 = 5;
pub const Z: u8 = 6;
pub const I: u8 = 7;
pub const D: u8 = 8;
pub const V: u8 = 9;
pub const N: u8 = 10;
pub const S: u8 = 11;
/// The number of name codes.
pub const NAMES: usize = 12;
/// The name of each name code.
pub const NAME: [&str; NAMES] = ["A", "X", "Y", "SP", "M", "C", "Z", "I", "D", "V", "N", "S"];
/// The branch flags in preimage order (`cloudchaymber.flow.semantics.BRANCH_FLAGS`).
pub const BRANCH: [u8; 4] = [C, Z, N, V];
/// The stack's depth.
pub const DEPTH: usize = 16;

/// The name code of `name`, None for none.
pub fn name(name: &str) -> Option<u8> {
    NAME.iter().position(|&n| n == name).map(|k| k as u8)
}

/// The branch flag index of name code `n`, None where it is no branch flag.
pub fn branch(n: u8) -> Option<usize> {
    BRANCH.iter().position(|&f| f == n)
}

/// `a | b`.
#[inline]
pub fn or(a: Set, b: Set) -> Set {
    [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]]
}

/// `a & b`.
#[inline]
pub fn and(a: Set, b: Set) -> Set {
    [a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3]]
}

/// Whether `a` holds no byte.
#[inline]
pub fn none(a: Set) -> bool {
    a == ZERO
}

/// Whether `a` holds more than one byte.
#[inline]
pub fn many(a: Set) -> bool {
    a.iter().map(|w| w.count_ones()).sum::<u32>() > 1
}

/// The set of byte `b` alone, none past the bytes.
#[inline]
pub fn one(b: u64) -> Set {
    let mut s = ZERO;
    if b < 256 {
        s[(b >> 6) as usize] = 1 << (b & 63);
    }
    s
}

/// Whether `a` holds byte `b`.
#[inline]
pub fn has(a: Set, b: u32) -> bool {
    b < 256 && a[(b >> 6) as usize] >> (b & 63) & 1 != 0
}

/// A small set of the bits of `v`.
#[inline]
pub fn small(v: u64) -> Set {
    [v, 0, 0, 0]
}

/// The bytes of `a`, ascending.
pub fn members(a: Set) -> impl Iterator<Item = u32> {
    (0..4u32).flat_map(move |k| {
        let mut w = a[k as usize];
        std::iter::from_fn(move || {
            (w != 0).then(|| {
                let b = w.trailing_zeros();
                w &= w - 1;
                k * 64 + b
            })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sets() {
        let s = or(one(3), one(200));
        assert_eq!(members(s).collect::<Vec<_>>(), vec![3, 200]);
        assert!(many(s) && !many(one(7)) && has(s, 200) && !has(s, 4));
        assert!(none(one(256)) && !has(FULL, 256));
        assert_eq!(and(s, one(3)), one(3));
        assert_eq!(name("SP"), Some(SP));
        assert_eq!(branch(V), Some(3));
        assert_eq!(branch(A), None);
    }
}
