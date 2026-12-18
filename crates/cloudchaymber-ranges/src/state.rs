//! `cloudchaymber.ranges.State` and its preimage sets.
//!
//! A preimage set ([`Rel`]) holds per branch flag `f`, register `i` and flag value `w` the bytes
//! the register holds where the flag is `w`, at [`at`]`(f, i, w)`.

use crate::links::Links;
use crate::why::Why;
use crate::{and, none, Set, FULL, ZERO};
use std::rc::Rc;

/// Per branch flag, register and value its preimage.
pub type Rel = [Set; 24];
/// A stack item or stored byte: its bytes and why.
pub type Item = (Set, Why);
/// The bytes of constant addresses stored on every path, ascending by address.
pub type Mem = Vec<(u32, Set, Why)>;
/// A flag's value set: bit `w` where it may be `w`.
pub const BOTH: u8 = 3;

/// The place in a [`Rel`] of flag `f`'s value `w` for register `i`.
#[inline]
pub fn at(f: usize, i: usize, w: usize) -> usize {
    (f * 3 + i) * 2 + w
}

/// A flag's compare: `(pc, register, immediate)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cmp {
    pub pc: u32,
    pub arg: u8,
    pub opd: Option<u32>,
}

/// A register's table load: its index register and the loads' PCs, ascending.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Src {
    pub j: u8,
    pub ats: Rc<Vec<u32>>,
}

/// What holds before an instruction (`cloudchaymber.ranges.State`).
#[derive(Clone, Debug)]
pub struct State {
    pub regs: [Set; 3],
    pub why: [Why; 3],
    pub rel: Rc<Rel>,
    pub d: u8,
    pub fsrc: [Option<Cmp>; 4],
    pub stack: Option<Rc<Vec<Item>>>,
    pub mem: Rc<Mem>,
    pub src: [Option<Src>; 3],
    pub links: Links,
}

impl PartialEq for State {
    fn eq(&self, b: &State) -> bool {
        self.regs == b.regs
            && self.why == b.why
            && self.d == b.d
            && self.fsrc == b.fsrc
            && self.src == b.src
            && self.rel == b.rel
            && self.stack == b.stack
            && (Rc::ptr_eq(&self.mem, &b.mem) || self.mem == b.mem)
            && self.links == b.links
    }
}

/// Per branch flag of preimage set `rel` its value set.
pub fn possible(rel: &Rel) -> [u8; 4] {
    let mut out = [0; 4];
    for (f, o) in out.iter_mut().enumerate() {
        *o = !none(rel[at(f, 0, 0)]) as u8 | (!none(rel[at(f, 0, 1)]) as u8) << 1;
    }
    out
}

/// `rel` with a flag value some register's preimage excludes excluded for every one.
pub fn consistent(mut rel: Rel) -> Rel {
    for f in 0..4 {
        for w in 0..2 {
            if (0..3).any(|i| none(rel[at(f, i, w)])) {
                for i in 0..3 {
                    rel[at(f, i, w)] = ZERO;
                }
            }
        }
    }
    rel
}

/// `rel` with each register's preimages kept to its bytes `regs`.
pub fn kept(mut rel: Rel, regs: &[Set; 3]) -> Rel {
    for f in 0..4 {
        for i in 0..3 {
            for w in 0..2 {
                rel[at(f, i, w)] = and(rel[at(f, i, w)], regs[i]);
            }
        }
    }
    rel
}

/// The preimage set of `regs` unrelated to the branch flags, each flag's values `flags`.
pub fn unrelated(regs: &[Set; 3], flags: [u8; 4]) -> Rel {
    let mut rel = [ZERO; 24];
    for (f, fl) in flags.iter().enumerate() {
        for (i, &r) in regs.iter().enumerate() {
            for w in 0..2 {
                if fl >> w & 1 != 0 {
                    rel[at(f, i, w)] = r;
                }
            }
        }
    }
    rel
}

/// `(v, why)`, no reasons where `v` is every byte.
#[inline]
pub fn of(v: Set, why: Why) -> Item {
    (v, if v == FULL { crate::why::EMPTY } else { why })
}

/// The byte stored at `addr`.
pub fn mem_get(mem: &Mem, addr: u32) -> Option<Item> {
    mem.binary_search_by_key(&addr, |e| e.0)
        .ok()
        .map(|k| (mem[k].1, mem[k].2))
}

/// The stack's depth, 0 where unknown.
pub fn depth(stack: &Option<Rc<Vec<Item>>>) -> usize {
    stack.as_ref().map_or(0, |s| s.len())
}

/// `stack` with `item` on top, unknown past the depth.
pub fn push(stack: &Option<Rc<Vec<Item>>>, item: Item) -> Option<Rc<Vec<Item>>> {
    let s = stack.as_ref()?;
    if s.len() >= crate::DEPTH {
        return None;
    }
    let mut v = (**s).clone();
    v.push(item);
    Some(Rc::new(v))
}

/// `stack` without its top `n` items, unknown where it holds fewer.
pub fn pop(stack: &Option<Rc<Vec<Item>>>, n: usize) -> Option<Rc<Vec<Item>>> {
    let s = stack.as_ref()?;
    (s.len() >= n).then(|| Rc::new(s[..s.len() - n].to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::one;

    #[test]
    fn preimages() {
        let regs = [one(1), one(2), FULL];
        let rel = unrelated(&regs, [BOTH, 1, 2, 0]);
        assert_eq!(possible(&rel), [3, 1, 2, 0]);
        assert_eq!(rel[at(1, 1, 0)], one(2));
        let rel = kept(rel, &[one(1), ZERO, FULL]);
        assert_eq!(possible(&consistent(rel)), [0, 0, 0, 0]);
        assert_eq!(of(FULL, 3), (FULL, 0));
        let s = Some(Rc::new(vec![(one(1), 0)]));
        assert_eq!(depth(&push(&s, (one(2), 0))), 2);
        assert!(pop(&s, 2).is_none() && pop(&None, 1).is_none());
        assert_eq!(depth(&pop(&s, 1)), 0);
        let mut deep = s.clone();
        for _ in 0..crate::DEPTH {
            deep = push(&deep, (one(0), 0));
        }
        assert!(deep.is_none());
        assert_eq!(mem_get(&vec![(4, one(1), 0)], 4), Some((one(1), 0)));
        assert_eq!(mem_get(&vec![], 4), None);
    }
}
