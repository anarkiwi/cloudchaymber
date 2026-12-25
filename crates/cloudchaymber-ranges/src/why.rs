//! Reasons: each distinct string one [`Reason`], each distinct set of them one [`Why`], so that
//! equal sets compare by id and their unions are made once.

use rustc_hash::FxHashMap;
use std::rc::Rc;

/// An interned reason string.
pub type Reason = u32;
/// An interned set of reasons; [`EMPTY`] none.
pub type Why = u32;
/// The set of no reason.
pub const EMPTY: Why = 0;

/// The reasons and sets of them of one analysis.
#[derive(Clone)]
pub struct Reasons {
    texts: Vec<Rc<str>>,
    text_ids: FxHashMap<Rc<str>, Reason>,
    sets: Vec<Rc<[Reason]>>,
    set_ids: FxHashMap<Rc<[Reason]>, Why>,
    unions: FxHashMap<(Why, Why), Why>,
    adds: FxHashMap<(Why, Reason), Why>,
}

impl Default for Reasons {
    fn default() -> Self {
        Self::new()
    }
}

impl Reasons {
    /// Reasons holding only the empty set.
    pub fn new() -> Self {
        let empty: Rc<[Reason]> = Rc::from(Vec::new());
        let mut set_ids = FxHashMap::default();
        set_ids.insert(empty.clone(), EMPTY);
        Reasons {
            texts: Vec::new(),
            text_ids: FxHashMap::default(),
            sets: vec![empty],
            set_ids,
            unions: FxHashMap::default(),
            adds: FxHashMap::default(),
        }
    }

    /// The reason of `text`.
    pub fn reason(&mut self, text: &str) -> Reason {
        if let Some(&r) = self.text_ids.get(text) {
            return r;
        }
        let r = self.texts.len() as Reason;
        let t: Rc<str> = Rc::from(text);
        self.texts.push(t.clone());
        self.text_ids.insert(t, r);
        r
    }

    /// The text of reason `r`.
    pub fn text(&self, r: Reason) -> &str {
        &self.texts[r as usize]
    }

    /// The set of the ascending, distinct `reasons`.
    fn set(&mut self, reasons: Vec<Reason>) -> Why {
        if let Some(&w) = self.set_ids.get(reasons.as_slice()) {
            return w;
        }
        let w = self.sets.len() as Why;
        let s: Rc<[Reason]> = Rc::from(reasons);
        self.sets.push(s.clone());
        self.set_ids.insert(s, w);
        w
    }

    /// The reasons of set `w`, ascending by id.
    pub fn members(&self, w: Why) -> &[Reason] {
        &self.sets[w as usize]
    }

    /// The set of reason `r` alone.
    pub fn single(&mut self, r: Reason) -> Why {
        self.add(EMPTY, r)
    }

    /// The union of `a` and `b`.
    pub fn union(&mut self, a: Why, b: Why) -> Why {
        if a == b || b == EMPTY {
            return a;
        }
        if a == EMPTY {
            return b;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&w) = self.unions.get(&key) {
            return w;
        }
        let (x, y) = (&self.sets[a as usize], &self.sets[b as usize]);
        let mut out = Vec::with_capacity(x.len() + y.len());
        let (mut i, mut j) = (0, 0);
        while i < x.len() && j < y.len() {
            match x[i].cmp(&y[j]) {
                std::cmp::Ordering::Less => {
                    out.push(x[i]);
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    out.push(y[j]);
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    out.push(x[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        out.extend_from_slice(&x[i..]);
        out.extend_from_slice(&y[j..]);
        let w = self.set(out);
        self.unions.insert(key, w);
        w
    }

    /// Set `a` with reason `r`.
    pub fn add(&mut self, a: Why, r: Reason) -> Why {
        if let Some(&w) = self.adds.get(&(a, r)) {
            return w;
        }
        let x = &self.sets[a as usize];
        let w = match x.binary_search(&r) {
            Ok(_) => a,
            Err(k) => {
                let mut out = Vec::with_capacity(x.len() + 1);
                out.extend_from_slice(&x[..k]);
                out.push(r);
                out.extend_from_slice(&x[k..]);
                self.set(out)
            }
        };
        self.adds.insert((a, r), w);
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interned() {
        let mut r = Reasons::new();
        let (a, b) = (r.reason("a"), r.reason("b"));
        assert_eq!(r.reason("a"), a);
        assert_eq!(r.text(b), "b");
        let (wa, wb) = (r.single(a), r.single(b));
        let ab = r.union(wa, wb);
        assert_eq!(r.union(wb, wa), ab);
        assert_eq!(r.add(wa, b), ab);
        assert_eq!(r.add(ab, a), ab);
        assert_eq!(r.members(ab), &[a, b]);
        assert_eq!(r.union(ab, EMPTY), ab);
        assert_eq!(r.union(EMPTY, ab), ab);
        assert_eq!(r.union(ab, wa), ab);
        assert!(Reasons::default().members(EMPTY).is_empty());
    }
}
