//! `cloudchaymber.flow.lattice.Links`: values related through shared roots, `roots` the values
//! each root may hold and `links` per slot its root and entries (per root value the bytes the
//! slot holds there), the slots in the order Python's dict keeps them.

use crate::{and, has, none, one, or, Set, ZERO};
use std::rc::Rc;

/// A root: the PC and register of the values it names.
pub type Rid = (u32, u8);

/// A slot a link may hold: a register, a stack item (from the bottom) or a stored byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Slot {
    Reg(u8),
    Stack(u32),
    Mem(u32),
}

/// Per root value the bytes a slot holds there, ascending by root value.
pub type Entries = Rc<Vec<(u8, Set)>>;

/// A slot's root and entries.
#[derive(Clone, Debug)]
pub struct Link {
    pub rid: Rid,
    pub entries: Entries,
}

/// The links of a state.
#[derive(Clone, Debug)]
pub struct Links {
    /// Per root its values, ascending by root.
    pub roots: Rc<Vec<(Rid, Set)>>,
    /// Per slot its link, in insertion order.
    pub links: Rc<Vec<(Slot, Link)>>,
}

impl PartialEq for Links {
    fn eq(&self, b: &Links) -> bool {
        if Rc::ptr_eq(&self.links, &b.links) && Rc::ptr_eq(&self.roots, &b.roots) {
            return true;
        }
        self.roots == b.roots
            && self.links.len() == b.links.len()
            && self.links.iter().all(|(k, l)| {
                b.get(*k)
                    .is_some_and(|m| m.rid == l.rid && same(&m.entries, &l.entries))
            })
    }
}

/// Whether entries `a` and `b` are equal.
pub fn same(a: &Entries, b: &Entries) -> bool {
    Rc::ptr_eq(a, b) || a == b
}

/// The bytes of `entries`' values mapped each through `rows`.
pub fn mapped(entries: &Entries, rows: &[Set]) -> Entries {
    Rc::new(
        entries
            .iter()
            .map(|&(r, e)| {
                (
                    r,
                    crate::members(e).fold(ZERO, |acc, b| or(acc, rows[b as usize])),
                )
            })
            .collect(),
    )
}

impl Links {
    /// No links.
    pub fn top() -> Links {
        Links {
            roots: Rc::new(Vec::new()),
            links: Rc::new(Vec::new()),
        }
    }

    /// The link of `slot`.
    pub fn get(&self, slot: Slot) -> Option<&Link> {
        self.links.iter().find(|(k, _)| *k == slot).map(|(_, l)| l)
    }

    /// The values root `rid` may hold.
    pub fn root(&self, rid: Rid) -> Set {
        match self.roots.binary_search_by(|(r, _)| r.cmp(&rid)) {
            Ok(k) => self.roots[k].1,
            Err(_) => panic!("no root {rid:?}"),
        }
    }

    /// `(roots, links)` keeping the roots some link names.
    fn gc(roots: &[(Rid, Set)], links: Vec<(Slot, Link)>) -> Links {
        let roots = roots
            .iter()
            .filter(|(r, _)| links.iter().any(|(_, l)| l.rid == *r))
            .copied()
            .collect();
        Links {
            roots: Rc::new(roots),
            links: Rc::new(links),
        }
    }

    /// These links with `slot` linked as `got`, or unlinked for None.
    pub fn link(&self, slot: Slot, got: Option<Link>) -> Links {
        let mut links = (*self.links).clone();
        let at = links.iter().position(|(k, _)| *k == slot);
        match (got, at) {
            (None, None) => return self.clone(),
            (None, Some(k)) => {
                links.remove(k);
            }
            (Some(l), Some(k)) => links[k].1 = l,
            (Some(l), None) => links.push((slot, l)),
        }
        Links::gc(&self.roots, links)
    }

    /// These links with only the slots `keep` holds linked.
    pub fn drop(&self, keep: impl Fn(Slot) -> bool) -> Links {
        if self.links.iter().all(|(k, _)| keep(*k)) {
            return self.clone();
        }
        let links = self
            .links
            .iter()
            .filter(|(k, _)| keep(*k))
            .cloned()
            .collect();
        Links::gc(&self.roots, links)
    }

    /// These links with `slot` the root `rid` holding `values` by `entries`; the slots linked
    /// to an earlier `rid` unlinked.
    pub fn rooted(&self, slot: Slot, rid: Rid, values: Set, entries: Entries) -> Links {
        let mut links: Vec<(Slot, Link)> = self
            .links
            .iter()
            .filter(|(_, l)| l.rid != rid)
            .cloned()
            .collect();
        let l = Link { rid, entries };
        match links.iter().position(|(k, _)| *k == slot) {
            Some(k) => links[k].1 = l,
            None => links.push((slot, l)),
        }
        let mut roots = (*self.roots).clone();
        match roots.binary_search_by(|(r, _)| r.cmp(&rid)) {
            Ok(k) => roots[k].1 = values,
            Err(k) => roots.insert(k, (rid, values)),
        }
        Links::gc(&roots, links)
    }

    /// `(links, changed)`: these links with `slot` kept to bytes `v` and every slot linked to
    /// its root to the root values left, `changed` the slots whose bytes shrank with their
    /// bytes; None where no root value is left.
    #[allow(clippy::type_complexity)]
    pub fn narrow(&self, slot: Slot, v: Set) -> Option<(Links, Vec<(Slot, Set)>)> {
        let Some(link) = self.get(slot) else {
            return Some((self.clone(), Vec::new()));
        };
        let rid = link.rid;
        let live = self.root(rid);
        let mut keep = ZERO;
        for &(r, e) in link.entries.iter() {
            if !none(and(e, v)) {
                keep = or(keep, one(r as u64));
            }
        }
        keep = and(keep, live);
        if none(keep) {
            return None;
        }
        if keep == live {
            return Some((self.clone(), Vec::new()));
        }
        let mut roots = (*self.roots).clone();
        if let Ok(k) = roots.binary_search_by(|(r, _)| r.cmp(&rid)) {
            roots[k].1 = keep;
        }
        let mut links = (*self.links).clone();
        let mut changed = Vec::new();
        for (k, l) in links.iter_mut() {
            if l.rid != rid {
                continue;
            }
            let (mut before, mut after) = (ZERO, ZERO);
            let mut new = Vec::new();
            for &(x, e) in l.entries.iter() {
                if has(live, x as u32) {
                    before = or(before, e);
                    if has(keep, x as u32) {
                        new.push((x, e));
                        after = or(after, e);
                    }
                }
            }
            l.entries = Rc::new(new);
            if after != before {
                changed.push((*k, after));
            }
        }
        Some((
            Links {
                roots: Rc::new(roots),
                links: Rc::new(links),
            },
            changed,
        ))
    }

    /// `(join, grown)`: the links both hold to one root, root value by root value, its values
    /// those of either; and whether they differ from these.
    pub fn join(&self, b: &Links) -> (Links, bool) {
        if Rc::ptr_eq(&self.links, &b.links) && Rc::ptr_eq(&self.roots, &b.roots) {
            return (self.clone(), false);
        }
        let mut grown = false;
        let mut links = Vec::with_capacity(self.links.len());
        for (k, la) in self.links.iter() {
            let Some(lb) = b.get(*k) else {
                grown = true;
                continue;
            };
            if lb.rid != la.rid {
                grown = true;
                continue;
            }
            if same(&lb.entries, &la.entries) {
                links.push((*k, la.clone()));
                continue;
            }
            let (x, y) = (&la.entries, &lb.entries);
            let mut e = Vec::with_capacity(x.len().max(y.len()));
            let mut more = false;
            let (mut i, mut j) = (0, 0);
            while i < x.len() || j < y.len() {
                if j == y.len() || (i < x.len() && x[i].0 < y[j].0) {
                    e.push(x[i]);
                    i += 1;
                } else if i == x.len() || y[j].0 < x[i].0 {
                    e.push(y[j]);
                    more = true;
                    j += 1;
                } else {
                    let v = or(x[i].1, y[j].1);
                    more |= v != x[i].1;
                    e.push((x[i].0, v));
                    i += 1;
                    j += 1;
                }
            }
            let entries = if more {
                grown = true;
                Rc::new(e)
            } else {
                la.entries.clone()
            };
            links.push((
                *k,
                Link {
                    rid: la.rid,
                    entries,
                },
            ));
        }
        let mut roots: Vec<(Rid, Set)> = Vec::new();
        for (_, l) in &links {
            if let Err(k) = roots.binary_search_by(|(r, _)| r.cmp(&l.rid)) {
                roots.insert(k, (l.rid, or(self.root(l.rid), b.root(l.rid))));
            }
        }
        grown |= *roots != *self.roots;
        if !grown {
            return (self.clone(), false);
        }
        let out = Links {
            roots: Rc::new(roots),
            links: Rc::new(links),
        };
        (out, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ident(values: &[u64]) -> Entries {
        Rc::new(values.iter().map(|&v| (v as u8, one(v))).collect())
    }

    #[test]
    fn narrowed_through_the_root() {
        let rid = (0x1000, 0);
        let vals = or(or(one(1), one(2)), one(3));
        let a = Links::top().rooted(Slot::Reg(0), rid, vals, ident(&[1, 2, 3]));
        let a = a.link(Slot::Mem(0x10), a.get(Slot::Reg(0)).cloned());
        let (b, changed) = a.narrow(Slot::Reg(0), or(one(1), one(2))).unwrap();
        assert_eq!(b.root(rid), or(one(1), one(2)));
        assert_eq!(
            changed,
            vec![
                (Slot::Reg(0), or(one(1), one(2))),
                (Slot::Mem(0x10), or(one(1), one(2)))
            ]
        );
        assert!(a.narrow(Slot::Reg(0), one(9)).is_none());
        assert_eq!(a.narrow(Slot::Reg(1), one(9)).unwrap().0, a);
        assert!(a.narrow(Slot::Reg(0), vals).unwrap().1.is_empty());
        let (j, grown) = a.join(&b);
        assert!(j == a && !grown);
        assert!(a.join(&a).0 == a);
        let (j, grown) = b.join(&a);
        assert!(grown && j.root(rid) == vals);
        let c = a.drop(|k| k != Slot::Mem(0x10));
        assert!(c.get(Slot::Mem(0x10)).is_none() && c != a);
        assert_eq!(a.drop(|_| true), a);
        let u = a.link(Slot::Reg(0), None).link(Slot::Mem(0x10), None);
        assert!(u.roots.is_empty() && u.link(Slot::Reg(1), None) == u);
        assert!(a.join(&u).0.links.is_empty() && a.join(&u).1);
        let rows = vec![one(7); 256];
        assert_eq!(*mapped(&ident(&[1]), &rows), vec![(1, one(7))]);
    }
}
