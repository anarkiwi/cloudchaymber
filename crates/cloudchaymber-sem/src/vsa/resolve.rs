//! `vsa.resolve.Tables._fresh`: a path's forward value-set run from an unknown state,
//! splitting per index value at the indexed loads asked for.

use std::rc::Rc;

use super::set::{and8, iter8, min8, one8, Dense, Set, B8, NONE8, TOP8};
use super::step::{
    flag_slot, info, step, Fo, Index, Mem, Memory, Ov, Regs, Res, Unsupported, View, BRANCH_FLAGS,
    EXEC, FALLTHRU, TAKEN,
};
use cloudchaymber_pcode::CtrlKind;

const FLAGS: [usize; 6] = [8, 9, 10, 11, 13, 14];

/// A table byte a split read: its address and the load `(pc, base, first)`.
pub type Cell = (u16, (u16, u32, i64));

/// A state reaching the transfer: its split key, targets and table cells.
pub struct Out {
    pub key: Vec<u8>,
    pub targets: Set,
    pub cells: Vec<Cell>,
}

/// One step of one state: the addresses it read and wrote, and the least byte an indexed
/// load may read.
pub struct Trace {
    pub reads: Box<Dense>,
    pub writes: Box<Dense>,
    pub first: Option<u32>,
}

/// The resolver's bytes: memory and constant bytes, and the written and owned bytes
/// (nonzero: true), each 65536 long.
pub struct Tables<'a> {
    pub mem: Mem<'a>,
    pub written: &'a [u8],
    pub owned: &'a [u8],
}

#[derive(Clone)]
struct State {
    regs: Regs,
    ov: Rc<Ov>,
    fo: Fo,
    key: Vec<u8>,
    cells: Vec<Cell>,
}

/// `resolve.unknown`.
pub fn unknown() -> Regs {
    let mut regs = [one8(0); 16];
    regs[0] = TOP8;
    regs[1] = TOP8;
    regs[2] = TOP8;
    regs[3] = one8(0xFF);
    for f in FLAGS {
        regs[f] = [3, 0, 0, 0];
    }
    regs
}

fn two(b0: bool, b1: bool) -> B8 {
    [b0 as u64 | (b1 as u64) << 1, 0, 0, 0]
}

/// `smc._carry`.
pub(super) fn carry(fo: &Fo, wrote: u16, new: &Fo) -> Fo {
    let mut out: Fo = [None; 4];
    for (k, o) in fo.iter().enumerate() {
        if let Some(o) = o {
            if wrote >> BRANCH_FLAGS[k] & 1 == 0 && wrote >> o.0 & 1 == 0 {
                out[k] = Some(*o);
            }
        }
    }
    for (k, o) in new.iter().enumerate() {
        if o.is_some() {
            out[k] = *o;
        }
    }
    out
}

/// `smc._refine`: `(regs, fo)` restricted to `flag == value`, None when nothing remains.
pub(super) fn refine(mut regs: Regs, fo: &Fo, flag: u8, value: u32) -> Option<(Regs, Fo)> {
    let Some(Some(o)) = flag_slot(flag).map(|k| fo[k]) else {
        return Some((regs, *fo));
    };
    let r = o.0 as usize;
    let keep = if value == 0 { o.1 } else { o.2 };
    regs[r] = and8(&regs[r], &keep);
    if regs[r] == NONE8 {
        return None;
    }
    let mut out = *fo;
    for (k, e) in fo.iter().enumerate() {
        if let Some((q, m0, m1)) = e {
            if *q as usize == r {
                let (a, b) = (and8(m0, &keep), and8(m1, &keep));
                out[k] = Some((*q, a, b));
                let f = BRANCH_FLAGS[k] as usize;
                regs[f] = and8(&regs[f], &two(a != NONE8, b != NONE8));
            }
        }
    }
    Some((regs, out))
}

/// `resolve._pin`: register `r` fixed to `v`.
fn pin(regs: &Regs, fo: &Fo, r: usize, v: u32) -> (Regs, Fo) {
    let mut regs = *regs;
    let keep = one8(v);
    regs[r] = keep;
    let mut out = *fo;
    for (k, e) in fo.iter().enumerate() {
        if let Some((q, m0, m1)) = e {
            if *q as usize == r {
                let (a, b) = (and8(m0, &keep), and8(m1, &keep));
                out[k] = Some((*q, a, b));
                let f = BRANCH_FLAGS[k] as usize;
                regs[f] = and8(&regs[f], &two(a != NONE8, b != NONE8));
            }
        }
    }
    (regs, out)
}

/// `resolve._base`: the index register, base and wrap of the indexed load `op`.
fn base(op: u8, pc: u16, view: &mut View) -> Option<(Index, u32)> {
    let idx = info(op).index?;
    let (a1, a2) = (pc.wrapping_add(1), pc.wrapping_add(2));
    let mut b = if idx.abs {
        view.word(a1, a2)
    } else {
        Set::Small(view.byte(a1))
    };
    if idx.indy {
        if let Some(z) = b.single() {
            b = view.word(z as u16, ((z + 1) & 0xFF) as u16);
        }
    }
    b.single().map(|v| (idx, v))
}

impl Tables<'_> {
    /// `Tables._splits`: `st` split per value of the indexed load's index.
    fn splits(&self, op: u8, pc: u16, st: State, first: i64, out: &mut Vec<State>) -> Res<()> {
        let got = base(op, pc, &mut View::new(&self.mem, st.ov.clone(), false));
        let Some((idx, b)) = got.filter(|_| !st.ov.any) else {
            out.push(st);
            return Ok(());
        };
        let vals: Vec<u32> = iter8(&st.regs[idx.reg]).collect();
        let addrs: Vec<u32> = vals.iter().map(|v| (b + v) & idx.wrap).collect();
        let lo = *addrs.first().ok_or(Unsupported)?;
        let many = vals.len() > 1;
        if many
            && self.written[lo as usize] != 0
            && self.owned[lo as usize] == 0
            && !st.ov.contains(lo as u16)
        {
            out.push(st);
            return Ok(());
        }
        let own = (pc, b, first);
        for (&v, &a) in vals.iter().zip(&addrs) {
            let (regs, fo) = if many {
                pin(&st.regs, &st.fo, idx.reg, v)
            } else {
                (st.regs, st.fo)
            };
            let mut key = st.key.clone();
            if many {
                key.push(v as u8);
            }
            let mut cells = st.cells.clone();
            if !st.ov.contains(a as u16) {
                cells.push((a as u16, own));
            }
            out.push(State {
                regs,
                ov: st.ov.clone(),
                fo,
                key,
                cells,
            });
        }
        Ok(())
    }

    /// The run of `path` (`(pc, kind of the edge to the next)`), split at the path indices
    /// `split` (`(index, first)`), traced when `traced`; no result past `splits` states
    /// after a step.
    pub fn fresh(
        &self,
        path: &[(u16, Option<i64>)],
        split: &[(usize, i64)],
        traced: bool,
        splits: usize,
    ) -> Res<(Vec<Out>, Vec<Trace>)> {
        let mut states = vec![State {
            regs: unknown(),
            ov: Rc::new(Ov::default()),
            fo: [None; 4],
            key: vec![],
            cells: vec![],
        }];
        let mut out = vec![];
        let mut trace = vec![];
        for (i, &(pc, flag)) in path.iter().enumerate() {
            let op = self.mem.m[pc as usize];
            let inf = info(op);
            let first_at = split.iter().find(|s| s.0 == i).map(|s| s.1);
            let mut nxt = vec![];
            let mut parts = vec![];
            for st0 in states {
                match first_at {
                    Some(first) => self.splits(op, pc, st0, first, &mut parts)?,
                    None => parts.push(st0),
                }
                for st in parts.drain(..) {
                    let mut view = View::new(&self.mem, st.ov.clone(), traced);
                    let mut origins: Fo = [None; 4];
                    let mut regs = st.regs;
                    let succ = step(op, pc, &mut regs, &mut view, Some(&mut origins))?;
                    if traced {
                        let got = base(op, pc, &mut View::new(&self.mem, st.ov.clone(), false));
                        let first = got.and_then(|(idx, b)| {
                            let r = &st.regs[idx.reg];
                            (*r != NONE8).then(|| (b + min8(r)) & idx.wrap)
                        });
                        trace.push(Trace {
                            reads: view.reads.take().unwrap(),
                            writes: view.writes.take().unwrap(),
                            first,
                        });
                    }
                    let fo = carry(&st.fo, inf.writes, &origins);
                    if !traced && nxt.len() > splits {
                        return Ok((vec![], trace));
                    }
                    if i + 1 == path.len() {
                        let mut tg = Set::default();
                        for s in &succ {
                            if s.kind != FALLTHRU {
                                tg = tg.or(&s.targets);
                            }
                        }
                        out.push(Out {
                            key: st.key.clone(),
                            targets: tg,
                            cells: st.cells.clone(),
                        });
                        continue;
                    }
                    let to = path[i + 1].0 as u32;
                    for s in succ {
                        if Some(s.kind as i64) != flag || !s.targets.has(to) {
                            continue;
                        }
                        let cut = if s.kind != EXEC {
                            let CtrlKind::Br { flag: bf, pol } = inf.ctrl else {
                                return Err(Unsupported);
                            };
                            refine(s.regs, &fo, bf, pol as u32 ^ (s.kind != TAKEN) as u32)
                        } else {
                            Some((s.regs, fo))
                        };
                        if let Some((regs, fo)) = cut {
                            nxt.push(State {
                                regs,
                                ov: view.ov.clone(),
                                fo,
                                key: st.key.clone(),
                                cells: st.cells.clone(),
                            });
                        }
                    }
                }
            }
            states = nxt;
            if states.len() > splits {
                return Ok((vec![], trace));
            }
        }
        Ok((out, trace))
    }
}
