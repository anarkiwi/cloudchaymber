//! The analysis' fixpoint, stepped as `cloudchaymber.flow.solve` (`_native.flow`) steps it:
//! least rank in the reverse postorder first, ties by first queueing; a state joined into a
//! node's requeues it only on a change; calls by summaries; then the orphan rounds.

use crate::state::State;
use crate::transfer::{Analysis, Tag};
use cloudchaymber_flow::{Order, Worklist};
use std::borrow::Cow;
use std::rc::Rc;

/// A fixpoint: per node id its state, the nodes in the order first reached, per callee its
/// exit state and the callees in the order first left, and per node its steps in the order
/// first stepped.
#[derive(Clone)]
pub struct Solution {
    pub inn: Vec<Option<State>>,
    pub reached: Vec<u32>,
    pub exit: Vec<Option<State>>,
    pub left: Vec<u32>,
    pub steps: Vec<(u32, u64)>,
}

/// `until(node, state, analysis)`: whether the solve ends once `state` is joined at a watched
/// node.
pub type Until<'u, E> = dyn FnMut(u32, &State, &Analysis) -> Result<bool, E> + 'u;

struct Run<'r, 'c, 'a, 'u, E> {
    a: &'r mut Analysis<'c, 'a>,
    inn: Vec<Option<Rc<State>>>,
    reached: Vec<u32>,
    exit: Vec<Option<Rc<State>>>,
    left: Vec<u32>,
    sight: Vec<u32>,
    seen: Vec<u32>,
    steps: Vec<u64>,
    stepped: Vec<u32>,
    work: Worklist<u32>,
    watched: &'r [bool],
    until: &'r mut Until<'u, E>,
    halted: bool,
}

impl<E> Run<'_, '_, '_, '_, E> {
    /// Join `s` into node `n`'s state, queueing it on a change.
    fn put(&mut self, n: u32, s: Option<Cow<State>>) -> Result<(), E> {
        let k = n as usize;
        let Some(s) = s else { return Ok(()) };
        if !self.a.code.graph.node[k] {
            return Ok(());
        }
        let new = match &self.inn[k] {
            None => {
                self.reached.push(n);
                s.into_owned()
            }
            Some(old) => {
                let (new, grown) = self.a.joined(old, &s);
                if !grown {
                    return Ok(());
                }
                new
            }
        };
        let new = Rc::new(new);
        self.inn[k] = Some(new.clone());
        if self.sight[k] == u32::MAX {
            self.sight[k] = self.seen.len() as u32;
            self.seen.push(n);
        }
        self.work.push(self.sight[k], self.a.code.graph.rank[k]);
        if self.watched[k] && (self.until)(n, &new, self.a)? {
            self.halted = true;
        }
        Ok(())
    }

    /// The state at call `n`'s return node from the state `s` before it.
    fn returned(&mut self, n: u32, s: &State) -> Option<State> {
        let g = &self.a.code.graph;
        let (callees, _) = g.calls[n as usize].as_ref().expect("a call");
        let known = !callees.is_empty() && callees.iter().all(|&f| g.node[f as usize]);
        if !known {
            return Some(self.a.unknown(s));
        }
        let mut got: Option<State> = None;
        for &f in callees {
            if let Some(e) = self.exit[f as usize].clone() {
                let r = self.a.leave(s, &e, f);
                got = Some(match got {
                    None => r,
                    Some(g) => self.a.join(&g, &r),
                });
            }
        }
        got
    }

    /// Join `s` into callee `f`'s exit; only on a change requeue its callers' returns.
    fn leave(&mut self, f: u32, s: &State) -> Result<(), E> {
        let k = f as usize;
        let new = match &self.exit[k] {
            None => {
                self.left.push(f);
                s.clone()
            }
            Some(old) => {
                let (new, grown) = self.a.joined(old, s);
                if !grown {
                    return Ok(());
                }
                new
            }
        };
        self.exit[k] = Some(Rc::new(new));
        let code = self.a.code;
        for &q in &code.graph.callers[k] {
            if let Some(sq) = self.inn[q as usize].clone() {
                let ret = code.graph.calls[q as usize].as_ref().expect("a call").1;
                let r = self.returned(q, &sq);
                self.put(ret, r.map(Cow::Owned))?;
            }
        }
        Ok(())
    }

    /// Propagate node `n`'s state along its edges.
    fn step(&mut self, n: u32) -> Result<(), E> {
        let k = n as usize;
        if self.steps[k] == 0 {
            self.stepped.push(n);
        }
        self.steps[k] += 1;
        let s = self.inn[k].clone().expect("a reached node");
        let code = self.a.code;
        let g = &code.graph;
        if let Some((callees, ret)) = &g.calls[k] {
            for &f in callees {
                let e = self.a.enter(&s);
                self.put(f, Some(Cow::Owned(e)))?;
            }
            let r = self.returned(n, &s);
            return self.put(*ret, r.map(Cow::Owned));
        }
        for (tag, out) in self.a.transfer(n, &s) {
            match tag {
                Tag::Return => {
                    for &f in g.rets[k].as_ref().expect("a return") {
                        self.leave(f, &out)?;
                    }
                }
                Tag::Form(fx) => {
                    for &q in &g.succ[k] {
                        let e = self.a.edge(n, fx, q, &out);
                        self.put(q, e)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn run(&mut self, orphans: bool) -> Result<(), E> {
        let code = self.a.code;
        let g = &code.graph;
        let mut init: Vec<u32> = Vec::new();
        for &e in &g.entries {
            if !init.contains(&e) {
                init.push(e);
            }
        }
        for e in init {
            let s = self.a.top(Some(Rc::new(Vec::new())), 1);
            self.put(e, Some(Cow::Owned(s)))?;
        }
        loop {
            while let Some(i) = self.work.pop() {
                if self.halted {
                    return Ok(());
                }
                self.step(self.seen[i as usize])?;
            }
            if self.halted || !orphans {
                return Ok(());
            }
            let got: Vec<u32> = g
                .order
                .iter()
                .copied()
                .filter(|&n| {
                    self.inn[n as usize].is_none()
                        && !g.pred[n as usize]
                            .iter()
                            .any(|&p| self.inn[p as usize].is_some())
                })
                .collect();
            if got.is_empty() {
                return Ok(());
            }
            for n in got {
                let s = self.a.top(None, code.unknown_d());
                self.put(n, Some(Cow::Owned(s)))?;
            }
        }
    }
}

/// The fixpoint of analysis `a` over its code; `orphans` whether a node no reached node leads
/// to starts knowing nothing; `until` ends the solve once true of a state joined at a node
/// `watched` holds, the states then partial.
pub fn solve<E>(
    a: &mut Analysis,
    orphans: bool,
    watched: &[bool],
    until: &mut Until<'_, E>,
) -> Result<Solution, E> {
    resume(a, orphans, watched, until, None, &[])
}

/// Continue a completed solution with growing transfer facts at `changed` nodes.
/// The graph, node ids and reason interner must be preserved across rounds.
pub fn resume<E>(
    a: &mut Analysis,
    orphans: bool,
    watched: &[bool],
    until: &mut Until<'_, E>,
    previous: Option<Solution>,
    changed: &[u32],
) -> Result<Solution, E> {
    let n = a.code.graph.pcs.len();
    let mut run = Run {
        a,
        inn: vec![None; n],
        reached: Vec::new(),
        exit: vec![None; n],
        left: Vec::new(),
        sight: vec![u32::MAX; n],
        seen: Vec::new(),
        steps: vec![0; n],
        stepped: Vec::new(),
        work: Worklist::new(Order::Rpo),
        watched,
        until,
        halted: false,
    };
    if let Some(old) = previous {
        run.reached = old.reached;
        run.left = old.left;
        for &i in &run.left {
            let k = i as usize;
            run.exit[k] = old.exit[k].clone().map(Rc::new);
        }
        for (k, s) in old.inn.into_iter().enumerate() {
            run.inn[k] = s.map(Rc::new);
        }
        for &i in changed {
            let k = i as usize;
            if run.inn[k].is_some() {
                run.sight[k] = run.seen.len() as u32;
                run.seen.push(i);
                run.work.push(run.sight[k], run.a.code.graph.rank[k]);
            }
        }
    }
    run.run(orphans)?;
    let unwrap = |v: Vec<Option<Rc<State>>>| -> Vec<Option<State>> {
        v.into_iter()
            .map(|s| s.map(|s| Rc::try_unwrap(s).unwrap_or_else(|s| (*s).clone())))
            .collect()
    };
    let steps = run
        .stepped
        .iter()
        .map(|&n| (n, run.steps[n as usize]))
        .collect();
    Ok(Solution {
        inn: unwrap(run.inn),
        reached: run.reached,
        exit: unwrap(run.exit),
        left: run.left,
        steps,
    })
}
