//! The analysis' transfer, edge refinement, join and call summaries (`cloudchaymber.ranges`'s
//! `apply`, `_refine`, `RegState.join` and `_calls`), each step as Python takes it.

use crate::code::{Code, Ctrl, Form, MFrom, Mode, Op, Role, Stack, Value};
use crate::links::{mapped, Entries, Link, Links, Rid, Slot};
use crate::state::{
    at, consistent, depth, kept, mem_get, of, pop, possible, push, unrelated, Cmp, Item, Mem, Rel,
    Src, State, BOTH,
};
use crate::why::{Reason, Reasons, Why, EMPTY};
use crate::{and, has, many, members, none, one, or, small, Set, FULL, M, NAME, ZERO};
use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::rc::Rc;

/// Where an operand's bytes come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Via {
    None,
    Imm,
    Mem,
    Code,
    Runs,
    Data,
    Stack,
}

/// `M` of an instruction: its bytes, why it holds them, where they come from and the load's
/// own reason.
#[derive(Clone, Copy, Debug)]
struct Operand {
    v: Set,
    why: Why,
    via: Via,
    load: Option<Reason>,
}

const UNREAD: Operand = Operand {
    v: FULL,
    why: EMPTY,
    via: Via::None,
    load: None,
};

/// One instruction's transfer (`cloudchaymber.ranges._Op`).
struct Insn<'r, 'a> {
    pc: u32,
    fx: usize,
    r: &'r Role,
    v: &'r Op<'a>,
    opd: Option<u32>,
    m: Operand,
}

impl Insn<'_, '_> {
    /// The text of the reason the operation adds to the values it derives.
    fn step(&self) -> String {
        let (r, via) = (self.r, self.m.via);
        let mut out = format!("${:04X} {}", self.pc, r.mn);
        if !r.rmw && via == Via::Imm && self.opd.is_some() {
            out += &format!(" #${:02X}", self.opd.unwrap_or(0));
        } else if !r.rmw && matches!(via, Via::Runs | Via::Imm) {
            out += " its operand's values";
        } else if !r.rmw && via == Via::Code {
            let at = if r.mode == Mode::Imm {
                Some((self.pc + 1) & 0xFFFF)
            } else {
                self.opd
            };
            out += &format!(" code byte ${:04X}", at.unwrap_or(0));
        }
        if r.value == Value::Arith {
            out += if r.mn == "ADC" { " (+)" } else { " (-)" };
        }
        out
    }
}

/// The image of an opcode from its inputs' sets: per output its values, per relation its
/// preimages (none past the image's limit).
struct Imaged {
    outs: Vec<Set>,
    rels: Vec<(Set, Set)>,
}

/// What a node's form gives: the state after it, or a return to its callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    Form(usize),
    Return,
}

/// Per opcode, output, linked input and the other inputs' sets, the output for each byte the
/// linked input holds alone.
type MemberImages = FxHashMap<(usize, usize, usize, Sets), Box<[Option<Set>; 256]>>;

/// The most inputs an opcode reads.
const INPUTS: usize = 7;

/// An opcode's input value sets.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Sets {
    n: usize,
    v: [Set; INPUTS],
}

impl Sets {
    fn of(sets: impl Iterator<Item = Set>) -> Sets {
        let mut out = Sets {
            n: 0,
            v: [ZERO; INPUTS],
        };
        for x in sets {
            out.v[out.n] = x;
            out.n += 1;
        }
        out
    }
}

impl std::ops::Deref for Sets {
    type Target = [Set];
    fn deref(&self) -> &[Set] {
        &self.v[..self.n]
    }
}

impl std::ops::DerefMut for Sets {
    fn deref_mut(&mut self) -> &mut [Set] {
        &mut self.v[..self.n]
    }
}

impl std::hash::Hash for Sets {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.v[..self.n].hash(h);
    }
}

/// Per opcode, output, input sets, bytes kept, root values and linked inputs' entries (each
/// kept alive with the result) the related output's entries and bytes.
type Related =
    FxHashMap<(usize, usize, Sets, Set, Set, Vec<(usize, usize)>), (Entries, Set, Vec<Entries>)>;
/// The most related outputs [`Related`] keeps.
const RELATED: usize = 1 << 14;

/// The opcodes' images by their input sets: pure, whatever the program, so an analysis may go
/// on with those of any other ([`Analysis::with`], [`Tables::trimmed`]).
#[derive(Default)]
pub struct Tables {
    images: FxHashMap<(usize, Sets), Rc<Imaged>>,
    outputs: FxHashMap<(usize, usize, Sets), Set>,
    members: MemberImages,
    identity: FxHashMap<Set, Entries>,
    related: Related,
}

impl Tables {
    /// The most images and outputs kept from one analysis to the next.
    const IMAGES: usize = 1 << 16;
    /// The most tables of 256 outputs, and of entries, kept.
    const ROWS: usize = 1 << 12;

    /// These with each table past its bound emptied.
    pub fn trimmed(mut self) -> Self {
        if self.images.len() > Self::IMAGES {
            self.images = FxHashMap::default();
        }
        if self.outputs.len() > Self::IMAGES {
            self.outputs = FxHashMap::default();
        }
        if self.members.len() > Self::ROWS {
            self.members = FxHashMap::default();
        }
        if self.identity.len() > Self::ROWS {
            self.identity = FxHashMap::default();
        }
        self
    }
}

/// The outputs of an instruction by name code.
type Outs = [Option<Set>; crate::NAMES];

/// The analysis of one program: its code, reasons and caches.
pub struct Analysis<'c, 'a> {
    pub code: &'c Code<'a>,
    pub why: Reasons,
    pub tables: Tables,
    texts: FxHashMap<(u8, u64, u64), Reason>,
}

/// The taken target of a branch at `pc` of offset `opd`.
fn branch_target(pc: u32, opd: u32) -> u32 {
    let off = if opd > 127 {
        opd as i64 - 256
    } else {
        opd as i64
    };
    ((pc as i64 + 2 + off) & 0xFFFF) as u32
}

impl<'c, 'a> Analysis<'c, 'a> {
    /// The analysis of `code`.
    pub fn new(code: &'c Code<'a>) -> Self {
        Self::with(code, Tables::default())
    }

    /// The analysis of `code` going on with `tables`.
    pub fn with(code: &'c Code<'a>, tables: Tables) -> Self {
        Analysis {
            code,
            why: Reasons::new(),
            tables,
            texts: FxHashMap::default(),
        }
    }

    fn reason(&mut self, text: &str) -> Reason {
        self.why.reason(text)
    }

    /// The reason of `key`, its text `text()` made at its first use.
    fn cached(&mut self, key: (u8, u64, u64), text: impl FnOnce() -> String) -> Reason {
        if let Some(&r) = self.texts.get(&key) {
            return r;
        }
        let r = self.why.reason(&text());
        self.texts.insert(key, r);
        r
    }

    /// The state knowing nothing of the registers and flags, with `stack` and the decimal
    /// flag's values `d`.
    pub fn top(&self, stack: Option<Rc<Vec<Item>>>, d: u8) -> State {
        let regs = [FULL; 3];
        State {
            regs,
            why: [EMPTY; 3],
            rel: Rc::new(unrelated(&regs, [BOTH; 4])),
            d,
            fsrc: [None; 4],
            stack,
            mem: Rc::new(Vec::new()),
            src: [None, None, None],
            links: Links::top(),
        }
    }

    fn image(&mut self, v: &Op<'a>, sets: &Sets) -> Rc<Imaged> {
        let key = (v.kin, *sets);
        if let Some(got) = self.tables.images.get(&key) {
            return got.clone();
        }
        let (outs, rels) = v.image.image(sets);
        let got = Rc::new(Imaged { outs, rels });
        self.tables.images.insert(key, got.clone());
        got
    }

    fn output(&mut self, v: &Op<'a>, o: usize, sets: Sets) -> Set {
        output(&mut self.tables.outputs, v, o, sets)
    }

    fn identity(&mut self, values: Set) -> Entries {
        self.tables
            .identity
            .entry(values)
            .or_insert_with(|| Rc::new(members(values).map(|v| (v as u8, one(v as u64))).collect()))
            .clone()
    }

    /// The per-node transfer: per form of node `n` its tag and state after, a return to its
    /// callers the state before.
    pub fn transfer(&mut self, n: u32, s: &State) -> Vec<(Tag, State)> {
        let code = self.code;
        let g = &code.graph;
        let pc = g.pcs[n as usize];
        let mut out = Vec::new();
        for &fx in &g.forms[n as usize] {
            let form = &code.forms[fx];
            let ctrl = code.roles[form.role].ctrl;
            let ret = matches!(ctrl, Ctrl::Rts | Ctrl::Rti);
            if ret && g.rets[n as usize].is_some() {
                out.push((Tag::Return, s.clone()));
                continue;
            }
            let Some(mut post) = self.apply(s, pc, fx) else {
                continue;
            };
            if ctrl == Ctrl::Jsr {
                post.stack = push(&push(&post.stack, (FULL, EMPTY)), (FULL, EMPTY));
            } else if ret {
                post.stack = pop(&post.stack, if ctrl == Ctrl::Rts { 2 } else { 3 });
                post = trim(post);
            }
            out.push((Tag::Form(fx), post));
        }
        out
    }

    fn apply(&mut self, s: &State, pc: u32, fx: usize) -> Option<State> {
        let code = self.code;
        let form = &code.forms[fx];
        if form.unknown {
            return Some(self.top(None, code.unknown_d()));
        }
        let r = &code.roles[form.role];
        if r.ctrl == Ctrl::Rti {
            let mut o = s.clone();
            o.rel = Rc::new(unrelated(&s.regs, [BOTH; 4]));
            o.d = code.unknown_d();
            o.fsrc = [None; 4];
            return Some(o);
        }
        let v = &code.ops[r.op.expect("a known opcode")];
        if v.outs.is_empty() && !r.stores {
            return Some(s.clone());
        }
        let m = self.operand(s, form, v, pc);
        let o = Insn {
            pc,
            fx,
            r,
            v,
            opd: form.opd,
            m,
        };
        self.applied(s, &o)
    }

    fn operand(&mut self, s: &State, form: &Form, v: &Op, pc: u32) -> Operand {
        match v.m {
            MFrom::Stack => match &s.stack {
                Some(st) if !st.is_empty() => {
                    let (got, why) = st[st.len() - 1];
                    Operand {
                        v: got,
                        why,
                        via: Via::Stack,
                        load: None,
                    }
                }
                _ => UNREAD,
            },
            MFrom::None => UNREAD,
            MFrom::Operand => self.load(s, pc, form.mode, form.opd),
        }
    }

    fn load(&mut self, s: &State, pc: u32, mode: Mode, opd: Option<u32>) -> Operand {
        let code = self.code;
        let mem = &code.memory;
        if mode == Mode::Imm {
            if let Some(o) = opd {
                let load = Some(self.cached((0, pc as u64, o as u64), || {
                    format!("${pc:04X} loads #${o:02X}")
                }));
                return Operand {
                    v: one(o as u64),
                    why: EMPTY,
                    via: Via::Imm,
                    load,
                };
            }
        }
        let at = match mode {
            Mode::Imm => Some((pc + 1) & 0xFFFF),
            _ if mode.direct() => opd,
            _ => None,
        };
        if let Some(at) = at {
            if let Some((v, why)) = mem_get(&s.mem, at) {
                let load = Some(self.cached((1, pc as u64, at as u64), || {
                    format!("${pc:04X} loads ${at:04X}")
                }));
                return Operand {
                    v,
                    why,
                    via: Via::Mem,
                    load,
                };
            }
            if let Some(&b) = mem.consts.get(&at) {
                let load = Some(self.cached((2, pc as u64, at as u64), || {
                    format!("${pc:04X} loads code byte ${at:04X}")
                }));
                return Operand {
                    v: one(b as u64),
                    why: EMPTY,
                    via: Via::Code,
                    load,
                };
            }
        }
        if let Some(&v) = mem.values.get(&pc) {
            let text = format!("${pc:04X} loads the values its operand holds in the runs");
            let load = Some(self.cached((3, pc as u64, 0), || text));
            return Operand {
                v,
                why: EMPTY,
                via: Via::Runs,
                load,
            };
        }
        if let Some(opd) = opd {
            let i = mode.indexed();
            if !mem.data.is_empty() && (mode.direct() || i.is_some()) {
                let wrap = if mode.zp() { 0xFF } else { 0xFFFF };
                let index = i.map_or(small(1), |i| s.regs[i as usize]);
                if let Some(got) = mem.read(opd, wrap, index) {
                    let load = Some(self.cached((4, pc as u64, 0), || {
                        format!("${pc:04X} loads unstored data")
                    }));
                    return Operand {
                        v: got,
                        why: i.map_or(EMPTY, |i| s.why[i as usize]),
                        via: Via::Data,
                        load,
                    };
                }
            }
        }
        UNREAD
    }

    /// The reason operation `o` adds to the values it derives.
    fn step(&mut self, o: &Insn) -> Reason {
        let key = (5 + o.m.via as u8, o.pc as u64, o.fx as u64);
        self.cached(key, || o.step())
    }

    /// The reasons output `out` of `o` holds its values `x` (`_whys`).
    fn whys(&mut self, s: &State, o: &Insn, x: Set, out: u8) -> Why {
        if let Some(src) = o.v.copies[out as usize] {
            if src < 3 {
                return s.why[src as usize];
            }
            if src == M {
                return match o.m.load {
                    Some(l) => self.why.add(o.m.why, l),
                    None => o.m.why,
                };
            }
        }
        let axes = o.v.axes(out).unwrap_or(&[]);
        let mut why = EMPTY;
        for &a in axes {
            if a < 3 {
                why = self.why.union(why, s.why[a as usize]);
            }
        }
        if axes.contains(&M) {
            if o.m.via == Via::None {
                return why;
            }
            why = self.why.union(why, o.m.why);
        }
        if x != FULL {
            let step = self.step(o);
            why = self.why.add(why, step);
        }
        why
    }

    fn sets(&self, s: &State, o: &Insn, d: u8) -> Sets {
        let flags = if o.v.flagged {
            possible(&s.rel)
        } else {
            [0; 4]
        };
        Sets::of(o.v.inputs.iter().map(|&a| match a {
            0..=2 => s.regs[a as usize],
            M => o.m.v,
            crate::D => small(d as u64),
            crate::SP => FULL,
            _ => match crate::branch(a) {
                Some(f) => small(flags[f] as u64),
                None => small(3),
            },
        }))
    }

    /// `s` with each register `o` reads of more than one byte and no link the root of its
    /// values at `o`'s PC.
    fn rooted(&mut self, s: &State, o: &Insn) -> Links {
        let mut names: Vec<u8> = o.v.inputs.iter().copied().filter(|&a| a < 3).collect();
        if let Some(j) = o.r.mode.indexed() {
            if self.code.memory.rows.contains_key(&o.pc) {
                names.push(j);
            }
        }
        let mut links = s.links.clone();
        for a in names {
            let v = s.regs[a as usize];
            if links.get(Slot::Reg(a)).is_none() && many(v) {
                let entries = self.identity(v);
                links = links.rooted(Slot::Reg(a), (o.pc, a), v, entries);
            }
        }
        links
    }

    fn linked(&self, s: &State, links: &Links, o: &Insn, a: u8) -> Option<Link> {
        if a < 3 {
            return links.get(Slot::Reg(a)).cloned();
        }
        if a != M {
            return None;
        }
        match o.m.via {
            Via::Stack => links.get(Slot::Stack(depth(&s.stack) as u32 - 1)).cloned(),
            Via::Mem => {
                let at = if o.r.mode == Mode::Imm {
                    (o.pc + 1) & 0xFFFF
                } else {
                    o.opd?
                };
                links.get(Slot::Mem(at)).cloned()
            }
            Via::Runs => {
                let rows = self.code.memory.rows.get(&o.pc)?;
                let j = o.r.mode.indexed()?;
                let got = links.get(Slot::Reg(j))?;
                Some(Link {
                    rid: got.rid,
                    entries: mapped(&got.entries, rows),
                })
            }
            _ => None,
        }
    }

    /// `(root, entries, bytes)` of output `n` of `o` from its inputs' `sets` in `s`, within
    /// bytes `v`; None where no input it reads is linked (`_related_out`).
    fn related_out(
        &mut self,
        s: &State,
        links: &Links,
        o: &Insn<'c, 'a>,
        sets: &Sets,
        n: u8,
        v: Set,
    ) -> Option<(Rid, Entries, Set)> {
        let axes = o.v.axes(n)?;
        if axes.is_empty() {
            return None;
        }
        let mut rid = None;
        let mut linked = Vec::new();
        for (k, &a) in o.v.inputs.iter().enumerate() {
            if !axes.contains(&a) {
                continue;
            }
            if let Some(got) = self.linked(s, links, o, a) {
                if rid.is_none() || rid == Some(got.rid) {
                    rid = Some(got.rid);
                    linked.push((k, got.entries));
                }
            }
        }
        let rid = rid?;
        let live = links.root(rid);
        let out = o.v.index[n as usize].expect("an output");
        let ptrs = linked
            .iter()
            .map(|(k, e)| (*k, Rc::as_ptr(e) as usize))
            .collect();
        let key = (o.v.kin, out, *sets, v, live, ptrs);
        if let Some((entries, acc, _)) = self.tables.related.get(&key) {
            return Some((rid, entries.clone(), *acc));
        }
        let (entries, acc) = self.images_out(o.v, out, sets, v, live, &linked);
        if self.tables.related.len() >= RELATED {
            self.tables.related.clear();
        }
        let kept = linked.into_iter().map(|(_, e)| e).collect();
        self.tables
            .related
            .insert(key, (entries.clone(), acc, kept));
        Some((rid, entries, acc))
    }

    fn images_out(
        &mut self,
        op: &Op<'a>,
        out: usize,
        sets: &Sets,
        v: Set,
        live: Set,
        linked: &[(usize, Entries)],
    ) -> (Entries, Set) {
        let mut acc = ZERO;
        if linked.len() == 1 {
            let (k, entries) = &linked[0];
            let mut ins = *sets;
            ins[*k] = ZERO;
            let key = (op.kin, out, *k, ins);
            let table = self
                .tables
                .members
                .entry(key)
                .or_insert_with(|| Box::new([None; 256]));
            let mut res = Vec::with_capacity(entries.len());
            for &(r, x) in entries.iter() {
                if !has(live, r as u32) || none(x) {
                    continue;
                }
                let g = match (many(x), members(x).next()) {
                    (false, Some(b)) => match table[b as usize] {
                        Some(g) => g,
                        None => {
                            ins[*k] = x;
                            let g = op.image.output(out, &ins);
                            table[b as usize] = Some(g);
                            g
                        }
                    },
                    _ => {
                        ins[*k] = x;
                        output(&mut self.tables.outputs, op, out, ins)
                    }
                };
                let g = and(g, v);
                acc = or(acc, g);
                res.push((r, g));
            }
            return (Rc::new(res), acc);
        }
        let (first, rest) = (&linked[0].1, &linked[1..]);
        let mut groups: FxHashMap<Vec<Set>, Set> = FxHashMap::default();
        for &(r, x) in first.iter() {
            if none(x) || !has(live, r as u32) {
                continue;
            }
            let mut got = vec![x];
            for (_, e) in rest {
                got.push(match e.binary_search_by_key(&r, |p| p.0) {
                    Ok(i) => e[i].1,
                    Err(_) => ZERO,
                });
            }
            if got.iter().all(|&g| !none(g)) {
                let rs = groups.entry(got).or_insert(ZERO);
                *rs = or(*rs, one(r as u64));
            }
        }
        let mut res = Vec::new();
        for (got, rs) in groups {
            let mut ins = *sets;
            for ((k, _), x) in linked.iter().zip(&got) {
                ins[*k] = *x;
            }
            let img = and(self.output(op, out, ins), v);
            acc = or(acc, img);
            for r in members(rs) {
                res.push((r as u8, img));
            }
        }
        res.sort_unstable_by_key(|p| p.0);
        (Rc::new(res), acc)
    }

    /// The preimages after `op` from preimages `rel`, the registers `before` it and `regs` after
    /// it, its inputs' value `sets` (`_related`).
    fn related(
        &mut self,
        op: &Op<'a>,
        rel: &Rel,
        before: &[Set; 3],
        regs: &[Set; 3],
        sets: &Sets,
        img: &Imaged,
    ) -> Rel {
        let mut new = *rel;
        for &f in &op.flags {
            for p in &mut new[at(f, 0, 0)..at(f + 1, 0, 0)] {
                *p = ZERO;
            }
        }
        for &f in &op.flags {
            let k = op.index[crate::BRANCH[f] as usize].expect("a written flag");
            let fl = img.outs[k][0];
            for (i, &reg) in regs.iter().enumerate() {
                match op.rel(f, i).filter(|&x| x < img.rels.len()) {
                    Some(x) => {
                        let (p0, p1) = img.rels[x];
                        new[at(f, i, 0)] = or(new[at(f, i, 0)], p0);
                        new[at(f, i, 1)] = or(new[at(f, i, 1)], p1);
                    }
                    None => {
                        for w in 0..2 {
                            if fl >> w & 1 != 0 {
                                new[at(f, i, w)] = or(new[at(f, i, w)], reg);
                            }
                        }
                    }
                }
            }
        }
        if op.written.is_empty() || op.others.is_empty() {
            return new;
        }
        let fl = possible(rel);
        for &f in &op.others {
            for (i, qs) in &op.written {
                let i = *i;
                new[at(f, i, 0)] = ZERO;
                new[at(f, i, 1)] = ZERO;
                let informative = qs.iter().any(|&q| {
                    (0..2).any(|w| {
                        let p = rel[at(f, q, w)];
                        !none(p) && p != before[q]
                    })
                });
                if !informative {
                    for w in 0..2 {
                        if fl[f] >> w & 1 != 0 {
                            new[at(f, i, w)] = or(new[at(f, i, w)], regs[i]);
                        }
                    }
                    continue;
                }
                for (w, g) in self.carried(rel, op, sets, i, f).into_iter().enumerate() {
                    let x = g.map_or(regs[i], |g| and(g, regs[i]));
                    new[at(f, i, w)] = or(new[at(f, i, w)], x);
                }
            }
        }
        new
    }

    /// Register `i`'s preimages of branch flag `f` after `op`, which writes the register but
    /// not the flag (`_carried`): None its every value.
    fn carried(
        &mut self,
        rel: &Rel,
        op: &Op<'a>,
        sets: &Sets,
        i: usize,
        f: usize,
    ) -> [Option<Set>; 2] {
        let axes = op.axes(i as u8).unwrap_or(&[]);
        let mut out = [None; 2];
        for (w, o) in out.iter_mut().enumerate() {
            if none(rel[at(f, 0, w)]) {
                *o = Some(ZERO);
                continue;
            }
            let mut ins = *sets;
            for (k, &a) in op.inputs.iter().enumerate() {
                if a < 3 && axes.contains(&a) {
                    ins[k] = rel[at(f, a as usize, w)];
                }
            }
            if ins != *sets {
                let k = op.index[i].expect("a written register");
                *o = Some(self.image(op, &ins).outs[k]);
            }
        }
        out
    }

    /// The state after `o` from `s` but its stack and memory, and its outputs' values.
    fn registers(&mut self, s: &State, o: &Insn<'c, 'a>) -> (State, Outs) {
        let code = self.code;
        let rooted = self.rooted(s, o);
        let d = if code.decimal { s.d } else { 1 };
        let sets = self.sets(s, o, d);
        let img = self.image(o.v, &sets);
        let mut outs: Outs = [None; crate::NAMES];
        for (k, (n, _)) in o.v.outs.iter().enumerate() {
            outs[*n as usize] = Some(img.outs[k]);
        }
        let (mut regs, mut why, mut src, mut links) =
            (s.regs, s.why, s.src.clone(), rooted.clone());
        for (i, _) in &o.v.written {
            let i = *i;
            regs[i] = outs[i].expect("a written register");
            let got = self.related_out(s, &rooted, o, &sets, i as u8, regs[i]);
            links = links.link(
                Slot::Reg(i as u8),
                got.as_ref().map(|(rid, entries, _)| Link {
                    rid: *rid,
                    entries: entries.clone(),
                }),
            );
            if let Some((_, _, acc)) = got {
                regs[i] = acc;
            }
            why[i] = if regs[i] == FULL {
                EMPTY
            } else {
                self.whys(s, o, regs[i], i as u8)
            };
            if src.iter().any(|x| x.is_some()) {
                for (j, x) in src.iter_mut().enumerate() {
                    if j == i || x.as_ref().is_some_and(|x| x.j as usize == i) {
                        *x = None;
                    }
                }
            }
        }
        let narrower = o.v.written.iter().any(|&(i, _)| Some(regs[i]) != outs[i]);
        if narrower {
            for &(i, _) in &o.v.written {
                outs[i] = Some(regs[i]);
            }
        }
        let mut rel = self.related(o.v, &s.rel, &s.regs, &regs, &sets, &img);
        let mut fsrc = s.fsrc;
        let compare = o.r.value == Value::Compare;
        if !o.v.flags.is_empty() && (compare || o.v.flags.iter().any(|&f| fsrc[f].is_some())) {
            let cmp = (compare && o.r.mode == Mode::Imm).then(|| Cmp {
                pc: o.pc,
                arg: o.r.arg[0],
                opd: o.opd,
            });
            for &f in &o.v.flags {
                fsrc[f] = cmp;
            }
        }
        if narrower {
            rel = consistent(kept(rel, &regs));
        }
        let mut d = d;
        if code.decimal {
            if let Some(x) = outs[crate::D as usize] {
                d = x[0] as u8;
            }
        }
        let mut out = State {
            regs,
            why,
            rel: Rc::new(rel),
            d,
            fsrc,
            stack: s.stack.clone(),
            mem: s.mem.clone(),
            src,
            links,
        };
        if matches!(o.r.value, Value::Load | Value::Lax) && code.memory.rows.contains_key(&o.pc) {
            let j = o.r.mode.indexed().expect("an indexed table load");
            for &(i, _) in &o.v.written {
                out.src[i] = Some(Src {
                    j,
                    ats: Rc::new(vec![o.pc]),
                });
            }
        } else if o.r.value == Value::Move {
            let (a, b) = (o.r.arg[0] as usize, o.r.arg[1]);
            if let Some(x) = &s.src[a] {
                if x.j != b {
                    out.src[b as usize] = Some(x.clone());
                }
            }
        }
        (out, outs)
    }

    fn stack(&self, s: &State, o: &Insn, outs: &Outs) -> Option<Rc<Vec<Item>>> {
        match o.r.stack {
            Stack::Push => {
                if o.v.axes(crate::S).is_none() {
                    return push(&s.stack, (FULL, EMPTY));
                }
                let why = if o.v.copies[crate::S as usize] == Some(crate::A) {
                    s.why[0]
                } else {
                    EMPTY
                };
                push(
                    &s.stack,
                    of(outs[crate::S as usize].expect("a stored byte"), why),
                )
            }
            Stack::Pull => match &s.stack {
                Some(st) if !st.is_empty() => Some(Rc::new(st[..st.len() - 1].to_vec())),
                _ => None,
            },
            Stack::None if o.r.value == Value::Sp => None,
            Stack::None => s.stack.clone(),
        }
    }

    fn memory(&self, s: &State, o: &Insn, stored: Option<Item>) -> Rc<Mem> {
        let (r, mem) = (o.r, &self.code.memory);
        if !r.stores {
            return s.mem.clone();
        }
        if let (true, Some(opd)) = (r.mode.direct(), o.opd) {
            let mut out: Mem = s.mem.iter().filter(|e| e.0 != opd).copied().collect();
            if let Some((v, why)) = stored {
                if mem.held(opd) && v != FULL {
                    let k = out.partition_point(|e| e.0 < opd);
                    out.insert(k, (opd, v, why));
                }
            }
            return Rc::new(out);
        }
        if let (Some(j), Some(opd), false) = (r.mode.indexed(), o.opd, r.wild) {
            if s.mem.is_empty() {
                return s.mem.clone();
            }
            let wrap = if matches!(r.mode, Mode::Zpx | Mode::Zpy) {
                0xFF
            } else {
                0xFFFF
            };
            let hit: Vec<u32> = members(s.regs[j as usize])
                .map(|v| (opd + v) & wrap)
                .collect();
            return Rc::new(
                s.mem
                    .iter()
                    .filter(|e| !hit.contains(&e.0))
                    .copied()
                    .collect(),
            );
        }
        Rc::new(Vec::new())
    }

    fn applied(&mut self, s: &State, o: &Insn<'c, 'a>) -> Option<State> {
        let code = self.code;
        let (mut out, mut outs) = self.registers(s, o);
        let src = o.v.copies[crate::S as usize];
        if let (Some(&held), Some(r)) = (code.memory.stores.get(&o.pc), src) {
            if r < 3 {
                let text = format!(
                    "${:04X} stores {} where the runs hold its values",
                    o.pc, NAME[r as usize]
                );
                let why = self.reason(&text);
                let before = out.regs;
                out = self.narrow_slot(out, Slot::Reg(r), held, why)?;
                out = settle(out, Some(&before));
                outs[crate::S as usize] = Some(out.regs[r as usize]);
            }
        }
        let mut stored = None;
        if o.v.axes(crate::S).is_some() {
            let x = outs[crate::S as usize].expect("a stored byte");
            stored = Some((x, self.whys(&out, o, x, crate::S)));
        }
        out.stack = self.stack(&out, o, &outs);
        out.mem = self.memory(&out, o, stored);
        Some(relink(out, o, src, s))
    }

    /// `s` with `slot` kept to bytes `v` for `why`, None where it holds none of them
    /// (`narrow_slot`).
    pub fn narrow_slot(&mut self, mut s: State, slot: Slot, v: Set, why: Reason) -> Option<State> {
        let Some(cur) = get(&s, slot) else {
            return Some(s);
        };
        let v = and(v, cur);
        if none(v) {
            return None;
        }
        if v != cur {
            s = self.put(s, slot, v, why);
        }
        let (links, changed) = s.links.narrow(slot, v)?;
        s.links = links;
        for (k, b) in changed {
            if k != slot {
                s = self.narrow_slot(s, k, b, why)?;
            }
        }
        let Slot::Reg(i) = slot else {
            return Some(s);
        };
        let code = self.code;
        let rows = &code.memory.rows;
        let Some(src) = s.src[i as usize].clone() else {
            return Some(s);
        };
        if rows.is_empty() || !src.ats.iter().all(|a| rows.contains_key(a)) {
            return Some(s);
        }
        let mut keep = ZERO;
        for y in members(s.regs[src.j as usize]) {
            if src.ats.iter().any(|a| !none(and(rows[a][y as usize], v))) {
                keep = or(keep, one(y as u64));
            }
        }
        let at: Vec<String> = src.ats.iter().map(|a| format!("${a:04X}")).collect();
        let text = format!(
            "{}: the entries {} loads",
            self.why.text(why),
            at.join(", ")
        );
        let w = self.reason(&text);
        let s = self.narrow_slot(s, Slot::Reg(src.j), keep, w)?;
        Some(self.reload(s, i as usize))
    }

    fn put(&mut self, mut s: State, slot: Slot, v: Set, why: Reason) -> State {
        match slot {
            Slot::Reg(i) => {
                let w = self.why.add(s.why[i as usize], why);
                (s.regs[i as usize], s.why[i as usize]) = of(v, w);
            }
            Slot::Stack(k) => {
                let mut st = (**s.stack.as_ref().expect("a stack")).clone();
                let w = self.why.add(st[k as usize].1, why);
                st[k as usize] = of(v, w);
                s.stack = Some(Rc::new(st));
            }
            Slot::Mem(a) => {
                let mut mem = (*s.mem).clone();
                let k = mem
                    .binary_search_by_key(&a, |e| e.0)
                    .expect("a stored byte");
                let w = self.why.add(mem[k].2, why);
                let (x, w) = of(v, w);
                mem[k] = (a, x, w);
                s.mem = Rc::new(mem);
            }
        }
        s
    }

    /// `s` with register `i`, which a table of the oracle's rows filled, kept to the entries
    /// its index register's values select.
    fn reload(&self, mut s: State, i: usize) -> State {
        let rows = &self.code.memory.rows;
        let Some(src) = &s.src[i] else { return s };
        if rows.is_empty() || !src.ats.iter().all(|a| rows.contains_key(a)) {
            return s;
        }
        let mut got = ZERO;
        for y in members(s.regs[src.j as usize]) {
            for a in src.ats.iter() {
                got = or(got, rows[a][y as usize]);
            }
        }
        let v = and(s.regs[i], got);
        if v != s.regs[i] {
            (s.regs[i], s.why[i]) = of(v, s.why[i]);
        }
        s
    }

    /// State `s` on the edge of branch `r` at `pc` that is `taken` (or not), None where no
    /// value takes it.
    fn refine(&mut self, s: State, pc: u32, r: &Role, taken: bool) -> Option<State> {
        let Some((f, pol)) = r.br else {
            return Some(s);
        };
        let want = if taken {
            pol as usize
        } else {
            1 - pol as usize
        };
        if none(s.rel[at(f, 0, want)]) {
            return None;
        }
        let before = s.regs;
        let per: Vec<[Set; 2]> = (0..3)
            .map(|i| [s.rel[at(f, i, 0)], s.rel[at(f, i, 1)]])
            .collect();
        let on: Vec<usize> = (0..3)
            .filter(|&i| per[i][0] != before[i] || per[i][1] != before[i])
            .collect();
        let mut s = s;
        let rel = Rc::make_mut(&mut s.rel);
        for i in 0..3 {
            rel[at(f, i, 1 - want)] = ZERO;
        }
        if on.is_empty() {
            return Some(s);
        }
        let mask = on.iter().fold(0u64, |m, &i| m | 1 << i);
        let why = match s.fsrc[f] {
            Some(Cmp {
                pc: at_,
                arg,
                opd: Some(opd),
            }) => {
                let key = (pc as u64) << 32 | at_ as u64;
                self.cached((16 + arg, key, opd as u64), || {
                    format!(
                        "${at_:04X} compares {} with #${opd:02X}, ${pc:04X} {}",
                        NAME[arg as usize], r.mn
                    )
                })
            }
            _ => self.cached((20, pc as u64, mask), || {
                let regs: String = on.iter().map(|&i| NAME[i]).collect();
                format!("${pc:04X} {} on {regs}", r.mn)
            }),
        };
        for &i in &on {
            s = self.narrow_slot(s, Slot::Reg(i as u8), per[i][want], why)?;
        }
        Some(settle(s, Some(&before)))
    }

    fn patched(&mut self, s: State, pc: u32, form: &Form, q: u32) -> Option<State> {
        let r = &self.code.roles[form.role];
        let want: Vec<(u32, u64)> = if form.mode == Mode::Abs && r.ctrl == Ctrl::Jmp {
            vec![(pc + 1, (q & 0xFF) as u64), (pc + 2, (q >> 8) as u64)]
        } else if form.mode == Mode::Rel && q != (pc + 2) & 0xFFFF {
            let b = (q as i64 - pc as i64 - 2) & 0xFF;
            vec![((pc + 1) & 0xFFFF, b as u64)]
        } else {
            return Some(s);
        };
        let why = self.reason(&format!("${pc:04X} {} reaches ${q:04X}", r.mn));
        let mut s = s;
        for (a, b) in want {
            if mem_get(&s.mem, a).is_some() {
                s = self.narrow_slot(s, Slot::Mem(a), one(b), why)?;
            }
        }
        if form.mode == Mode::Rel {
            s = self.refine(s, pc, r, true)?;
        }
        Some(settle(s, None))
    }

    /// The state on the edge from node `n`'s form `fx` to node `q`, `post` the state after the
    /// form; None where no value takes it.
    pub fn edge<'s>(
        &mut self,
        n: u32,
        fx: usize,
        q: u32,
        post: &'s State,
    ) -> Option<Cow<'s, State>> {
        let code = self.code;
        let (pc, q) = (code.graph.pcs[n as usize], code.graph.pcs[q as usize]);
        let form = &code.forms[fx];
        let Some(opd) = form.opd else {
            if matches!(form.mode, Mode::Abs | Mode::Rel) {
                return self.patched(post.clone(), pc, form, q).map(Cow::Owned);
            }
            return Some(Cow::Borrowed(post));
        };
        if form.mode != Mode::Rel {
            return Some(Cow::Borrowed(post));
        }
        let taken = branch_target(pc, opd);
        if (q == taken) == (q == (pc + 2) & 0xFFFF) {
            return Some(Cow::Borrowed(post));
        }
        let r = &code.roles[form.role];
        self.refine(post.clone(), pc, r, q == taken).map(Cow::Owned)
    }

    /// What holds on either path (`RegState.join`).
    pub fn join(&mut self, a: &State, b: &State) -> State {
        self.joined(a, b).0
    }

    /// `(join, grown)`: [`Analysis::join`] of `a` and `b`, and whether it differs from `a`.
    pub fn joined(&mut self, a: &State, b: &State) -> (State, bool) {
        let mut regs = a.regs;
        let mut why = [EMPTY; 3];
        for i in 0..3 {
            regs[i] = or(a.regs[i], b.regs[i]);
            why[i] = if regs[i] == FULL {
                EMPTY
            } else {
                self.why.union(a.why[i], b.why[i])
            };
        }
        let mut rel = *a.rel;
        for (x, y) in rel.iter_mut().zip(b.rel.iter()) {
            *x = or(*x, *y);
        }
        let mut fsrc = a.fsrc;
        for (x, y) in fsrc.iter_mut().zip(&b.fsrc) {
            if *x != *y {
                *x = None;
            }
        }
        let stack = if a.stack == b.stack {
            a.stack.clone()
        } else {
            match (&a.stack, &b.stack) {
                (Some(x), Some(y)) if x.len() == y.len() => Some(Rc::new(
                    x.iter()
                        .zip(y.iter())
                        .map(|(p, q)| self.join_item(*p, *q))
                        .collect(),
                )),
                _ => None,
            }
        };
        let mem = if Rc::ptr_eq(&a.mem, &b.mem) || a.mem == b.mem {
            a.mem.clone()
        } else {
            let mut out = Vec::new();
            let (mut i, mut j) = (0, 0);
            while i < a.mem.len() && j < b.mem.len() {
                let (x, y) = (a.mem[i], b.mem[j]);
                match x.0.cmp(&y.0) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => {
                        let (v, w) = self.join_item((x.1, x.2), (y.1, y.2));
                        if v != FULL {
                            out.push((x.0, v, w));
                        }
                        i += 1;
                        j += 1;
                    }
                }
            }
            if out == *a.mem {
                a.mem.clone()
            } else {
                Rc::new(out)
            }
        };
        let mut src = a.src.clone();
        for (x, y) in src.iter_mut().zip(&b.src) {
            *x = source(x.take(), y);
        }
        let (links, linked) = a.links.join(&b.links);
        let grown = linked
            || regs != a.regs
            || why != a.why
            || fsrc != a.fsrc
            || src != a.src
            || (a.d | b.d) != a.d
            || rel != *a.rel
            || stack != a.stack
            || !Rc::ptr_eq(&mem, &a.mem);
        let s = State {
            regs,
            why,
            rel: if rel == *a.rel {
                a.rel.clone()
            } else {
                Rc::new(rel)
            },
            d: a.d | b.d,
            fsrc,
            stack,
            mem,
            src,
            links,
        };
        (s, grown)
    }

    fn join_item(&mut self, a: Item, b: Item) -> Item {
        let w = self.why.union(a.1, b.1);
        of(or(a.0, b.0), w)
    }

    /// A callee's state from its caller's: an empty stack.
    pub fn enter(&self, s: &State) -> State {
        let mut out = s.clone();
        out.stack = Some(Rc::new(Vec::new()));
        trim(out)
    }

    /// The state after a call of no modelled callee from `s`.
    pub fn unknown(&self, s: &State) -> State {
        self.top(s.stack.clone(), self.code.unknown_d())
    }

    /// The state after a call from `s` to callee `f` whose exit is `e`.
    pub fn leave(&mut self, s: &State, e: &State, f: u32) -> State {
        let code = self.code;
        let may = code.graph.maydef[f as usize].unwrap_or([true; 3]);
        let mut regs = [ZERO; 3];
        let mut why = [EMPTY; 3];
        let mut src = [None, None, None];
        for i in 0..3 {
            (regs[i], why[i]) = if may[i] {
                (e.regs[i], e.why[i])
            } else {
                (s.regs[i], s.why[i])
            };
            src[i] = if may[i] {
                e.src[i].clone()
            } else {
                s.src[i].clone().filter(|x| !may[x.j as usize])
            };
        }
        let mut out = State {
            regs,
            why,
            rel: Rc::new(kept(*e.rel, &regs)),
            d: e.d,
            fsrc: e.fsrc,
            stack: s.stack.clone(),
            mem: e.mem.clone(),
            src,
            links: returned(s, e, &may),
        };
        for i in 0..3 {
            if !may[i] && e.links.get(Slot::Reg(i as u8)).is_some() {
                let why = self.cached((21, i as u64, 0), || format!("the call keeps {}", NAME[i]));
                if let Some(kept) =
                    self.narrow_slot(out.clone(), Slot::Reg(i as u8), s.regs[i], why)
                {
                    out = kept;
                }
            }
        }
        for i in 0..3 {
            out = self.reload(out, i);
        }
        settle(out, None)
    }
}

/// Output `o` of `v`'s image from `sets`, kept in `outputs`.
fn output(outputs: &mut FxHashMap<(usize, usize, Sets), Set>, v: &Op, o: usize, sets: Sets) -> Set {
    *outputs
        .entry((v.kin, o, sets))
        .or_insert_with(|| v.image.output(o, &sets))
}

/// The bytes `slot` holds in `s`, None where it holds no such slot.
fn get(s: &State, slot: Slot) -> Option<Set> {
    match slot {
        Slot::Reg(i) => Some(s.regs[i as usize]),
        Slot::Stack(k) => s.stack.as_ref()?.get(k as usize).map(|x| x.0),
        Slot::Mem(a) => mem_get(&s.mem, a).map(|x| x.0),
    }
}

/// `s` with its preimages kept to the registers it holds where they differ from `before`.
fn settle(mut s: State, before: Option<&[Set; 3]>) -> State {
    if before == Some(&s.regs) {
        return s;
    }
    s.rel = Rc::new(consistent(kept(*s.rel, &s.regs)));
    s
}

/// `s` without the links of stack items it no longer holds.
fn trim(mut s: State) -> State {
    let n = depth(&s.stack) as u32;
    s.links = s.links.drop(|k| match k {
        Slot::Stack(i) => i < n,
        _ => true,
    });
    s
}

/// The table loads a register holds on either path: one index register's loads joined, else
/// none.
fn source(x: Option<Src>, y: &Option<Src>) -> Option<Src> {
    if x == *y {
        return x;
    }
    let (x, y) = (x?, y.as_ref()?);
    if x.j != y.j {
        return None;
    }
    let mut ats: Vec<u32> = x.ats.iter().chain(y.ats.iter()).copied().collect();
    ats.sort_unstable();
    ats.dedup();
    Some(Src {
        j: x.j,
        ats: Rc::new(ats),
    })
}

/// `s` after `o` from `before` with its stack items' and stored bytes' links (`_relink`).
fn relink(mut s: State, o: &Insn, src: Option<u8>, before: &State) -> State {
    let n = depth(&s.stack) as u32;
    let mut links = s.links.clone();
    let lost = (n as usize) < depth(&before.stack);
    if o.r.stores || !Rc::ptr_eq(&s.mem, &before.mem) || lost {
        let mem = s.mem.clone();
        links = links.drop(|k| match k {
            Slot::Reg(_) => true,
            Slot::Stack(i) => i < n,
            Slot::Mem(a) => mem_get(&mem, a).is_some(),
        });
    }
    let copy = src.filter(|&r| r < 3);
    let linked = |links: &Links| copy.and_then(|c| links.get(Slot::Reg(c)).cloned());
    if o.r.stack == Stack::Push && n > 0 {
        let got = linked(&links);
        links = links.link(Slot::Stack(n - 1), got);
    } else if o.r.stores && o.r.mode.direct() {
        if let Some(opd) = o.opd {
            let got = if mem_get(&s.mem, opd).is_some() {
                linked(&links)
            } else {
                None
            };
            links = links.link(Slot::Mem(opd), got);
        }
    }
    s.links = links;
    s
}

/// The links after a call from `s` whose callee exits in `e` (`_returned`).
fn returned(s: &State, e: &State, may: &[bool; 3]) -> Links {
    let mine: Vec<(Slot, Link)> = e
        .links
        .links
        .iter()
        .filter(|(k, _)| matches!(k, Slot::Reg(_) | Slot::Mem(_)))
        .cloned()
        .collect();
    let rids: Vec<Rid> = mine.iter().map(|(_, l)| l.rid).collect();
    let mut links: Vec<(Slot, Link)> = s
        .links
        .links
        .iter()
        .filter(|(k, l)| {
            !rids.contains(&l.rid)
                && match k {
                    Slot::Reg(i) => !may[*i as usize],
                    Slot::Stack(_) => true,
                    Slot::Mem(_) => false,
                }
        })
        .cloned()
        .collect();
    let mut roots: Vec<(Rid, Set)> = Vec::new();
    let mut root = |rid: Rid, v: Set| {
        if let Err(k) = roots.binary_search_by(|(r, _)| r.cmp(&rid)) {
            roots.insert(k, (rid, v));
        }
    };
    for &rid in &rids {
        root(rid, e.links.root(rid));
    }
    for (_, l) in &links {
        root(l.rid, s.links.root(l.rid));
    }
    for (k, l) in mine {
        match links.iter().position(|(x, _)| *x == k) {
            Some(p) => links[p].1 = l,
            None => links.push((k, l)),
        }
    }
    Links {
        roots: Rc::new(roots),
        links: Rc::new(links),
    }
}
