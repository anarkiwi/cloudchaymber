//! `cloudchaymber.vsa.smc`'s fixpoint: one joined state per instruction address and innermost
//! pending return address, over the global value set of every byte (docs/smc.md). It takes the
//! nodes in the reference's order, so its results are the reference's.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::rc::Rc;

use cloudchaymber_pcode::CtrlKind;
use rustc_hash::{FxHashMap, FxHashSet};

use super::resolve::{carry, refine};
use super::set::{
    and8, dense, empty8, iter8, one8, or8, rot, single8, word, Dense, Set, B8, NONE8, TOP8,
};
use super::step::{info, step, Fo, Memory, Ov, Regs, Res, Unsupported, EXEC, SP, TAKEN};
use crate::OPCODES;

/// The return address an entry's frame holds (`smc.RETURN`).
const RETURN: u32 = 0;
const I: usize = 10;
const RTS: u8 = 0x60;
/// The addressing modes of data memory.
const MEMORY: [&str; 8] = ["zp", "zpx", "zpy", "abs", "absx", "absy", "indx", "indy"];

/// Return addresses by offset above the stack pointer, ascending.
type Rets = Vec<(u8, Set)>;
/// A vector byte, by its vector and offset.
type VByte = (u16, u8);

#[derive(Clone, PartialEq)]
struct State {
    regs: Regs,
    ov: Rc<Ov>,
    rets: Rets,
    pend: BTreeMap<VByte, BTreeSet<u16>>,
    ctx: BTreeSet<u16>,
    fo: Fo,
}

/// A store site's addresses, values and the pairs of them already spread.
pub struct Store {
    pub addrs: Box<Dense>,
    pub vals: B8,
    seen: FxHashSet<(Set, B8)>,
}

/// A node's return addresses, ordered by the Python ints that spell them.
#[derive(PartialEq, Eq)]
struct Place(Set);

impl Ord for Place {
    fn cmp(&self, o: &Place) -> Ordering {
        match (&self.0, &o.0) {
            (Set::Small(a), Set::Small(b)) => a.iter().rev().cmp(b.iter().rev()),
            (Set::Small(_), _) => Ordering::Less,
            (_, Set::Small(_)) => Ordering::Greater,
            (Set::One(a), Set::One(b)) => a.cmp(b),
            (a, b) => a.to_dense().iter().rev().cmp(b.to_dense().iter().rev()),
        }
    }
}

impl PartialOrd for Place {
    fn partial_cmp(&self, o: &Place) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// A node's place in the worklist: its address, then its return address (none first).
type Key = (u16, Option<Rc<Place>>);

/// The analysis' tables, as `smc._Analysis` names them.
pub struct Smc {
    image: Vec<u8>,
    sp: u8,
    pub vectors: Vec<u16>,
    /// Per address the vector it is a byte of.
    vbase: FxHashMap<u16, u16>,
    /// The kinds of [`Smc::hidden`] per instruction address.
    unmapped: Vec<u8>,
    /// Address sets that are not memory to an instruction; the first is empty.
    hidden: Vec<Box<Dense>>,
    /// When given, the addresses each store through a computed address writes.
    stored: Option<FxHashMap<u16, Set>>,
    /// Per address whether it is the program's; another is a routine the image lacks.
    code: Vec<bool>,
    /// Whether a byte a computed value may be stored to holds any value.
    widen: bool,
    pub handlers: BTreeMap<u16, BTreeSet<u16>>,
    taken: FxHashSet<(u16, u16)>,
    pub chain: BTreeSet<(u16, u16, u16)>,
    pub pairs: BTreeMap<(u16, u16), BTreeSet<u16>>,
    pub exposed: BTreeSet<(u16, u16)>,
    /// Per address the values it may hold, those of them constants put there, and whether a
    /// computed value may be.
    pub values: Vec<B8>,
    trust: Vec<B8>,
    pub data: Vec<bool>,
    page: Vec<B8>,
    readers: Vec<Vec<u32>>,
    read: FxHashSet<(u16, u32)>,
    wide: FxHashMap<u32, Box<Dense>>,
    ids: FxHashMap<(u16, Option<Set>), u32>,
    keys: Vec<Key>,
    states: Vec<Option<Rc<State>>>,
    work: BinaryHeap<Reverse<(Key, u32)>>,
    queued: Vec<bool>,
    pub starts: BTreeMap<u16, B8>,
    pub edges: FxHashSet<(u16, u16)>,
    pub branches: BTreeMap<u16, u8>,
    pub stores: BTreeMap<u16, Store>,
    pub unresolved: BTreeSet<u16>,
    pub transfers: BTreeMap<u16, Set>,
    pub opcodes: BTreeMap<u16, B8>,
    pub executed: Vec<B8>,
    observed: FxHashMap<u16, Set>,
}

fn or_in(d: &mut B8, s: &B8) {
    *d = or8(d, s);
}

fn subset(a: &B8, b: &B8) -> bool {
    and8(a, b) == *a
}

fn page_of(d: &Dense, h: usize) -> B8 {
    [d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]]
}

/// `smc._shift`: the return addresses once the stack pointer moves by `-k`.
fn shift(rets: &Rets, k: i32, new: Option<(u8, u16)>) -> Rets {
    let mut out: Rets = rets
        .iter()
        .filter(|(o, _)| (1..0xFF).contains(&(*o as i32 + k)))
        .map(|(o, v)| ((*o as i32 + k) as u8, v.clone()))
        .collect();
    if let Some((o, a)) = new {
        out.retain(|r| r.0 != o);
        out.push((o, Set::one(a as u32)));
        out.sort_by_key(|r| r.0);
    }
    out
}

/// `smc._join`.
fn join(s: &State, t: &State) -> State {
    let mut regs = s.regs;
    for (r, o) in regs.iter_mut().zip(&t.regs) {
        or_in(r, o);
    }
    let ov = if Rc::ptr_eq(&s.ov, &t.ov) {
        s.ov.clone()
    } else {
        let cells = s.ov.cells.iter();
        Rc::new(Ov {
            any: false,
            cells: cells
                .filter_map(|(a, v)| t.ov.get(*a).map(|w| (*a, or8(v, w))))
                .collect(),
        })
    };
    let rets = s.rets.iter().filter_map(|(o, v)| {
        let w = t.rets.iter().find(|r| r.0 == *o)?;
        Some((*o, if *v == w.1 { v.clone() } else { v.or(&w.1) }))
    });
    let mut pend = s.pend.clone();
    for (k, v) in &t.pend {
        pend.entry(*k).or_default().extend(v);
    }
    let mut fo: Fo = [None; 4];
    for (out, pair) in fo.iter_mut().zip(s.fo.iter().zip(&t.fo)) {
        if let (Some((r, a0, a1)), Some((q, b0, b1))) = pair {
            if r == q {
                *out = Some((*r, or8(a0, b0), or8(a1, b1)));
            }
        }
    }
    State {
        regs,
        ov,
        rets: rets.collect(),
        pend,
        ctx: s.ctx.union(&t.ctx).copied().collect(),
        fo,
    }
}

/// `smc._Mem`: one instruction's view of memory, the state's overlay, else the global values.
struct View<'a> {
    an: &'a mut Smc,
    pc: u16,
    node: u32,
    ov: Rc<Ov>,
    stack: bool,
    pend: BTreeMap<VByte, BTreeSet<u16>>,
    ctx: BTreeSet<u16>,
    i0: bool,
    /// The only addresses it may store to, when its address is computed.
    limit: Option<Set>,
}

impl<'a> View<'a> {
    fn new(an: &'a mut Smc, node: u32, st: &State) -> Self {
        View {
            pc: an.keys[node as usize].0,
            an,
            node,
            ov: st.ov.clone(),
            stack: false,
            pend: st.pend.clone(),
            ctx: st.ctx.clone(),
            i0: st.regs[I][0] & 1 != 0,
            limit: None,
        }
    }

    fn hidden(&self) -> usize {
        self.an.unmapped[self.pc as usize] as usize
    }

    /// `_Analysis.const`: the values of `a` from the image or constant stores.
    fn constant(&mut self, a: u16) -> B8 {
        self.an.reads(a, self.node);
        if self.an.data[a as usize] {
            return NONE8;
        }
        let trust = self.an.trust[a as usize];
        and8(&self.byte(a), &trust)
    }

    fn constant_word(&mut self, lo: u16, hi: u16) -> Set {
        let l = self.constant(lo);
        let h = self.constant(hi);
        word(&l, &h)
    }

    /// `_Analysis.install`.
    fn install(&mut self, v: u16, sites: &BTreeSet<u16>) -> Res<()> {
        let (lo, hi) = (v, v.wrapping_add(1));
        let targets = self.word(lo, hi);
        if self.an.data[lo as usize] || self.an.data[hi as usize] {
            for &pc in sites {
                let t = self.an.transfers.entry(pc).or_default();
                *t = t.or(&targets);
            }
            return Ok(());
        }
        for h in targets.iter() {
            let h = h as u16;
            self.an.chain.extend(self.ctx.iter().map(|&e| (e, v, h)));
            self.an.handler(h, v)?;
        }
        Ok(())
    }

    /// `_Analysis.vector_store`.
    fn vector_store(&mut self, a: u16) -> Res<()> {
        let v = self.an.vbase[&a];
        let k = a.wrapping_sub(v) as u8;
        if let Some(firsts) = self.pend.remove(&(v, 1 - k)) {
            for f in firsts {
                self.an.pairs.entry((f, v)).or_default().insert(self.pc);
            }
        } else if !self.ov.contains(v.wrapping_add(1 - k as u16)) {
            self.pend.entry((v, k)).or_default().insert(self.pc);
            if !self.i0 {
                return Ok(());
            }
            self.an.exposed.insert((self.pc, v));
        }
        self.install(v, &BTreeSet::from([self.pc]))
    }

    /// `_Analysis.release`.
    fn release(&mut self, exposed: bool) -> Res<()> {
        for ((v, _), firsts) in self.pend.clone() {
            if exposed {
                self.an.exposed.extend(firsts.iter().map(|&f| (f, v)));
            }
            self.install(v, &firsts)?;
        }
        Ok(())
    }

    /// `_Analysis.computed`: whether an address byte of `op` may hold a computed value.
    fn computed(&mut self, op: u8, st: &State) -> bool {
        let len = info(op).len as u16;
        let mut cells: Vec<u16> = (1..len).map(|k| self.pc.wrapping_add(k)).collect();
        let mode = OPCODES[op as usize].1;
        if matches!(mode, "indx" | "indy") {
            let base = Set::Small(self.byte(cells[0]));
            let index = if mode == "indx" { st.regs[1] } else { one8(0) };
            for (z, x) in base.iter().flat_map(|z| iter8(&index).map(move |x| (z, x))) {
                cells.extend([(z + x) & 0xFF, (z + x + 1) & 0xFF].map(|a| a as u16));
            }
        }
        for &a in &cells {
            self.an.reads(a, self.node);
        }
        cells.iter().any(|&a| self.an.data[a as usize])
    }

    /// `_Analysis._follow`: the targets built from constants only, and the return addresses.
    fn follow(&mut self, kind: CtrlKind, rets: &Rets) -> (Set, Rets) {
        let (a1, a2) = (self.pc.wrapping_add(1), self.pc.wrapping_add(2));
        let top = |k: u8| {
            let r = rets.iter().find(|r| r.0 == k);
            r.map_or(Set::default(), |r| r.1.clone())
        };
        match kind {
            CtrlKind::Br { .. } => {
                let mut d = dense();
                for b in iter8(&self.constant(a1)) {
                    let t = a2.wrapping_add(b as u8 as i8 as u16);
                    d[(t >> 6) as usize] |= 1 << (t & 63);
                }
                (Set::norm(d), rets.clone())
            }
            CtrlKind::Jmp => (self.constant_word(a1, a2), rets.clone()),
            CtrlKind::Jsr => (self.constant_word(a1, a2), shift(rets, 2, Some((1, a2)))),
            CtrlKind::JmpInd => {
                let mut out = Set::default();
                for p in self.constant_word(a1, a2).iter() {
                    let hi = (p & 0xFF00) | ((p + 1) & 0xFF);
                    out = out.or(&self.constant_word(p as u16, hi as u16));
                }
                (out, rets.clone())
            }
            CtrlKind::Brk => {
                let to = self.constant_word(0xFFFE, 0xFFFF);
                (to, shift(rets, 3, Some((2, a2))))
            }
            CtrlKind::Rts => (rot(&top(1), 1, 2), shift(rets, -2, None)),
            CtrlKind::Rti => (top(2), shift(rets, -3, None)),
            _ => (Set::default(), rets.clone()),
        }
    }
}

impl Memory for View<'_> {
    fn byte(&mut self, a: u16) -> B8 {
        let k = self.hidden();
        if k != 0 && self.an.hidden[k][(a >> 6) as usize] >> (a & 63) & 1 != 0 {
            return TOP8;
        }
        if let Some(v) = self.ov.get(a) {
            return *v;
        }
        self.an.reads(a, self.node);
        self.an.values[a as usize]
    }

    fn load(&mut self, addrs: &Set) -> Res<B8> {
        if let Some(a) = addrs.single() {
            return Ok(self.byte(a as u16));
        }
        let mut d = addrs.to_dense();
        let k = self.hidden();
        if k != 0
            && d.iter()
                .zip(self.an.hidden[k].iter())
                .any(|(x, y)| x & y != 0)
        {
            return Ok(TOP8);
        }
        let mut out = NONE8;
        for (a, v) in &self.ov.cells {
            let (w, bit) = ((a >> 6) as usize, 1u64 << (a & 63));
            if d[w] & bit != 0 {
                or_in(&mut out, v);
                d[w] &= !bit;
            }
        }
        or_in(&mut out, &self.an.gather(&d, self.node));
        if empty8(&out) {
            return Err(Unsupported);
        }
        Ok(out)
    }

    fn store(&mut self, addrs: &Set, vals: &B8) -> Res<()> {
        if addrs.is_empty() || empty8(vals) {
            return Err(Unsupported);
        }
        let limited = self.limit.as_ref().map(|l| addrs.and(l));
        if limited.as_ref().is_some_and(|l| l != addrs) {
            self.an.unresolved.insert(self.pc);
        }
        let addrs = limited.as_ref().unwrap_or(addrs);
        let k = self.hidden();
        let addrs = &if k != 0 && !addrs.is_top16() {
            addrs.minus(&Set::Wide(self.an.hidden[k].clone()))
        } else {
            addrs.clone()
        };
        if addrs.is_empty() {
            return Ok(());
        }
        let rec = self.an.stores.entry(self.pc).or_insert_with(Store::new);
        addrs.or_into(&mut rec.addrs);
        or_in(&mut rec.vals, vals);
        let vals = if self.an.widen && single8(vals).is_none() {
            &TOP8
        } else {
            vals
        };
        if addrs.is_top16() {
            self.an.unresolved.insert(self.pc);
            return Ok(());
        }
        let fresh = rec.seen.insert((addrs.clone(), *vals));
        let list = addrs.values();
        self.stack |= list.iter().any(|a| a >> 8 == 1);
        if fresh {
            self.an.scatter(&list, vals);
        }
        if let [a] = list[..] {
            Rc::make_mut(&mut self.ov).set(a as u16, *vals);
        } else if self.ov.cells.iter().any(|c| addrs.has(c.0 as u32)) {
            for c in &mut Rc::make_mut(&mut self.ov).cells {
                if addrs.has(c.0 as u32) {
                    or_in(&mut c.1, vals);
                }
            }
        }
        for a in list {
            if self.an.vbase.contains_key(&(a as u16)) {
                self.vector_store(a as u16)?;
            }
        }
        Ok(())
    }
}

impl Store {
    fn new() -> Self {
        Store {
            addrs: dense(),
            vals: NONE8,
            seen: FxHashSet::default(),
        }
    }
}

/// What an instruction's opcode pushes less what it pulls, by register pushes and pulls.
fn pushes(op: u8) -> i32 {
    match OPCODES[op as usize].0 {
        "PHA" | "PHP" => 1,
        "PLA" | "PLP" => -1,
        _ => 0,
    }
}

impl Smc {
    /// The analysis of the 65536 bytes `image`; `unmapped` gives per instruction address the
    /// index in `hidden` of the addresses that are not memory to it, 0 for none.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        image: &[u8],
        sp: u8,
        vectors: Vec<u16>,
        unmapped: Vec<u8>,
        hidden: Vec<Box<Dense>>,
        stored: Option<FxHashMap<u16, Set>>,
        code: Vec<bool>,
        widen: bool,
    ) -> Self {
        let values: Vec<B8> = image.iter().map(|&b| one8(b as u32)).collect();
        let page = values
            .chunks(0x100)
            .map(|c| c.iter().fold(NONE8, |s, v| or8(&s, v)))
            .collect();
        let vbase = vectors
            .iter()
            .flat_map(|&v| [(v, v), (v.wrapping_add(1), v)])
            .collect();
        Smc {
            image: image.to_vec(),
            sp,
            vectors,
            vbase,
            unmapped,
            hidden,
            stored,
            code,
            widen,
            handlers: BTreeMap::new(),
            taken: FxHashSet::default(),
            chain: BTreeSet::new(),
            pairs: BTreeMap::new(),
            exposed: BTreeSet::new(),
            trust: values.clone(),
            values,
            data: vec![false; 0x10000],
            page,
            readers: vec![vec![]; 0x10000],
            read: FxHashSet::default(),
            wide: FxHashMap::default(),
            ids: FxHashMap::default(),
            keys: vec![],
            states: vec![],
            work: BinaryHeap::new(),
            queued: vec![],
            starts: BTreeMap::new(),
            edges: FxHashSet::default(),
            branches: BTreeMap::new(),
            stores: BTreeMap::new(),
            unresolved: BTreeSet::new(),
            transfers: BTreeMap::new(),
            opcodes: BTreeMap::new(),
            executed: vec![NONE8; 0x10000],
            observed: FxHashMap::default(),
        }
    }

    fn reads(&mut self, a: u16, node: u32) {
        if self.read.insert((a, node)) {
            self.readers[a as usize].push(node);
        }
    }

    /// `_Analysis.gather`.
    fn gather(&mut self, addrs: &Dense, node: u32) -> B8 {
        let mut out = NONE8;
        for h in 0..0x100 {
            let used = page_of(addrs, h);
            if used == TOP8 {
                or_in(&mut out, &self.page[h]);
            } else {
                for l in iter8(&used) {
                    or_in(&mut out, &self.values[h << 8 | l as usize]);
                }
            }
        }
        let seen = self.wide.entry(node).or_insert_with(dense);
        for (x, y) in seen.iter_mut().zip(addrs) {
            *x |= y;
        }
        out
    }

    /// `_Analysis.scatter`.
    fn scatter(&mut self, addrs: &[u32], vals: &B8) {
        let constant = single8(vals).is_some();
        let mut grown = dense();
        let mut any = false;
        for &a in addrs {
            let k = a as usize;
            let mut grow = !subset(vals, &self.values[k]);
            if constant {
                grow |= !subset(vals, &self.trust[k]);
                or_in(&mut self.trust[k], vals);
            } else {
                grow |= !self.data[k];
                self.data[k] = true;
            }
            if !grow {
                continue;
            }
            any = true;
            grown[k >> 6] |= 1 << (k & 63);
            or_in(&mut self.values[k], vals);
            or_in(&mut self.page[k >> 8], vals);
            for i in 0..self.readers[k].len() {
                self.enqueue(self.readers[k][i]);
            }
        }
        if any {
            let words: Vec<usize> = (0..grown.len()).filter(|&w| grown[w] != 0).collect();
            let hit = |d: &Dense| words.iter().any(|&w| d[w] & grown[w] != 0);
            let nodes: Vec<u32> = self
                .wide
                .iter()
                .filter(|(_, d)| hit(d))
                .map(|(&n, _)| n)
                .collect();
            for n in nodes {
                self.enqueue(n);
            }
        }
    }

    fn enqueue(&mut self, node: u32) {
        let k = node as usize;
        if !self.queued[k] {
            self.queued[k] = true;
            let key = self.keys[k].clone();
            self.work.push(Reverse((key, node)));
        }
    }

    /// `_Analysis.add`.
    fn add(&mut self, pc: u16, st: State) {
        let key = (pc, st.rets.first().map(|r| r.1.clone()));
        let node = match self.ids.get(&key) {
            Some(&n) => n,
            None => {
                let n = self.keys.len() as u32;
                self.keys
                    .push((pc, key.1.clone().map(|r| Rc::new(Place(r)))));
                self.states.push(None);
                self.queued.push(false);
                self.ids.insert(key, n);
                n
            }
        };
        let k = node as usize;
        let st = match &self.states[k] {
            Some(old) => {
                let new = join(old, &st);
                if new == **old {
                    return;
                }
                new
            }
            None => st,
        };
        self.states[k] = Some(Rc::new(st));
        self.enqueue(node);
    }

    /// `_Analysis.seed`: enter `addr` in an unknown context of registers `regs`.
    pub fn seed(&mut self, addr: u16, regs: Regs) {
        let st = State {
            regs,
            ov: Rc::default(),
            rets: vec![],
            pend: BTreeMap::new(),
            ctx: BTreeSet::new(),
            fo: [None; 4],
        };
        self.add(addr, st);
    }

    /// `_Analysis.entry`: enter `addr` with `regs` under a call or interrupt frame, the
    /// latter's pushes a store site of `vector` when given.
    pub fn entry(&mut self, addr: u16, mut regs: Regs, irq: bool, vector: Option<u16>) {
        regs[SP] = one8(self.sp as u32);
        let ret = if irq {
            RETURN
        } else {
            (RETURN + 0xFFFF) & 0xFFFF
        } as u16;
        let mut frame = vec![one8(ret as u32 >> 8), one8(ret as u32 & 0xFF)];
        if irq {
            frame.push(TOP8);
            regs[I] = one8(1);
        }
        let at = |k: usize| 0x100 | ((self.sp as u32 + k as u32) & 0xFF);
        let sites: Vec<u32> = (0..frame.len()).map(|k| at(frame.len() - k)).collect();
        let pushed: Vec<u32> = (1..4).map(at).collect();
        let mut ov = Ov::default();
        for (&a, v) in sites.iter().zip(&frame) {
            ov.set(a as u16, *v);
            self.scatter(&[a], v);
        }
        if let Some(v) = vector {
            let rec = self.stores.entry(v).or_insert_with(Store::new);
            for &a in &pushed {
                rec.addrs[(a >> 6) as usize] |= 1 << (a & 63);
            }
            rec.vals = TOP8;
            self.scatter(&pushed, &TOP8);
        }
        let st = State {
            regs,
            ov: Rc::new(ov),
            rets: vec![(1 + irq as u8, Set::one(ret as u32))],
            pend: BTreeMap::new(),
            ctx: BTreeSet::from([addr]),
            fo: [None; 4],
        };
        self.add(addr, st);
    }

    /// `_Analysis.handler`.
    fn handler(&mut self, h: u16, v: u16) -> Res<()> {
        self.interrupt(h, v);
        self.handlers.entry(h).or_default().insert(v);
        Ok(())
    }

    /// `_Analysis.interrupt`.
    pub fn interrupt(&mut self, h: u16, v: u16) {
        if self.code[h as usize] && self.taken.insert((h, v)) {
            self.entry(h, unknown(), true, Some(v));
        }
    }

    /// The transfer at `src` was taken to `dst` in a run.
    pub fn observe(&mut self, src: u16, dst: u16) {
        let t = self.observed.entry(src).or_default();
        *t = t.or(&Set::one(dst as u32));
    }

    /// `_Analysis.image_handlers`.
    pub fn image_handlers(&mut self) -> Res<bool> {
        let mut new = false;
        for v in self.vectors.clone() {
            let at = |k: u16| self.image[v.wrapping_add(k) as usize];
            let h = u16::from_le_bytes([at(0), at(1)]);
            let known = self.handlers.get(&h).is_some_and(|vs| vs.contains(&v));
            if self.starts.contains_key(&h) && !known {
                self.handler(h, v)?;
                new = true;
            }
        }
        Ok(new)
    }

    /// The instructions waiting.
    pub fn waiting(&self) -> usize {
        self.work.len()
    }

    /// Take at most `n` instructions off the worklist; how many it took.
    pub fn run(&mut self, n: usize) -> Res<usize> {
        for k in 0..n {
            let Some(Reverse((_, node))) = self.work.pop() else {
                return Ok(k);
            };
            self.queued[node as usize] = false;
            self.process(node)?;
        }
        Ok(n)
    }

    /// Per instruction address the join of its states' registers.
    pub fn registers(&self) -> BTreeMap<u16, Regs> {
        let mut out: BTreeMap<u16, Regs> = BTreeMap::new();
        for (key, st) in self.keys.iter().zip(&self.states) {
            let st = st.as_ref().expect("a node has a state");
            let regs = out.entry(key.0).or_insert([NONE8; 16]);
            for (r, o) in regs.iter_mut().zip(&st.regs) {
                or_in(r, o);
            }
        }
        out
    }

    /// `_Analysis.process`.
    fn process(&mut self, node: u32) -> Res<()> {
        let st = self.states[node as usize].clone().expect("a state");
        let mut view = View::new(self, node, &st);
        let pc = view.pc;
        if !st.pend.is_empty() && view.i0 {
            view.release(true)?;
        }
        if !view.an.code[pc as usize] {
            let mut out = State {
                regs: unknown(),
                pend: view.pend,
                fo: [None; 4],
                ..(*st).clone()
            };
            out.regs[SP] = st.regs[SP];
            return self.execute(node, &out, pc, RTS);
        }
        let ops = view.byte(pc);
        let ok = view.constant(pc);
        or_in(self.starts.entry(pc).or_insert(NONE8), &ops);
        if !subset(&ops, &ok) {
            let rest = [0, 1, 2, 3].map(|k| ops[k] & !ok[k]);
            or_in(self.opcodes.entry(pc).or_insert(NONE8), &rest);
        }
        for op in iter8(&ok) {
            self.execute(node, &st, pc, op as u8)?;
        }
        Ok(())
    }

    fn execute(&mut self, node: u32, st: &State, pc: u16, op: u8) -> Res<()> {
        let inf = info(op);
        or_in(&mut self.executed[pc as usize], &one8(op as u32));
        let mut view = View::new(self, node, st);
        let next = matches!(inf.ctrl, CtrlKind::Next);
        let memory = next && MEMORY.contains(&OPCODES[op as usize].1);
        if memory && view.an.stored.is_some() && view.computed(op, st) {
            let seen = view.an.stored.as_ref().and_then(|s| s.get(&pc));
            view.limit = Some(seen.cloned().unwrap_or_default());
        }
        for k in 1..inf.len as u16 {
            let a = pc.wrapping_add(k);
            let v = view.byte(a);
            or_in(&mut view.an.executed[a as usize], &v);
        }
        let mut regs = st.regs;
        let mut origins: Fo = [None; 4];
        let succ = step(op, pc, &mut regs, &mut view, Some(&mut origins))?;
        let fo = carry(&st.fo, inf.writes, &origins);
        let (follow, rets) = if next {
            let d = pushes(op);
            let moved = inf.writes >> SP & 1 != 0 && d == 0;
            let kept = !moved && (d != 0 || !view.stack);
            (
                None,
                if kept {
                    shift(&st.rets, d, None)
                } else {
                    vec![]
                },
            )
        } else {
            let (to, rets) = view.follow(inf.ctrl, &st.rets);
            (Some(to), rets)
        };
        let through = matches!(inf.ctrl, CtrlKind::JmpInd) && {
            let ptrs = view.constant_word(pc.wrapping_add(1), pc.wrapping_add(2));
            view.an.vectors.iter().any(|&v| ptrs.has(v as u32))
        };
        for s in succ {
            let (mut targets, mut regs, mut sfo) = (s.targets, s.regs, fo);
            if let CtrlKind::Br { flag, pol } = inf.ctrl {
                let value = pol as u32 ^ (s.kind != TAKEN) as u32;
                let Some(cut) = refine(regs, &fo, flag, value) else {
                    continue;
                };
                (regs, sfo) = cut;
                *view.an.branches.entry(pc).or_insert(0) |= s.kind;
            }
            if let Some(follow) = follow
                .as_ref()
                .filter(|_| s.kind == EXEC || s.kind == TAKEN)
            {
                let rest = targets.minus(follow);
                if !rest.is_empty() {
                    let t = view.an.transfers.entry(pc).or_default();
                    *t = t.or(&rest);
                    let allowed = match view.an.observed.get(&pc) {
                        Some(o) => follow.or(o),
                        None => follow.clone(),
                    };
                    targets = targets.and(&allowed);
                }
            }
            if matches!(inf.ctrl, CtrlKind::Rts | CtrlKind::Rti) && targets.has(RETURN) {
                view.an.edges.insert((pc, RETURN as u16));
                targets = targets.minus(&Set::one(RETURN));
                view.release(false)?;
            }
            for t in targets.iter() {
                let t = t as u16;
                view.an.edges.insert((pc, t));
                let out = State {
                    regs,
                    ov: view.ov.clone(),
                    rets: rets.clone(),
                    pend: view.pend.clone(),
                    ctx: if through {
                        BTreeSet::from([t])
                    } else {
                        view.ctx.clone()
                    },
                    fo: sfo,
                };
                view.an.add(t, out);
            }
        }
        Ok(())
    }
}

/// Any registers and flags, every other slot zero.
pub fn unknown() -> Regs {
    let mut regs = [one8(0); 16];
    for r in &mut regs[..4] {
        *r = TOP8;
    }
    for f in [8, 9, 10, 11, 13, 14] {
        regs[f] = [3, 0, 0, 0];
    }
    regs
}
