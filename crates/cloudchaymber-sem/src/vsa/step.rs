//! `cloudchaymber.vsa.step` over [`Set`]s: one instruction's value-set semantics through a
//! path's [`View`] of memory, with the flag origins of its branch flags.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::OnceLock;

use cloudchaymber_pcode::{CtrlKind, Op, Opc, Slot, Space, Template, Vn};

use super::set::{
    and8, bitwise, bitwise16, count8, dense, iter8, one8, or8, or_rot16, pages, rot, rot8, word,
    Bitwise, Dense, Set, B8, NONE8, TOP8, WORDS,
};
use crate::OPCODES;

/// A state the Python reference treats in a way this port does not follow (an empty value
/// set where a value is taken, an op it cannot evaluate): the caller runs the reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsupported;

pub type Res<T> = Result<T, Unsupported>;

/// Successor kinds: an executed instruction's, a branch taken, a branch falling through.
pub const EXEC: u8 = 1;
pub const TAKEN: u8 = 4;
pub const FALLTHRU: u8 = 8;
pub const SP: usize = 3;
/// The branch flags (C, Z, V, N), the slots of [`Fo`].
pub const BRANCH_FLAGS: [u8; 4] = [8, 9, 13, 14];
const STATUS_BITS: [(usize, u32); 6] = [(8, 0), (9, 1), (10, 2), (11, 3), (13, 6), (14, 7)];

/// The registers' value sets.
pub type Regs = [B8; 16];
/// A flag origin: register `r` and its values giving the flag 0 and 1.
pub type Origin = (u8, B8, B8);
/// Flag origins by [`BRANCH_FLAGS`] slot.
pub type Fo = [Option<Origin>; 4];

/// The [`Fo`] slot of a branch flag.
pub fn flag_slot(f: u8) -> Option<usize> {
    BRANCH_FLAGS.iter().position(|&x| x == f)
}

/// A source of a cone's leaf scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Leaf {
    P(usize, usize),
    Pre(u8),
    U(u16),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arg {
    C(i64),
    Lane,
    Leaf(usize),
    Op(usize),
}

#[derive(Clone, Debug)]
struct ProgOp {
    opc: Opc,
    out_size: u32,
    in_sizes: [u32; 2],
    args: Vec<Arg>,
}

/// A branch flag as a function of one A/X/Y register's new value and scalar leaves.
#[derive(Clone, Debug)]
struct Cone {
    slot: usize,
    r: u8,
    prog: Vec<ProgOp>,
    leaves: Vec<Leaf>,
    /// The masks of a cone without leaves.
    fixed: Option<(B8, B8)>,
}

/// The index register, wrap and base addressing of an indexed load.
#[derive(Clone, Copy, Debug)]
pub struct Index {
    pub reg: usize,
    pub wrap: u32,
    pub abs: bool,
    pub indy: bool,
}

/// What [`step`] needs of an opcode.
pub struct Info {
    ops: &'static [Op],
    bus: Vec<bool>,
    cones: Vec<Cone>,
    /// The registers it writes, with its stack and interrupt traffic's.
    pub writes: u16,
    pub ctrl: CtrlKind,
    pub(super) len: u8,
    /// Its table-load indexing, for an indexed load.
    pub index: Option<Index>,
    /// One past the greatest unique offset it uses.
    nuniq: usize,
}

/// Every opcode's [`Info`].
pub fn info(op: u8) -> &'static Info {
    static T: OnceLock<Vec<Info>> = OnceLock::new();
    &T.get_or_init(|| (0..=255u8).map(compile).collect())[op as usize]
}

const READS: [&str; 14] = [
    "ADC", "AND", "BIT", "CMP", "CPX", "CPY", "EOR", "LAX", "LAS", "LDA", "LDX", "LDY", "ORA",
    "SBC",
];
const RMWS: [&str; 12] = [
    "ASL", "LSR", "ROL", "ROR", "INC", "DEC", "SLO", "RLA", "SRE", "RRA", "DCP", "ISC",
];

fn index_of(op: u8) -> Option<Index> {
    let (mn, mode) = OPCODES[op as usize];
    if !READS.contains(&mn) && !RMWS.contains(&mn) {
        return None;
    }
    let (reg, wrap) = match mode {
        "absx" => (1, 0xFFFF),
        "absy" => (2, 0xFFFF),
        "zpx" => (1, 0xFF),
        "zpy" => (2, 0xFF),
        "indy" => (2, 0xFFFF),
        _ => return None,
    };
    Some(Index {
        reg,
        wrap,
        abs: mode.starts_with("abs"),
        indy: mode == "indy",
    })
}

fn compile(op: u8) -> Info {
    let t = Template::of(op);
    let ops = t.ops();
    let mut writes = 0u16;
    for o in ops {
        if !o.out.is_none() && o.out.space() == Space::Reg {
            writes |= 1 << o.out.off();
        }
    }
    match t.ctrl {
        CtrlKind::Jsr | CtrlKind::Rts => writes |= 1 << SP,
        CtrlKind::Rti => {
            writes |= 1 << SP;
            for (i, _) in STATUS_BITS {
                writes |= 1 << i;
            }
        }
        CtrlKind::Brk => writes |= 1 << SP | 1 << 10,
        _ => {}
    }
    Info {
        ops,
        bus: crate::bus_only(ops),
        cones: cones(ops),
        writes,
        ctrl: t.ctrl,
        len: t.len,
        index: index_of(op),
        nuniq: ops
            .iter()
            .flat_map(|o| o.inputs().iter().chain([&o.out]))
            .filter(|v| !v.is_none() && v.space() == Space::Unique)
            .map(|v| v.off() as usize + 1)
            .max()
            .unwrap_or(0),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Src {
    P(usize, usize),
    C(i64),
    R(u8, Option<usize>),
    U(u16, usize),
}

fn is_axy(r: u8) -> bool {
    r < 3
}

/// `vsa._cones`: each branch flag's cone over one lane register.
fn cones(ops: &[Op]) -> Vec<Cone> {
    let mut cur: [Option<usize>; 16] = [None; 16];
    let mut udef: Vec<Option<usize>> = vec![None; 0x100];
    let mut srcs: Vec<Vec<Src>> = vec![];
    for (i, o) in ops.iter().enumerate() {
        let row = o
            .inputs()
            .iter()
            .enumerate()
            .map(|(j, v)| match v.space() {
                Space::Const if v.slot() != Slot::Fixed => Src::P(i, j),
                Space::Const => Src::C(v.off() as i64),
                Space::Reg => Src::R(v.off() as u8, cur[v.off() as usize]),
                _ => Src::U(v.off() as u16, udef[v.off() as usize].expect("unique set")),
            })
            .collect();
        srcs.push(row);
        if !o.out.is_none() {
            let off = o.out.off() as usize;
            if o.out.space() == Space::Reg {
                cur[off] = Some(i);
            } else {
                udef[off] = Some(i);
            }
        }
    }
    let mut out = vec![];
    for (slot, &f) in BRANCH_FLAGS.iter().enumerate() {
        let Some(top) = cur[f as usize] else { continue };
        let mut need: Vec<usize> = vec![];
        let mut lanes: Vec<Option<u8>> = vec![];
        let mut leaves: Vec<Leaf> = vec![];
        let mut todo = vec![top];
        while let Some(k) = todo.pop() {
            if need.contains(&k) {
                continue;
            }
            need.push(k);
            if matches!(ops[k].opc, Opc::Load | Opc::Store) && !lanes.contains(&None) {
                lanes.push(None);
            }
            for &src in &srcs[k] {
                match src {
                    Src::R(r, d) if is_axy(r) && d == cur[r as usize] => {
                        if !lanes.contains(&Some(r)) {
                            lanes.push(Some(r));
                        }
                    }
                    Src::R(r, None) => leaves.push(Leaf::Pre(r)),
                    Src::U(off, d) if ops[d].opc == Opc::Load => leaves.push(Leaf::U(off)),
                    Src::P(i, j) => leaves.push(Leaf::P(i, j)),
                    Src::C(_) => {}
                    Src::R(_, Some(d)) | Src::U(_, d) => todo.push(d),
                }
            }
        }
        if lanes.len() != 1 {
            continue;
        }
        let Some(lane) = lanes[0] else { continue };
        leaves.sort_by_key(|l| format!("{l:?}"));
        leaves.dedup();
        need.sort_unstable();
        let mut prog = vec![];
        for &k in &need {
            let o = &ops[k];
            let args = srcs[k]
                .iter()
                .map(|&src| match src {
                    Src::C(v) => Arg::C(v),
                    Src::R(r, d) if r == lane && d == cur[r as usize] => Arg::Lane,
                    Src::P(i, j) => Arg::Leaf(leaf_index(&leaves, Leaf::P(i, j))),
                    Src::U(off, d) => match leaves.iter().position(|&l| l == Leaf::U(off)) {
                        Some(n) => Arg::Leaf(n),
                        None => Arg::Op(need.iter().position(|&x| x == d).unwrap()),
                    },
                    Src::R(r, None) => Arg::Leaf(leaf_index(&leaves, Leaf::Pre(r))),
                    Src::R(_, Some(d)) => Arg::Op(need.iter().position(|&x| x == d).unwrap()),
                })
                .collect();
            let ins = o.inputs();
            prog.push(ProgOp {
                opc: o.opc,
                out_size: o.out.size(),
                in_sizes: [ins[0].size(), ins.get(1).map_or(0, |v| v.size())],
                args,
            });
        }
        let mut cone = Cone {
            slot,
            r: lane,
            prog,
            leaves,
            fixed: None,
        };
        if cone.leaves.is_empty() {
            cone.fixed = flag_masks(&cone, &[]).ok();
        }
        out.push(cone);
    }
    out
}

fn leaf_index(leaves: &[Leaf], l: Leaf) -> usize {
    leaves.iter().position(|&x| x == l).expect("leaf")
}

/// `vsa._concrete`.
fn concrete(opc: Opc, a: i64, b: i64, mask: i64, mask0: i64) -> Res<i64> {
    Ok(match opc {
        Opc::IntAdd => (a + b) & mask,
        Opc::IntSub => (a - b) & mask,
        Opc::IntAnd => a & b,
        Opc::IntOr => a | b,
        Opc::IntXor => a ^ b,
        Opc::IntLeft => {
            if !(0..48).contains(&b) || a < 0 {
                return Err(Unsupported);
            }
            (a << b) & mask
        }
        Opc::IntRight => {
            if !(0..64).contains(&b) || a < 0 {
                return Err(Unsupported);
            }
            a >> b
        }
        Opc::IntEqual => (a == b) as i64,
        Opc::IntNotEqual => (a != b) as i64,
        Opc::IntLess => (a < b) as i64,
        Opc::IntLessEqual => (a <= b) as i64,
        Opc::IntCarry => (a + b > mask0) as i64,
        _ => return Err(Unsupported),
    })
}

fn mask_of(size: u32) -> i64 {
    (1i64 << (8 * size)) - 1
}

/// `vsa.evaluate` on scalars.
fn evaluate(opc: Opc, out_size: u32, in_sizes: [u32; 2], a: i64, b: i64) -> Res<i64> {
    if matches!(opc, Opc::Copy | Opc::IntZext) {
        return Ok(a);
    }
    concrete(opc, a, b, mask_of(out_size), mask_of(in_sizes[0]))
}

fn is_compare(opc: Opc) -> bool {
    matches!(
        opc,
        Opc::IntCarry | Opc::IntLess | Opc::IntLessEqual | Opc::IntEqual | Opc::IntNotEqual
    )
}

/// `vsa._compare` from the sets' extremes.
fn compare(opc: Opc, m0: &Set, m1: &Set, mask0: i64) -> (bool, bool) {
    let (lo0, hi0) = (m0.min() as i64, m0.max() as i64);
    let (lo1, hi1) = (m1.min() as i64, m1.max() as i64);
    match opc {
        Opc::IntCarry => (lo0 + lo1 <= mask0, hi0 + hi1 > mask0),
        Opc::IntLess => (hi0 >= lo1, lo0 < hi1),
        Opc::IntLessEqual => (hi0 > lo1, lo0 <= hi1),
        _ => {
            let eq = (!(m0 == m1 && m0.single().is_some()), m0.intersects(m1));
            if opc == Opc::IntEqual {
                eq
            } else {
                (eq.1, eq.0)
            }
        }
    }
}

/// `{a + b mod 256**width}`.
fn shifts(m0: &Set, m1: &Set, width: u32) -> Set {
    let (big, small) = if m0.count() < m1.count() {
        (m1, m0)
    } else {
        (m0, m1)
    };
    if width == 1 {
        let b = big.small().expect("byte set");
        let mut out = NONE8;
        for v in small.iter() {
            out = or8(&out, &rot8(&b, v));
            if out == TOP8 {
                break;
            }
        }
        return Set::Small(out);
    }
    let d = big.to_dense();
    let nz: Vec<usize> = (0..WORDS).filter(|&i| d[i] != 0).collect();
    let mut out = dense();
    for v in small.iter() {
        or_rot16(&mut out, &d, &nz, v);
        if out.iter().all(|&w| w == !0) {
            break;
        }
    }
    Set::norm(out)
}

/// `{-v mod 256**width}`.
fn neg(m: &Set, width: u32) -> Set {
    let mask = (1u32 << (8 * width)) - 1;
    if width == 1 {
        let mut out = NONE8;
        for v in m.iter() {
            let n = v.wrapping_neg() & mask;
            out[(n >> 6) as usize] |= 1 << (n & 63);
        }
        return Set::Small(out);
    }
    let mut out = dense();
    for v in m.iter() {
        let n = v.wrapping_neg() & mask;
        out[(n >> 6) as usize] |= 1 << (n & 63);
    }
    Set::norm(out)
}

/// `vsa.apply`: the value set of a non-memory op over its input sets.
pub fn apply(opc: Opc, out_size: u32, in_sizes: [u32; 2], m0: &Set, m1: &Set) -> Res<Set> {
    if matches!(opc, Opc::Copy | Opc::IntZext) {
        return Ok(m0.clone());
    }
    if m0.is_empty() || m1.is_empty() {
        return Err(Unsupported);
    }
    if let (Some(a), Some(b)) = (m0.single(), m1.single()) {
        let v = evaluate(opc, out_size, in_sizes, a as i64, b as i64)?;
        if !(0..1 << (8 * out_size)).contains(&v) {
            return Err(Unsupported);
        }
        return Ok(Set::one(v as u32));
    }
    let mask0 = mask_of(in_sizes[0]);
    if is_compare(opc) {
        let (zero, one) = compare(opc, m0, m1, mask0);
        return Ok(Set::Small([zero as u64 | (one as u64) << 1, 0, 0, 0]));
    }
    if matches!(opc, Opc::IntAdd | Opc::IntSub)
        && in_sizes[0] == in_sizes[1]
        && in_sizes[0] == out_size
    {
        return Ok(if opc == Opc::IntAdd {
            shifts(m0, m1, out_size)
        } else {
            shifts(m0, &neg(m1, out_size), out_size)
        });
    }
    let bw = match opc {
        Opc::IntAnd => Some(Bitwise::And),
        Opc::IntOr => Some(Bitwise::Or),
        Opc::IntXor => Some(Bitwise::Xor),
        _ => None,
    };
    let (n0, n1) = (m0.count(), m1.count());
    if let Some(bw) = bw.filter(|_| in_sizes[0] == out_size && in_sizes[1] == out_size) {
        let (big, small, nb, ns) = if n0 < n1 {
            (m1, m0, n1, n0)
        } else {
            (m0, m1, n0, n1)
        };
        let pairs = nb as u64 * ns as u64;
        if out_size == 1 {
            if nb > 32 {
                return Ok(by_bits(big, small, bw, out_size));
            }
        } else {
            let (pa, pb) = (pages(m0), pages(m1));
            let mut paged = 0u64;
            for (_, l) in &pa {
                let nl = count8(l);
                for (_, m) in &pb {
                    paged += 40 * nl.min(count8(m)) as u64 + 8;
                }
            }
            let bits = ns as u64 * (WORDS as u64) * 16;
            if paged < pairs.min(bits) {
                return Ok(bitwise16(&pa, &pb, bw));
            }
            if bits < pairs {
                return Ok(by_bits(big, small, bw, out_size));
            }
        }
    }
    let mask = mask_of(out_size);
    let full = 1u32 << (8 * out_size);
    let mut out = if out_size == 1 {
        vec![0u64; 4]
    } else {
        vec![0u64; WORDS]
    };
    let mut n = 0u32;
    let b = m1.values();
    'outer: for x in m0.iter() {
        for &y in &b {
            let v = concrete(opc, x as i64, y as i64, mask, mask0)?;
            if !(0..full as i64).contains(&v) {
                return Err(Unsupported);
            }
            let (k, bit) = ((v >> 6) as usize, 1u64 << (v & 63));
            if out[k] & bit == 0 {
                out[k] |= bit;
                n += 1;
                if n == full {
                    break 'outer;
                }
            }
        }
    }
    Ok(if out_size == 1 {
        Set::Small([out[0], out[1], out[2], out[3]])
    } else {
        Set::norm(out.into_boxed_slice().try_into().unwrap())
    })
}

/// `{x op v}` for `x` in `big`, `v` in `small`: `big` mapped per value of `small`.
fn by_bits(big: &Set, small: &Set, op: Bitwise, width: u32) -> Set {
    if width == 1 {
        let b = big.small().expect("byte set");
        let mut out = NONE8;
        for v in small.iter() {
            let mut s = b;
            bitwise(&mut s, op, v, 8);
            out = or8(&out, &s);
            if out == TOP8 {
                break;
            }
        }
        return Set::Small(out);
    }
    let b = big.to_dense();
    let mut out = dense();
    let mut s = dense();
    for v in small.iter() {
        s.copy_from_slice(&b[..]);
        bitwise(&mut s[..], op, v, 16);
        for (o, w) in out.iter_mut().zip(s.iter()) {
            *o |= w;
        }
        if out.iter().all(|&w| w == !0) {
            break;
        }
    }
    Set::norm(out)
}

/// A path's stores: `cells` (sorted by address) and `any`, a store reached any address.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ov {
    pub any: bool,
    pub cells: Vec<(u16, B8)>,
}

impl Ov {
    pub fn get(&self, a: u16) -> Option<&B8> {
        self.cells
            .binary_search_by_key(&a, |c| c.0)
            .ok()
            .map(|k| &self.cells[k].1)
    }

    pub fn contains(&self, a: u16) -> bool {
        self.get(a).is_some()
    }

    pub(super) fn set(&mut self, a: u16, v: B8) {
        match self.cells.binary_search_by_key(&a, |c| c.0) {
            Ok(k) => self.cells[k].1 = v,
            Err(k) => self.cells.insert(k, (a, v)),
        }
    }
}

/// The resolver's memory: image bytes `m` and the constant bytes `cnst` (nonzero: constant).
pub struct Mem<'a> {
    pub m: &'a [u8],
    pub cnst: &'a [u8],
}

/// `resolve.View`: memory as one path sees it, with the addresses read and written when
/// `traced`.
pub struct View<'a> {
    mem: &'a Mem<'a>,
    pub ov: Rc<Ov>,
    pub reads: Option<Box<Dense>>,
    pub writes: Option<Box<Dense>>,
}

/// Memory as [`step`] sees it: value sets read and written at one address or a set of them.
pub trait Memory {
    fn byte(&mut self, a: u16) -> B8;
    fn load(&mut self, addrs: &Set) -> Res<B8>;
    fn store(&mut self, addrs: &Set, vals: &B8) -> Res<()>;

    fn word(&mut self, lo: u16, hi: u16) -> Set {
        let l = self.byte(lo);
        let h = self.byte(hi);
        word(&l, &h)
    }
}

fn mark(d: &mut Option<Box<Dense>>, a: u16) {
    if let Some(d) = d {
        d[(a >> 6) as usize] |= 1 << (a & 63);
    }
}

fn mark_set(d: &mut Option<Box<Dense>>, s: &Set) {
    if let Some(d) = d {
        s.or_into(d);
    }
}

impl<'a> View<'a> {
    pub fn new(mem: &'a Mem<'a>, ov: Rc<Ov>, traced: bool) -> Self {
        View {
            mem,
            ov,
            reads: traced.then(dense),
            writes: traced.then(dense),
        }
    }
}

impl Memory for View<'_> {
    fn byte(&mut self, a: u16) -> B8 {
        mark(&mut self.reads, a);
        if let Some(v) = self.ov.get(a) {
            return *v;
        }
        if self.mem.cnst[a as usize] != 0 && !self.ov.any {
            one8(self.mem.m[a as usize] as u32)
        } else {
            TOP8
        }
    }

    fn load(&mut self, addrs: &Set) -> Res<B8> {
        if let Some(a) = addrs.single() {
            return Ok(self.byte(a as u16));
        }
        if addrs.is_empty() {
            return Err(Unsupported);
        }
        mark_set(&mut self.reads, addrs);
        if self.ov.any {
            return Ok(TOP8);
        }
        let mut out = NONE8;
        let mut hit = NONE8;
        for a in addrs.iter() {
            match self.ov.get(a as u16) {
                Some(v) => hit = or8(&hit, v),
                None if self.mem.cnst[a as usize] == 0 => return Ok(TOP8),
                None => {
                    let b = self.mem.m[a as usize] as usize;
                    out[b >> 6] |= 1 << (b & 63);
                }
            }
        }
        Ok(or8(&out, &hit))
    }

    fn store(&mut self, addrs: &Set, vals: &B8) -> Res<()> {
        if addrs.is_empty() {
            return Err(Unsupported);
        }
        mark_set(&mut self.writes, addrs);
        if let Some(a) = addrs.single() {
            Rc::make_mut(&mut self.ov).set(a as u16, *vals);
            return Ok(());
        }
        if addrs.count() > 0x100 {
            let ov = Rc::make_mut(&mut self.ov);
            for c in ov.cells.iter_mut() {
                c.1 = TOP8;
            }
            ov.any = true;
            return Ok(());
        }
        let mut new = Vec::with_capacity(addrs.count() as usize);
        for a in addrs.iter() {
            new.push((a as u16, or8(&self.byte(a as u16), vals)));
        }
        let ov = Rc::make_mut(&mut self.ov);
        let old = std::mem::take(&mut ov.cells);
        let mut cells = Vec::with_capacity(old.len() + new.len());
        let (mut i, mut j) = (0, 0);
        while i < old.len() || j < new.len() {
            if j == new.len() || (i < old.len() && old[i].0 < new[j].0) {
                cells.push(old[i]);
                i += 1;
            } else {
                if i < old.len() && old[i].0 == new[j].0 {
                    i += 1;
                }
                cells.push(new[j]);
                j += 1;
            }
        }
        ov.cells = cells;
        Ok(())
    }
}

/// One successor: its kind, targets and registers.
pub struct Succ {
    pub kind: u8,
    pub targets: Set,
    pub regs: Regs,
}

fn byte_of(s: Set) -> Res<B8> {
    s.small().ok_or(Unsupported)
}

fn stack(sp: &B8) -> Set {
    let mut d = dense();
    d[4..8].copy_from_slice(sp);
    Set::norm(d)
}

fn push<M: Memory>(regs: &mut Regs, view: &mut M, vals: &B8) -> Res<()> {
    view.store(&stack(&regs[SP]), vals)?;
    regs[SP] = rot8(&regs[SP], 0xFF);
    Ok(())
}

fn pull_word<M: Memory>(regs: &mut Regs, view: &mut M) -> Set {
    let sp = regs[SP];
    let mut w = Set::default();
    for s in iter8(&sp) {
        let got = view.word(
            0x100 | ((s + 1) & 0xFF) as u16,
            0x100 | ((s + 2) & 0xFF) as u16,
        );
        w = w.or(&got);
    }
    regs[SP] = rot8(&sp, 2);
    w
}

fn status(regs: &Regs) -> Res<B8> {
    let mut vals = one8(0x30);
    for (i, s) in STATUS_BITS {
        let mut next = NONE8;
        for f in iter8(&regs[i]) {
            if f > 1 {
                return Err(Unsupported);
            }
            for v in iter8(&vals) {
                let x = v | f << s;
                next[(x >> 6) as usize] |= 1 << (x & 63);
            }
        }
        vals = next;
    }
    Ok(vals)
}

fn vector<M: Memory>(view: &mut M, ptrs: &Set) -> Set {
    if ptrs.is_top16() {
        return Set::top16();
    }
    let mut out = Set::default();
    for p in ptrs.iter() {
        let got = view.word(p as u16, ((p & 0xFF00) | ((p + 1) & 0xFF)) as u16);
        out = out.or(&got);
    }
    out
}

/// `vsa._flag_masks`: the lane values giving the cone's flag 0 and 1.
fn flag_masks(cone: &Cone, scalars: &[i64]) -> Res<(B8, B8)> {
    let mut m0 = NONE8;
    let mut m1 = NONE8;
    let mut env = vec![0i64; cone.prog.len()];
    for lane in 0..256i64 {
        for (k, p) in cone.prog.iter().enumerate() {
            let val = |a: &Arg| match *a {
                Arg::C(v) => v,
                Arg::Lane => lane,
                Arg::Leaf(n) => scalars[n],
                Arg::Op(n) => env[n],
            };
            let a = val(&p.args[0]);
            let b = p.args.get(1).map_or(0, val);
            env[k] = evaluate(p.opc, p.out_size, p.in_sizes, a, b)?;
        }
        let g = env[cone.prog.len() - 1];
        let (w, bit) = ((lane >> 6) as usize, 1u64 << (lane & 63));
        if g == 0 {
            m0[w] |= bit;
        } else if g == 1 {
            m1[w] |= bit;
        }
    }
    Ok((m0, m1))
}

fn slot_value<M: Memory>(view: &mut M, slot: Slot, pc: u16) -> Set {
    let at = |k: u16| pc.wrapping_add(k);
    match slot {
        Slot::Word => view.word(at(1), at(2)),
        Slot::B1 => Set::Small(view.byte(at(1))),
        Slot::B1Inc => Set::Small(rot8(&view.byte(at(1)), 1)),
        Slot::B2Inc => Set::Small(rot8(&view.byte(at(2)), 1)),
        Slot::Fixed => unreachable!("not operand-bound"),
    }
}

fn input<'s>(
    v: Vn,
    consts: &'s [(usize, usize, Set)],
    i: usize,
    j: usize,
    regs: &Regs,
    uniq: &'s [Option<Set>],
) -> Res<Cow<'s, Set>> {
    Ok(match v.space() {
        Space::Const if v.slot() != Slot::Fixed => Cow::Borrowed(
            consts
                .iter()
                .find(|c| c.0 == i && c.1 == j)
                .map(|c| &c.2)
                .ok_or(Unsupported)?,
        ),
        Space::Const => Cow::Owned(Set::one(v.off())),
        Space::Reg => Cow::Owned(Set::Small(regs[v.off() as usize])),
        _ => Cow::Borrowed(uniq[v.off() as usize].as_ref().ok_or(Unsupported)?),
    })
}

/// [`flag_masks`] of `op`'s cone, kept by its scalars.
fn cone_masks(op: u8, cone: &Cone, scalars: &[i64]) -> Res<(B8, B8)> {
    if let Some(m) = cone.fixed {
        return Ok(m);
    }
    type Masks = HashMap<(u8, usize, Vec<i64>), (B8, B8)>;
    thread_local! {
        static MASKS: RefCell<Masks> = RefCell::new(HashMap::new());
    }
    let key = (op, cone.slot, scalars.to_vec());
    if let Some(m) = MASKS.with(|c| c.borrow().get(&key).copied()) {
        return Ok(m);
    }
    let m = flag_masks(cone, scalars)?;
    MASKS.with(|c| c.borrow_mut().insert(key, m));
    Ok(m)
}

/// `vsa.step`: execute `op` at `pc` on `regs` (updated in place) through `view`; the
/// successors, and in `origins` the flag origins of the branch flags it sets when given.
pub fn step<M: Memory>(
    op: u8,
    pc: u16,
    regs: &mut Regs,
    view: &mut M,
    origins: Option<&mut Fo>,
) -> Res<Vec<Succ>> {
    let inf = info(op);
    let pre = (origins.is_some() && !inf.cones.is_empty()).then_some(*regs);
    let mut consts: Vec<(usize, usize, Set)> = vec![];
    for (i, o) in inf.ops.iter().enumerate() {
        for (j, v) in o.inputs().iter().enumerate() {
            if v.space() == Space::Const && v.slot() != Slot::Fixed {
                let s = slot_value(view, v.slot(), pc);
                consts.push((i, j, s));
            }
        }
    }
    let mut uniq: Vec<Option<Set>> = vec![None; inf.nuniq];
    for (i, o) in inf.ops.iter().enumerate() {
        if inf.bus[i] {
            continue;
        }
        let ins = o.inputs();
        let a = input(ins[0], &consts, i, 0, regs, &uniq)?;
        if o.opc == Opc::Store {
            let b = byte_of(input(ins[1], &consts, i, 1, regs, &uniq)?.into_owned())?;
            view.store(&a, &b)?;
            continue;
        }
        let res = if o.opc == Opc::Load {
            Set::Small(view.load(&a)?)
        } else if ins.len() > 1 {
            let b = input(ins[1], &consts, i, 1, regs, &uniq)?;
            apply(o.opc, o.out.size(), [ins[0].size(), ins[1].size()], &a, &b)?
        } else {
            apply(o.opc, o.out.size(), [ins[0].size(), 0], &a, &a)?
        };
        if o.out.space() == Space::Reg {
            regs[o.out.off() as usize] = byte_of(res)?;
        } else {
            uniq[o.out.off() as usize] = Some(res);
        }
    }
    if let (Some(pre), Some(origins)) = (pre, origins) {
        'cone: for cone in &inf.cones {
            let mut scalars = Vec::with_capacity(cone.leaves.len());
            for l in &cone.leaves {
                let m = match *l {
                    Leaf::P(i, j) => Cow::Borrowed(
                        consts
                            .iter()
                            .find(|c| c.0 == i && c.1 == j)
                            .map(|c| &c.2)
                            .ok_or(Unsupported)?,
                    ),
                    Leaf::Pre(r) => Cow::Owned(Set::Small(pre[r as usize])),
                    Leaf::U(off) => Cow::Borrowed(uniq[off as usize].as_ref().ok_or(Unsupported)?),
                };
                if m.is_empty() {
                    return Err(Unsupported);
                }
                match m.single() {
                    Some(v) => scalars.push(v as i64),
                    None => continue 'cone,
                }
            }
            let (m0, m1) = cone_masks(op, cone, &scalars)?;
            let r = regs[cone.r as usize];
            origins[cone.slot] = Some((cone.r, and8(&m0, &r), and8(&m1, &r)));
        }
    }
    let nxt = pc.wrapping_add(inf.len as u16);
    let at = |k: u16| pc.wrapping_add(k);
    Ok(match inf.ctrl {
        CtrlKind::Next => vec![Succ {
            kind: EXEC,
            targets: Set::one(nxt as u32),
            regs: *regs,
        }],
        CtrlKind::Br { flag, pol } => {
            let (flag, pol) = (flag as usize, pol as u32);
            let mut out = vec![];
            if regs[flag][0] >> pol & 1 != 0 {
                let mut taken = *regs;
                taken[flag] = one8(pol);
                let mut t = dense();
                for b in iter8(&view.byte(at(1))) {
                    let off = (b as i32 ^ 0x80) - 0x80;
                    let v = (nxt as i32 + off) as u32 & 0xFFFF;
                    t[(v >> 6) as usize] |= 1 << (v & 63);
                }
                out.push(Succ {
                    kind: TAKEN,
                    targets: Set::norm(t),
                    regs: taken,
                });
            }
            if regs[flag][0] >> (1 - pol) & 1 != 0 {
                regs[flag] = one8(1 - pol);
                out.push(Succ {
                    kind: FALLTHRU,
                    targets: Set::one(nxt as u32),
                    regs: *regs,
                });
            }
            out
        }
        CtrlKind::Jmp | CtrlKind::Jsr | CtrlKind::JmpInd => {
            let tgt = view.word(at(1), at(2));
            if inf.ctrl == CtrlKind::Jsr {
                let ret = pc.wrapping_add(2) as u32;
                push(regs, view, &one8(ret >> 8))?;
                push(regs, view, &one8(ret & 0xFF))?;
            }
            let targets = if inf.ctrl == CtrlKind::JmpInd {
                vector(view, &tgt)
            } else {
                tgt
            };
            vec![Succ {
                kind: EXEC,
                targets,
                regs: *regs,
            }]
        }
        CtrlKind::Rts => {
            let w = pull_word(regs, view);
            vec![Succ {
                kind: EXEC,
                targets: rot(&w, 1, 2),
                regs: *regs,
            }]
        }
        CtrlKind::Rti => {
            regs[SP] = rot8(&regs[SP], 1);
            let p = view.load(&stack(&regs[SP]))?;
            for (i, s) in STATUS_BITS {
                let mut f = NONE8;
                for v in iter8(&p) {
                    f[0] |= 1 << ((v >> s) & 1);
                }
                regs[i] = f;
            }
            let w = pull_word(regs, view);
            vec![Succ {
                kind: EXEC,
                targets: w,
                regs: *regs,
            }]
        }
        CtrlKind::Brk => {
            let ret = pc.wrapping_add(2) as u32;
            let st = status(regs)?;
            push(regs, view, &one8(ret >> 8))?;
            push(regs, view, &one8(ret & 0xFF))?;
            push(regs, view, &st)?;
            regs[10] = one8(1);
            let targets = view.word(0xFFFE, 0xFFFF);
            vec![Succ {
                kind: EXEC,
                targets,
                regs: *regs,
            }]
        }
        CtrlKind::Jam => vec![],
    })
}
