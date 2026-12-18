//! Value-set images of an opcode's compiled value semantics (`cloudchaymber.flow.semantics.image`).
//!
//! An [`Image`] holds the compiled steps of one opcode's value semantics. From a value set per
//! input (a byte's 256 bits, a flag's two), it gives per output the values it takes over every
//! combination of the members, and per related branch flag and register the register's values
//! where the flag is 0 and where it is 1. Outputs over at most [`TABLE`] input combinations are
//! read from tables made once; larger ones are evaluated per combination.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// A set of bytes: bit `b` of word `b / 64` for byte `b`.
pub type Set = [u64; 4];
/// Every byte.
pub const FULL: Set = [u64::MAX; 4];
/// The most input combinations an image enumerates; past it every output is any value.
pub const LIMIT: u64 = 1 << 20;
/// The most entries an output's table holds.
pub const TABLE: usize = 1 << 18;
/// The most input combinations the shared run of every tabled output spans.
const GRID: usize = 1 << 20;

/// A step's operand: a constant, an input by index, or an earlier step's slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arg {
    K(i64),
    In(usize),
    V(usize),
}

/// A step's P-Code operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mn {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Left,
    Right,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Carry,
}

impl Mn {
    /// The operation of P-Code mnemonic `s`, None for one no value semantics uses.
    pub fn parse(s: &str) -> Option<Mn> {
        Some(match s {
            "INT_ADD" => Mn::Add,
            "INT_SUB" => Mn::Sub,
            "INT_AND" => Mn::And,
            "INT_OR" => Mn::Or,
            "INT_XOR" => Mn::Xor,
            "INT_LEFT" => Mn::Left,
            "INT_RIGHT" => Mn::Right,
            "INT_EQUAL" => Mn::Equal,
            "INT_NOTEQUAL" => Mn::NotEqual,
            "INT_LESS" => Mn::Less,
            "INT_LESSEQUAL" => Mn::LessEqual,
            "INT_CARRY" => Mn::Carry,
            _ => return None,
        })
    }
}

/// One compiled step: `slot = mn(a, b)` over `insize`-byte inputs, kept to `outsize` bytes.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub slot: usize,
    pub mn: Mn,
    pub a: Arg,
    pub b: Arg,
    pub insize: u8,
    pub outsize: u8,
}

/// An output: the inputs it reads (None: unmodelled, any value), where its value is, and
/// whether it is a flag (values 0 and non-zero) rather than a byte.
#[derive(Clone, Debug)]
pub struct Out {
    pub axes: Option<Vec<usize>>,
    pub slot: Arg,
    pub flag: bool,
}

/// The register of a relation: an output, or an input the flag reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reg {
    Out(usize),
    In(usize),
}

/// What a function gives per input combination: an output's value, or a register's value
/// with bit 8 the flag's.
#[derive(Clone, Copy, Debug)]
enum Code {
    Out(usize),
    Rel(usize, Reg),
}

/// A function's codes over every combination of its axes (the last fastest), and per value of
/// the other axes the codes over the last axis's every value.
struct Table {
    codes: Vec<u16>,
    rows: Vec<[u64; 8]>,
    all: [u64; 8],
}

struct Fun {
    axes: Vec<usize>,
    code: Code,
    table: OnceLock<Option<Table>>,
    used: AtomicU64,
}

/// Every tabled output's codes over the combinations of `axes`.
struct Grid {
    axes: Vec<usize>,
    cols: Vec<Option<Vec<u16>>>,
}

/// A step's operand over every combination: a constant or a column.
#[derive(Clone, Copy)]
enum Src<'a> {
    K(i32),
    S(&'a [i32]),
}

fn binop(dst: &mut [i32], a: Src, b: Src, m: i32, f: impl Fn(i32, i32) -> i32) {
    match (a, b) {
        (Src::S(x), Src::S(y)) => {
            for ((d, &x), &y) in dst.iter_mut().zip(x).zip(y) {
                *d = f(x, y) & m;
            }
        }
        (Src::S(x), Src::K(c)) => {
            for (d, &x) in dst.iter_mut().zip(x) {
                *d = f(x, c) & m;
            }
        }
        (Src::K(c), Src::S(y)) => {
            for (d, &y) in dst.iter_mut().zip(y) {
                *d = f(c, y) & m;
            }
        }
        (Src::K(c), Src::K(e)) => dst.fill(f(c, e) & m),
    }
}

/// Step `st` over a chunk of combinations into `dst`, as numpy's int32 arrays compute it.
fn columnar(dst: &mut [i32], st: &Step, a: Src, b: Src) {
    let m = mask(st.outsize) as i32;
    let top = 1i32 << (8 * st.insize as u32);
    match st.mn {
        Mn::Add => binop(dst, a, b, m, i32::wrapping_add),
        Mn::Sub => binop(dst, a, b, m, i32::wrapping_sub),
        Mn::And => binop(dst, a, b, m, |x, y| x & y),
        Mn::Or => binop(dst, a, b, m, |x, y| x | y),
        Mn::Xor => binop(dst, a, b, m, |x, y| x ^ y),
        Mn::Left => binop(dst, a, b, m, |x, y| x.checked_shl(y as u32).unwrap_or(0)),
        Mn::Right => binop(dst, a, b, m, |x, y| x.checked_shr(y as u32).unwrap_or(0)),
        Mn::Equal => binop(dst, a, b, m, |x, y| (x == y) as i32),
        Mn::NotEqual => binop(dst, a, b, m, |x, y| (x != y) as i32),
        Mn::Less => binop(dst, a, b, m, |x, y| (x < y) as i32),
        Mn::LessEqual => binop(dst, a, b, m, |x, y| (x <= y) as i32),
        Mn::Carry => binop(dst, a, b, m, |x, y| (x.wrapping_add(y) >= top) as i32),
    }
}

/// The combinations the grid runs its steps over at a time.
const CHUNK: usize = 2048;

/// The members of one input's value set, and whether they are its every value.
struct Members {
    vals: Vec<u16>,
    full: bool,
}

/// The image of one opcode's value semantics (module docs).
pub struct Image {
    sizes: Vec<usize>,
    steps: Vec<Step>,
    nslots: usize,
    outs: Vec<Out>,
    funs: Vec<Fun>,
    nrels: usize,
    grid: OnceLock<Option<Grid>>,
}

fn bit(acc: &mut [u64; 8], c: u16) {
    acc[(c >> 6) as usize] |= 1 << (c & 63);
}

fn mask(size: u8) -> i64 {
    if size >= 8 {
        -1
    } else {
        (1i64 << (8 * size as u32)) - 1
    }
}

/// `axes` of inputs of `sizes` in table order: flags first, so that a byte is the last axis
/// where any is.
fn ordered(sizes: &[usize], mut axes: Vec<usize>) -> Vec<usize> {
    axes.sort_by_key(|&a| (sizes[a] > 2, a));
    axes
}

/// The union of `a` and `b`, ascending.
fn union(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut u: Vec<usize> = a.iter().chain(b).copied().collect();
    u.sort_unstable();
    u.dedup();
    u
}

impl Image {
    /// The image of inputs of `sizes` values (256 or 2), `steps` computing `outs`, relating
    /// per `(flag output, register)` of `rels`.
    pub fn new(sizes: Vec<usize>, steps: Vec<Step>, outs: Vec<Out>, rels: &[(usize, Reg)]) -> Self {
        let nslots = steps.iter().map(|s| s.slot + 1).max().unwrap_or(0);
        let mut funs: Vec<Fun> = outs
            .iter()
            .enumerate()
            .map(|(o, out)| Fun {
                axes: ordered(&sizes, out.axes.clone().unwrap_or_default()),
                code: Code::Out(o),
                table: OnceLock::new(),
                used: AtomicU64::new(0),
            })
            .collect();
        for &(f, r) in rels {
            let fa = outs[f].axes.as_deref().unwrap_or_default();
            let axes = ordered(
                &sizes,
                match r {
                    Reg::Out(o) => union(fa, outs[o].axes.as_deref().unwrap_or_default()),
                    Reg::In(_) => fa.to_vec(),
                },
            );
            funs.push(Fun {
                axes,
                code: Code::Rel(f, r),
                table: OnceLock::new(),
                used: AtomicU64::new(0),
            });
        }
        Image {
            sizes,
            steps,
            nslots,
            outs,
            funs,
            nrels: rels.len(),
            grid: OnceLock::new(),
        }
    }

    /// The number of inputs.
    pub fn inputs(&self) -> usize {
        self.sizes.len()
    }

    /// The number of outputs.
    pub fn outputs(&self) -> usize {
        self.outs.len()
    }

    fn run(&self, ins: &[i64], vals: &mut [i64]) {
        let get = |a: Arg, vals: &[i64]| match a {
            Arg::K(c) => c,
            Arg::In(k) => ins[k],
            Arg::V(s) => vals[s],
        };
        for s in &self.steps {
            let (x, y) = (get(s.a, vals), get(s.b, vals));
            let v = match s.mn {
                Mn::Add => x.wrapping_add(y),
                Mn::Sub => x.wrapping_sub(y),
                Mn::And => x & y,
                Mn::Or => x | y,
                Mn::Xor => x ^ y,
                Mn::Left => x.checked_shl(y as u32).unwrap_or(0),
                Mn::Right => x.checked_shr(y as u32).unwrap_or(0),
                Mn::Equal => (x == y) as i64,
                Mn::NotEqual => (x != y) as i64,
                Mn::Less => (x < y) as i64,
                Mn::LessEqual => (x <= y) as i64,
                Mn::Carry => (x.wrapping_add(y) >= 1i64 << (8 * s.insize as u32)) as i64,
            };
            vals[s.slot] = v & mask(s.outsize);
        }
    }

    fn value(&self, o: usize, ins: &[i64], vals: &[i64]) -> u16 {
        let v = match self.outs[o].slot {
            Arg::K(c) => c,
            Arg::In(k) => ins[k],
            Arg::V(s) => vals[s],
        } as u8;
        if self.outs[o].flag {
            (v != 0) as u16
        } else {
            v as u16
        }
    }

    /// Function `f`'s code at the input values `ins`, the steps run into `slots`.
    fn coded(&self, f: usize, ins: &[i64], slots: &[i64]) -> u16 {
        match self.funs[f].code {
            Code::Out(o) => self.value(o, ins, slots),
            Code::Rel(fl, r) => {
                let reg = match r {
                    Reg::Out(o) => self.value(o, ins, slots),
                    Reg::In(k) => ins[k] as u8 as u16,
                };
                reg | self.value(fl, ins, slots) << 8
            }
        }
    }

    fn size(&self, axes: &[usize]) -> usize {
        axes.iter().map(|&a| self.sizes[a]).product()
    }

    /// The index in a table over `axes` of the input values `ins`.
    fn index(&self, axes: &[usize], ins: &[i64]) -> usize {
        axes.iter()
            .fold(0, |i, &a| i * self.sizes[a] + ins[a] as usize)
    }

    /// Calls `f(ins)` for every combination of `axes`' values, in table order, the other inputs
    /// 0.
    fn each(&self, axes: &[usize], mut f: impl FnMut(&[i64])) {
        let mut ins = vec![0i64; self.sizes.len()];
        for i in 0..self.size(axes) {
            let mut r = i;
            for &a in axes.iter().rev() {
                ins[a] = (r % self.sizes[a]) as i64;
                r /= self.sizes[a];
            }
            f(&ins);
        }
    }

    /// Input `k`'s value at each combination of `axes`, in table order (0 off them).
    fn column(&self, axes: &[usize], k: usize) -> Vec<i32> {
        let n = self.size(axes);
        let Some(at) = axes.iter().position(|&a| a == k) else {
            return vec![0; n];
        };
        let stride: usize = axes[at + 1..].iter().map(|&a| self.sizes[a]).product();
        let size = self.sizes[k];
        let mut out = Vec::with_capacity(n);
        for _ in 0..n / (stride * size) {
            for v in 0..size as i32 {
                out.extend(std::iter::repeat_n(v, stride));
            }
        }
        out
    }

    /// The index in a table over `whole` of each combination of `axes` (among them), in
    /// table order, the other axes 0.
    fn gather(&self, axes: &[usize], whole: &[usize]) -> impl Iterator<Item = usize> {
        let mut at = vec![0usize];
        for &a in axes {
            let k = whole
                .iter()
                .position(|&w| w == a)
                .expect("an axis of the grid");
            let stride: usize = whole[k + 1..].iter().map(|&w| self.sizes[w]).product();
            at = at
                .iter()
                .flat_map(|&b| (0..self.sizes[a]).map(move |v| b + v * stride))
                .collect();
        }
        at.into_iter()
    }

    /// Every tabled output's codes over the inputs any of them reads, the steps run a column
    /// at a time over every combination: `(axes, per output its codes)`.
    fn grid(&self) -> Option<&Grid> {
        self.grid
            .get_or_init(|| {
                let tabled = |o: &Out| o.axes.as_deref().is_some_and(|a| self.size(a) <= TABLE);
                let mut axes: Vec<usize> = Vec::new();
                for o in &self.outs {
                    if tabled(o) {
                        axes = union(&axes, o.axes.as_deref().unwrap_or_default());
                    }
                }
                let axes = ordered(&self.sizes, axes);
                if self.size(&axes) > GRID {
                    return None;
                }
                let n = self.size(&axes);
                let mut used = vec![false; self.sizes.len()];
                let args = self.steps.iter().flat_map(|st| [st.a, st.b]);
                for a in args.chain(self.outs.iter().map(|o| o.slot)) {
                    if let Arg::In(k) = a {
                        used[k] = true;
                    }
                }
                let ins: Vec<Vec<i32>> = (0..self.sizes.len())
                    .map(|k| {
                        if used[k] {
                            self.column(&axes, k)
                        } else {
                            Vec::new()
                        }
                    })
                    .collect();
                let mut slots: Vec<Vec<i32>> = vec![vec![0; CHUNK]; self.nslots];
                let mut cols: Vec<Option<Vec<u16>>> = self
                    .outs
                    .iter()
                    .map(|o| tabled(o).then(|| Vec::with_capacity(n)))
                    .collect();
                for lo in (0..n).step_by(CHUNK) {
                    let hi = (lo + CHUNK).min(n);
                    for st in &self.steps {
                        let mut dst = std::mem::take(&mut slots[st.slot]);
                        let get = |a: Arg| match a {
                            Arg::K(c) => Src::K(c as i32),
                            Arg::In(k) => Src::S(&ins[k][lo..hi]),
                            Arg::V(v) => Src::S(&slots[v][..hi - lo]),
                        };
                        columnar(&mut dst[..hi - lo], st, get(st.a), get(st.b));
                        slots[st.slot] = dst;
                    }
                    for (o, col) in self.outs.iter().zip(cols.iter_mut()) {
                        let Some(col) = col else { continue };
                        let flag = o.flag;
                        let code = |v: i32| {
                            let b = v as u8;
                            if flag {
                                (b != 0) as u16
                            } else {
                                b as u16
                            }
                        };
                        match o.slot {
                            Arg::K(c) => col.extend(std::iter::repeat_n(code(c as i32), hi - lo)),
                            Arg::In(k) => col.extend(ins[k][lo..hi].iter().map(|&v| code(v))),
                            Arg::V(v) => col.extend(slots[v][..hi - lo].iter().map(|&v| code(v))),
                        }
                    }
                }
                Some(Grid { axes, cols })
            })
            .as_ref()
    }

    /// Output `o`'s value at the input values `ins` by its table, None where it has none.
    fn lookup(&self, o: usize, ins: &[i64]) -> Option<u16> {
        let t = self.table(o)?;
        Some(t.codes[self.index(&self.funs[o].axes, ins)])
    }

    fn table(&self, f: usize) -> Option<&Table> {
        self.funs[f]
            .table
            .get_or_init(|| {
                let axes = &self.funs[f].axes;
                let n = self.size(axes);
                if n > TABLE {
                    return None;
                }
                let mut codes = Vec::with_capacity(n);
                let grid = self.grid();
                let sub = grid.filter(|g| axes.iter().all(|a| g.axes.contains(a)));
                if let Some(g) = sub {
                    let col = |o: usize| g.cols[o].as_ref();
                    match self.funs[f].code {
                        Code::Out(o) => {
                            if let Some(c) = col(o) {
                                codes.extend(self.gather(axes, &g.axes).map(|i| c[i]));
                            }
                        }
                        Code::Rel(fl, Reg::Out(o)) => {
                            if let (Some(fc), Some(rc)) = (col(fl), col(o)) {
                                let at = self.gather(axes, &g.axes);
                                codes.extend(at.map(|i| rc[i] | fc[i] << 8));
                            }
                        }
                        Code::Rel(fl, Reg::In(k)) => {
                            if let Some(fc) = col(fl) {
                                let at = self.gather(axes, &g.axes);
                                let kv = self.column(axes, k);
                                codes.extend(at.zip(kv).map(|(i, v)| v as u16 | fc[i] << 8));
                            }
                        }
                    }
                }
                if codes.is_empty() {
                    let mut slots = vec![0i64; self.nslots];
                    self.each(axes, |ins| {
                        let got = match self.funs[f].code {
                            Code::Out(o) => grid.and_then(|g| {
                                let c = g.cols[o].as_ref()?;
                                Some(c[self.index(&g.axes, ins)])
                            }),
                            Code::Rel(fl, r) => {
                                let flag = self.lookup(fl, ins);
                                let reg = match r {
                                    Reg::Out(o) => self.lookup(o, ins),
                                    Reg::In(k) => Some(ins[k] as u8 as u16),
                                };
                                flag.zip(reg).map(|(flag, reg)| reg | flag << 8)
                            }
                        };
                        codes.push(got.unwrap_or_else(|| {
                            self.run(ins, &mut slots);
                            self.coded(f, ins, &slots)
                        }));
                    });
                }
                let width = axes.last().map_or(1, |&a| self.sizes[a]);
                let mut all = [0u64; 8];
                let rows = codes
                    .chunks(width)
                    .map(|row| {
                        let mut acc = [0u64; 8];
                        for &c in row {
                            bit(&mut acc, c);
                        }
                        for (x, y) in all.iter_mut().zip(acc) {
                            *x |= y;
                        }
                        acc
                    })
                    .collect();
                Some(Table { codes, rows, all })
            })
            .as_ref()
    }

    /// Function `f`'s table where it has one made, or where the combinations evaluated
    /// without it, `n` more among them, reach a quarter of its size; else None.
    fn ready(&self, f: usize, n: u64) -> Option<&Table> {
        let fun = &self.funs[f];
        if let Some(t) = fun.table.get() {
            return t.as_ref();
        }
        let size = self.size(&fun.axes) as u64;
        if size > TABLE as u64 || fun.used.fetch_add(n, Ordering::Relaxed) + n < size / 4 {
            return None;
        }
        self.table(f)
    }

    /// Function `f`'s codes over every combination of the members `mem` by its table `t`.
    fn tabled(&self, f: usize, t: &Table, mem: &[Members]) -> [u64; 8] {
        let axes = &self.funs[f].axes;
        let Some((&last, lead)) = axes.split_last() else {
            return t.all;
        };
        if axes.iter().all(|&a| mem[a].full) {
            return t.all;
        }
        let mut acc = [0u64; 8];
        let width = self.sizes[last];
        let mut idx = vec![0usize; lead.len()];
        loop {
            let mut base = 0;
            for (k, &a) in lead.iter().enumerate() {
                base = base * self.sizes[a] + mem[a].vals[idx[k]] as usize;
            }
            if mem[last].full {
                for (x, y) in acc.iter_mut().zip(t.rows[base]) {
                    *x |= y;
                }
            } else {
                let row = &t.codes[base * width..(base + 1) * width];
                for &m in &mem[last].vals {
                    bit(&mut acc, row[m as usize]);
                }
            }
            if acc == t.all || !next(&mut idx, lead, mem) {
                return acc;
            }
        }
    }

    /// The codes of the functions `fs` over every combination of the members `mem`, those of
    /// one axes without a table from one run of the steps per combination.
    fn codes(&self, fs: &[usize], mem: &[Members]) -> Vec<[u64; 8]> {
        let mut acc = vec![[0u64; 8]; fs.len()];
        let mut direct: Vec<usize> = Vec::new();
        for (k, &f) in fs.iter().enumerate() {
            let n = self.funs[f]
                .axes
                .iter()
                .map(|&a| mem[a].vals.len() as u64)
                .product();
            match self.ready(f, n) {
                Some(t) => acc[k] = self.tabled(f, t, mem),
                None => direct.push(k),
            }
        }
        while let Some(&first) = direct.first() {
            let axes = &self.funs[fs[first]].axes;
            let (group, rest): (Vec<usize>, Vec<usize>) = direct
                .iter()
                .partition(|&&k| self.funs[fs[k]].axes == *axes);
            direct = rest;
            let mut ins = vec![0i64; self.sizes.len()];
            let mut slots = vec![0i64; self.nslots];
            let mut idx = vec![0usize; axes.len()];
            loop {
                for (k, &a) in axes.iter().enumerate() {
                    ins[a] = mem[a].vals[idx[k]] as i64;
                }
                self.run(&ins, &mut slots);
                for &k in &group {
                    bit(&mut acc[k], self.coded(fs[k], &ins, &slots));
                }
                if !next(&mut idx, axes, mem) {
                    break;
                }
            }
        }
        acc
    }

    fn members(&self, sets: &[Set]) -> Vec<Members> {
        sets.iter()
            .zip(&self.sizes)
            .map(|(s, &size)| {
                let vals: Vec<u16> = (0..size as u16)
                    .filter(|&b| s[(b >> 6) as usize] >> (b & 63) & 1 != 0)
                    .collect();
                Members {
                    full: vals.len() == size,
                    vals,
                }
            })
            .collect()
    }

    /// The values of output `o` where nothing is known: every byte, or a flag's 0 and 1.
    pub fn top(&self, o: usize) -> Set {
        if self.outs[o].flag {
            [3, 0, 0, 0]
        } else {
            FULL
        }
    }

    /// None where some input has no value; else whether the inputs' combinations are past
    /// [`LIMIT`].
    fn past(&self, mem: &[Members]) -> Option<bool> {
        let mut n: u64 = 1;
        for m in mem {
            if m.vals.is_empty() {
                return None;
            }
            n = n.saturating_mul(m.vals.len() as u64);
        }
        Some(n > LIMIT)
    }

    /// Per output its values from the input value `sets`, and per relation of [`Image::new`]
    /// the register's values where the flag is 0 and where it is 1 (none where some input has
    /// no value or the inputs' combinations are past [`LIMIT`]).
    pub fn image(&self, sets: &[Set]) -> (Vec<Set>, Vec<(Set, Set)>) {
        let mem = self.members(sets);
        match self.past(&mem) {
            None => (vec![[0; 4]; self.outs.len()], Vec::new()),
            Some(true) => (
                (0..self.outs.len()).map(|o| self.top(o)).collect(),
                Vec::new(),
            ),
            Some(false) => {
                let n = self.outs.len();
                let fs: Vec<usize> = (0..n + self.nrels)
                    .filter(|&f| f >= n || self.outs[f].axes.is_some())
                    .collect();
                let got = self.codes(&fs, &mem);
                let mut outs: Vec<Set> = (0..n).map(|o| self.top(o)).collect();
                let mut rels = Vec::with_capacity(self.nrels);
                for (&f, c) in fs.iter().zip(got) {
                    if f < n {
                        outs[f] = [c[0], c[1], c[2], c[3]];
                    } else {
                        rels.push(([c[0], c[1], c[2], c[3]], [c[4], c[5], c[6], c[7]]));
                    }
                }
                (outs, rels)
            }
        }
    }

    /// Output `o`'s values from the input value `sets`, as [`Image::image`] gives them.
    pub fn output(&self, o: usize, sets: &[Set]) -> Set {
        let mem = self.members(sets);
        match self.past(&mem) {
            None => [0; 4],
            Some(false) if self.outs[o].axes.is_some() => {
                let c = self.codes(&[o], &mem)[0];
                [c[0], c[1], c[2], c[3]]
            }
            _ => self.top(o),
        }
    }
}

/// Advance the odometer `idx` over the members of `axes`; false once past its last.
fn next(idx: &mut [usize], axes: &[usize], mem: &[Members]) -> bool {
    for k in (0..idx.len()).rev() {
        idx[k] += 1;
        if idx[k] < mem[axes[k]].vals.len() {
            return true;
        }
        idx[k] = 0;
    }
    false
}
