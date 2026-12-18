//! A program as the analysis reads it (`cloudchaymber.ranges.Code`): its graph of dense node
//! ids, the roles and value semantics of its forms, and its memory oracle.

use crate::{members, or, Set};
use cloudchaymber_sem::image::Image;
use rustc_hash::FxHashMap;

/// An addressing mode, as far as the analysis tells them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Imm,
    Zp,
    Zpx,
    Zpy,
    Abs,
    Absx,
    Absy,
    Rel,
    Other,
}

impl Mode {
    /// The mode named `s`.
    pub fn named(s: &str) -> Mode {
        match s {
            "imm" => Mode::Imm,
            "zp" => Mode::Zp,
            "zpx" => Mode::Zpx,
            "zpy" => Mode::Zpy,
            "abs" => Mode::Abs,
            "absx" => Mode::Absx,
            "absy" => Mode::Absy,
            "rel" => Mode::Rel,
            _ => Mode::Other,
        }
    }

    /// The index register of an indexed mode (`cloudchaymber.flow.memory.INDEXED`).
    pub fn indexed(self) -> Option<u8> {
        match self {
            Mode::Zpx | Mode::Absx => Some(1),
            Mode::Zpy | Mode::Absy => Some(2),
            _ => None,
        }
    }

    /// Whether the mode addresses one constant byte.
    pub fn direct(self) -> bool {
        matches!(self, Mode::Abs | Mode::Zp)
    }

    /// Whether the mode addresses the zero page.
    pub fn zp(self) -> bool {
        matches!(self, Mode::Zp | Mode::Zpx | Mode::Zpy)
    }
}

/// A role's control kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ctrl {
    Rti,
    Rts,
    Jsr,
    Jmp,
    Br,
    Other,
}

/// A role's value class, as far as the analysis tells them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    Compare,
    Load,
    Lax,
    Move,
    Sp,
    Arith,
    Other,
}

/// A role's stack use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stack {
    Push,
    Pull,
    None,
}

/// Where an opcode's `M` comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MFrom {
    None,
    Stack,
    Operand,
}

/// The role of a mnemonic in a mode (`cloudchaymber.flow.semantics.Role`).
#[derive(Clone, Debug)]
pub struct Role {
    pub mn: String,
    pub mode: Mode,
    pub ctrl: Ctrl,
    /// A branch's flag index and the flag value taking it.
    pub br: Option<(usize, u8)>,
    pub value: Value,
    /// A compare's register, a move's source and destination.
    pub arg: Vec<u8>,
    pub rmw: bool,
    pub stores: bool,
    pub stack: Stack,
    pub wild: bool,
    /// Its opcode's index in [`Code::ops`], None for an unknown one.
    pub op: Option<usize>,
}

/// An opcode's value semantics (`cloudchaymber.flow.semantics.Values`) with the image of its
/// first opcode of one value semantics.
pub struct Op<'a> {
    pub image: &'a Image,
    /// The image's index of the opcode, its cache's key.
    pub kin: usize,
    pub inputs: Vec<u8>,
    /// Per output, in the image's order, its name and inputs (None: unmodelled).
    pub outs: Vec<(u8, Option<Vec<u8>>)>,
    /// Per output name the input it copies, where it copies one.
    pub copies: [Option<u8>; crate::NAMES],
    pub m: MFrom,
    /// The image's relations `(flag, register)`, in its order.
    pub rels: Vec<(u8, u8)>,
    /// The branch flags it writes, and those it does not.
    pub flags: Vec<usize>,
    pub others: Vec<usize>,
    /// Per register it writes its register inputs.
    pub written: Vec<(usize, Vec<usize>)>,
    /// Per output name its index in [`Op::outs`].
    pub index: [Option<usize>; crate::NAMES],
    /// Whether some input is a branch flag.
    pub flagged: bool,
}

impl<'a> Op<'a> {
    /// The semantics of `image`'s opcode `kin`: `inputs`, `outs`, the inputs `copies` its
    /// outputs copy `(output, input)`, `m`, and the image's `rels`.
    pub fn new(
        image: &'a Image,
        kin: usize,
        inputs: Vec<u8>,
        outs: Vec<(u8, Option<Vec<u8>>)>,
        copied: &[(u8, u8)],
        m: MFrom,
        rels: Vec<(u8, u8)>,
    ) -> Self {
        let mut index = [None; crate::NAMES];
        for (k, (n, _)) in outs.iter().enumerate() {
            index[*n as usize] = Some(k);
        }
        let mut copies = [None; crate::NAMES];
        for &(o, i) in copied {
            copies[o as usize] = Some(i);
        }
        let flags: Vec<usize> = (0..4)
            .filter(|&f| index[crate::BRANCH[f] as usize].is_some())
            .collect();
        let others = (0..4).filter(|f| !flags.contains(f)).collect();
        let written = (0..3)
            .filter_map(|i| {
                let k = index[i]?;
                let regs = outs[k]
                    .1
                    .iter()
                    .flatten()
                    .filter(|&&a| a < 3)
                    .map(|&a| a as usize)
                    .collect();
                Some((i, regs))
            })
            .collect();
        let flagged = inputs.iter().any(|&a| crate::branch(a).is_some());
        Op {
            image,
            kin,
            inputs,
            outs,
            copies,
            m,
            rels,
            flags,
            others,
            written,
            index,
            flagged,
        }
    }

    /// The inputs output `n` reads: None where it is no output or unmodelled.
    pub fn axes(&self, n: u8) -> Option<&[u8]> {
        self.outs[self.index[n as usize]?].1.as_deref()
    }

    /// The relation of flag `f` and register `i`, by its index in [`Op::rels`].
    pub fn rel(&self, f: usize, i: usize) -> Option<usize> {
        self.rels
            .iter()
            .position(|&(fl, r)| fl == crate::BRANCH[f] && r as usize == i)
    }
}

/// One form of an instruction: its role, mode and operand.
#[derive(Clone, Debug)]
pub struct Form {
    pub role: usize,
    pub unknown: bool,
    pub mode: Mode,
    pub opd: Option<u32>,
}

/// The control flow, every node a dense id (`cloudchaymber.flow.graph.Graph`).
#[derive(Default)]
pub struct Graph {
    /// Per id its node's PC.
    pub pcs: Vec<u32>,
    /// Per id whether it is a node of the graph.
    pub node: Vec<bool>,
    /// The nodes in the graph's order.
    pub order: Vec<u32>,
    pub entries: Vec<u32>,
    pub succ: Vec<Vec<u32>>,
    pub forms: Vec<Vec<usize>>,
    pub calls: Vec<Option<(Vec<u32>, u32)>>,
    pub rets: Vec<Option<Vec<u32>>>,
    /// Per callee the registers it may write, where the graph says.
    pub maydef: Vec<Option<[bool; 3]>>,
    /// Per id its place in the graph's reverse postorder.
    pub rank: Vec<u32>,
    pub pred: Vec<Vec<u32>>,
    /// Per callee its call nodes.
    pub callers: Vec<Vec<u32>>,
}

/// The memory oracle (`cloudchaymber.flow.memory.CodeOnly`, `Facts`).
#[derive(Default)]
pub struct Memory {
    pub consts: FxHashMap<u32, u32>,
    pub values: FxHashMap<u32, Set>,
    pub rows: FxHashMap<u32, Vec<Set>>,
    pub stores: FxHashMap<u32, Set>,
    pub data: FxHashMap<u32, Set>,
    pub volatile: Vec<(i64, i64)>,
}

impl Memory {
    /// Whether the analysis follows the byte at `a`.
    pub fn held(&self, a: u32) -> bool {
        let a = a as i64;
        !(0x100..0x200).contains(&a) && !self.volatile.iter().any(|&(lo, hi)| lo <= a && a < hi)
    }

    /// The bytes a load of `base` plus each byte of `index`, wrapped by `wrap`, reads from
    /// [`Memory::data`]; None where it may read a byte outside it.
    pub fn read(&self, base: u32, wrap: u32, index: Set) -> Option<Set> {
        let mut acc = crate::ZERO;
        for y in members(index) {
            acc = or(acc, *self.data.get(&((base + y) & wrap))?);
        }
        Some(acc)
    }
}

/// A program: its graph, roles, forms, opcodes and memory oracle, and whether it may set
/// decimal mode.
pub struct Code<'a> {
    pub graph: Graph,
    pub roles: Vec<Role>,
    pub forms: Vec<Form>,
    pub ops: Vec<Op<'a>>,
    pub memory: Memory,
    pub decimal: bool,
}

impl Code<'_> {
    /// The decimal flag's values where nothing is known of it.
    pub fn unknown_d(&self) -> u8 {
        if self.decimal {
            crate::state::BOTH
        } else {
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::one;

    #[test]
    fn modes_and_memory() {
        assert_eq!(Mode::named("zpy").indexed(), Some(2));
        assert!(Mode::named("zpx").zp() && !Mode::named("absx").zp());
        assert!(Mode::named("abs").direct() && Mode::named("indy") == Mode::Other);
        let mut m = Memory {
            volatile: vec![(0xD000, 0xD400)],
            ..Default::default()
        };
        m.data.insert(0x10, one(1));
        m.data.insert(0x11, one(2));
        assert!(m.held(0x80) && !m.held(0x1FF) && !m.held(0xD012));
        assert_eq!(
            m.read(0x10, 0xFF, or(one(0), one(1))),
            Some(or(one(1), one(2)))
        );
        assert_eq!(m.read(0x10, 0xFF, one(2)), None);
    }
}
