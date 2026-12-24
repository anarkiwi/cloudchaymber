//! Value sets: a byte's 256 bits ([`B8`]) and a word's 65536 ([`Set`]), bit `v` set when the
//! value may be `v`, as `cloudchaymber.vsa` spells them in Python ints.

/// A byte's (or a flag's) value set.
pub type B8 = [u64; 4];
/// Every byte value.
pub const TOP8: B8 = [!0; 4];
/// No value.
pub const NONE8: B8 = [0; 4];
/// The words of a dense word set.
pub const WORDS: usize = 1024;
/// A dense word set.
pub type Dense = [u64; WORDS];

/// `{v}`.
#[inline]
pub fn one8(v: u32) -> B8 {
    let mut s = NONE8;
    s[(v >> 6) as usize] = 1 << (v & 63);
    s
}

#[inline]
pub fn has8(s: &B8, v: u32) -> bool {
    v < 256 && s[(v >> 6) as usize] >> (v & 63) & 1 != 0
}

#[inline]
pub fn empty8(s: &B8) -> bool {
    *s == NONE8
}

#[inline]
pub fn count8(s: &B8) -> u32 {
    s.iter().map(|w| w.count_ones()).sum()
}

#[inline]
pub fn and8(a: &B8, b: &B8) -> B8 {
    [a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3]]
}

#[inline]
pub fn or8(a: &B8, b: &B8) -> B8 {
    [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]]
}

/// The value of a one-value set.
#[inline]
pub fn single8(s: &B8) -> Option<u32> {
    (count8(s) == 1).then(|| min8(s))
}

/// The least value (`s` not empty).
#[inline]
pub fn min8(s: &B8) -> u32 {
    let k = s.iter().position(|&w| w != 0).unwrap_or(0);
    (k as u32) << 6 | s[k].trailing_zeros()
}

/// The greatest value (`s` not empty).
#[inline]
pub fn max8(s: &B8) -> u32 {
    let k = s.iter().rposition(|&w| w != 0).unwrap_or(0);
    (k as u32) << 6 | (63 - s[k].leading_zeros())
}

/// The values of `s`, ascending.
pub fn iter8(s: &B8) -> impl Iterator<Item = u32> + '_ {
    s.iter()
        .enumerate()
        .flat_map(|(k, &w)| Bits(w).map(move |b| (k as u32) << 6 | b))
}

/// `{(v + k) mod 256}`.
pub fn rot8(s: &B8, k: u32) -> B8 {
    let k = k & 0xFF;
    if k == 0 {
        return *s;
    }
    let (wk, bk) = ((k >> 6) as usize, k & 63);
    let mut out = NONE8;
    for (i, &w) in s.iter().enumerate() {
        if w == 0 {
            continue;
        }
        out[(i + wk) & 3] |= w << bk;
        if bk != 0 {
            out[(i + wk + 1) & 3] |= w >> (64 - bk);
        }
    }
    out
}

/// The set bits of a word, ascending.
struct Bits(u64);

impl Iterator for Bits {
    type Item = u32;
    #[inline]
    fn next(&mut self) -> Option<u32> {
        if self.0 == 0 {
            return None;
        }
        let b = self.0.trailing_zeros();
        self.0 &= self.0 - 1;
        Some(b)
    }
}

/// A value set over the word values: [`Set::Small`] when every value is below 256, else
/// [`Set::One`] for one value, else [`Set::Wide`]; [`Set::norm`] keeps that form.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Set {
    Small(B8),
    One(u16),
    Wide(Box<Dense>),
}

impl Default for Set {
    fn default() -> Self {
        Set::Small(NONE8)
    }
}

/// A zeroed dense set.
pub fn dense() -> Box<Dense> {
    vec![0u64; WORDS].into_boxed_slice().try_into().unwrap()
}

impl Set {
    /// `{v}`.
    pub fn one(v: u32) -> Set {
        if v < 256 {
            Set::Small(one8(v))
        } else {
            Set::One(v as u16)
        }
    }

    /// Every word value.
    pub fn top16() -> Set {
        Set::Wide(Box::new([!0; WORDS]))
    }

    /// A dense set in the canonical form.
    pub fn norm(d: Box<Dense>) -> Set {
        let Some(k) = d[4..].iter().position(|&w| w != 0).map(|k| k + 4) else {
            return Set::Small([d[0], d[1], d[2], d[3]]);
        };
        let one = d[k].is_power_of_two()
            && d[..4].iter().all(|&w| w == 0)
            && d[k + 1..].iter().all(|&w| w == 0);
        if one {
            return Set::One(((k as u32) << 6 | d[k].trailing_zeros()) as u16);
        }
        Set::Wide(d)
    }

    pub fn is_empty(&self) -> bool {
        matches!(self, Set::Small(s) if empty8(s))
    }

    /// The value of a one-value set.
    pub fn single(&self) -> Option<u32> {
        match self {
            Set::Small(s) => single8(s),
            Set::One(v) => Some(*v as u32),
            Set::Wide(_) => None,
        }
    }

    pub fn count(&self) -> u32 {
        match self {
            Set::Small(s) => count8(s),
            Set::One(_) => 1,
            Set::Wide(d) => d.iter().map(|w| w.count_ones()).sum(),
        }
    }

    pub fn has(&self, v: u32) -> bool {
        match self {
            Set::Small(s) => has8(s, v),
            Set::One(x) => *x as u32 == v,
            Set::Wide(d) => v < 0x10000 && d[(v >> 6) as usize] >> (v & 63) & 1 != 0,
        }
    }

    /// The least value (`self` not empty).
    pub fn min(&self) -> u32 {
        match self {
            Set::Small(s) => min8(s),
            Set::One(v) => *v as u32,
            Set::Wide(d) => {
                let k = d.iter().position(|&w| w != 0).unwrap();
                (k as u32) << 6 | d[k].trailing_zeros()
            }
        }
    }

    /// The greatest value (`self` not empty).
    pub fn max(&self) -> u32 {
        match self {
            Set::Small(s) => max8(s),
            Set::One(v) => *v as u32,
            Set::Wide(d) => {
                let k = d.iter().rposition(|&w| w != 0).unwrap();
                (k as u32) << 6 | (63 - d[k].leading_zeros())
            }
        }
    }

    /// The byte set of a set whose values are all below 256.
    pub fn small(&self) -> Option<B8> {
        match self {
            Set::Small(s) => Some(*s),
            _ => None,
        }
    }

    pub fn is_top16(&self) -> bool {
        matches!(self, Set::Wide(d) if d.iter().all(|&w| w == !0))
    }

    /// The set as a dense set.
    pub fn to_dense(&self) -> Box<Dense> {
        match self {
            Set::Wide(d) => d.clone(),
            _ => {
                let mut d = dense();
                self.or_into(&mut d);
                d
            }
        }
    }

    /// `d |= self`.
    pub fn or_into(&self, d: &mut Dense) {
        match self {
            Set::Small(s) => {
                for k in 0..4 {
                    d[k] |= s[k];
                }
            }
            Set::One(v) => d[(*v >> 6) as usize] |= 1 << (*v & 63),
            Set::Wide(w) => {
                for (a, b) in d.iter_mut().zip(w.iter()) {
                    *a |= b;
                }
            }
        }
    }

    /// The values of both.
    pub fn and(&self, o: &Set) -> Set {
        match (self, o) {
            (Set::Small(a), _) if o.small().is_none() => match o {
                Set::Wide(d) => Set::Small(and8(a, &[d[0], d[1], d[2], d[3]])),
                _ => Set::default(),
            },
            (Set::Small(a), Set::Small(b)) => Set::Small(and8(a, b)),
            (Set::One(v), _) if o.has(*v as u32) => Set::One(*v),
            (Set::One(_), _) => Set::default(),
            (_, Set::Wide(b)) => {
                let mut d = self.to_dense();
                for (x, y) in d.iter_mut().zip(b.iter()) {
                    *x &= y;
                }
                Set::norm(d)
            }
            _ => o.and(self),
        }
    }

    /// The values not in `o`.
    pub fn minus(&self, o: &Set) -> Set {
        if self == o {
            return Set::default();
        }
        if let Some(v) = self.single() {
            return if o.has(v) {
                Set::default()
            } else {
                self.clone()
            };
        }
        let (mut d, b) = (self.to_dense(), o.to_dense());
        for (x, y) in d.iter_mut().zip(b.iter()) {
            *x &= !y;
        }
        Set::norm(d)
    }

    pub fn or(&self, o: &Set) -> Set {
        if self == o || o.is_empty() {
            return self.clone();
        }
        match (self, o) {
            (Set::Small(a), Set::Small(b)) => Set::Small(or8(a, b)),
            _ => {
                let mut d = self.to_dense();
                o.or_into(&mut d);
                Set::norm(d)
            }
        }
    }

    pub fn intersects(&self, o: &Set) -> bool {
        match (self, o) {
            (Set::Small(a), Set::Small(b)) => !empty8(&and8(a, b)),
            (Set::One(v), x) | (x, Set::One(v)) => x.has(*v as u32),
            (Set::Wide(a), Set::Wide(b)) => a.iter().zip(b.iter()).any(|(x, y)| x & y != 0),
            (Set::Small(a), Set::Wide(b)) | (Set::Wide(b), Set::Small(a)) => {
                (0..4).any(|k| a[k] & b[k] != 0)
            }
        }
    }

    /// The values, ascending.
    pub fn iter(&self) -> Box<dyn Iterator<Item = u32> + '_> {
        match self {
            Set::Small(s) => Box::new(iter8(s)),
            Set::One(v) => Box::new(std::iter::once(*v as u32)),
            Set::Wide(d) => Box::new(
                d.iter()
                    .enumerate()
                    .filter(|(_, &w)| w != 0)
                    .flat_map(|(k, &w)| Bits(w).map(move |b| (k as u32) << 6 | b)),
            ),
        }
    }

    /// The values in a vector, ascending.
    pub fn values(&self) -> Vec<u32> {
        self.iter().collect()
    }

    /// Little-endian bytes of the Python int, without high zero bytes.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut out: Vec<u8> = match self {
            Set::Small(s) => s.iter().flat_map(|w| w.to_le_bytes()).collect(),
            Set::One(v) => {
                let mut b = vec![0u8; (*v as usize >> 3) + 1];
                b[*v as usize >> 3] = 1 << (*v & 7);
                b
            }
            Set::Wide(d) => d.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }
}

/// Little-endian bytes of a dense set as a Python int, without high zero bytes.
pub fn dense_bytes(d: &Dense) -> Vec<u8> {
    let n = d.iter().rposition(|&w| w != 0).map_or(0, |k| k + 1);
    let mut out: Vec<u8> = d[..n].iter().flat_map(|w| w.to_le_bytes()).collect();
    while out.last() == Some(&0) {
        out.pop();
    }
    out
}

/// Adds the values of `s` rotated by `k` (mod 65536) to `out`, `nz` the nonzero words of `s`.
pub fn or_rot16(out: &mut Dense, s: &Dense, nz: &[usize], k: u32) {
    let k = k & 0xFFFF;
    let (wk, bk) = ((k >> 6) as usize, k & 63);
    for &i in nz {
        let w = s[i];
        out[(i + wk) & (WORDS - 1)] |= w << bk;
        if bk != 0 {
            out[(i + wk + 1) & (WORDS - 1)] |= w >> (64 - bk);
        }
    }
}

/// `{(v + k) mod 256**width}`.
pub fn rot(s: &Set, k: u32, width: u32) -> Set {
    if width == 1 {
        return Set::Small(rot8(&s.small().expect("byte set"), k));
    }
    match s {
        Set::One(v) => Set::one((*v as u32 + k) & 0xFFFF),
        Set::Small(b) if count8(b) == 1 => Set::one((min8(b) + k) & 0xFFFF),
        _ => {
            let d = s.to_dense();
            let nz: Vec<usize> = (0..WORDS).filter(|&i| d[i] != 0).collect();
            let mut out = dense();
            or_rot16(&mut out, &d, &nz, k);
            Set::norm(out)
        }
    }
}

/// `{l | h << 8}` for `l` in `lo`, `h` in `hi`.
pub fn word(lo: &B8, hi: &B8) -> Set {
    if let Some(h) = single8(hi) {
        if h == 0 {
            return Set::Small(*lo);
        }
        if let Some(l) = single8(lo) {
            return Set::One((h << 8 | l) as u16);
        }
        if empty8(lo) {
            return Set::default();
        }
        let mut d = dense();
        d[(h as usize) * 4..(h as usize) * 4 + 4].copy_from_slice(lo);
        return Set::Wide(d);
    }
    if empty8(hi) || empty8(lo) {
        return Set::default();
    }
    let mut d = dense();
    for h in iter8(hi) {
        d[(h as usize) * 4..(h as usize) * 4 + 4].copy_from_slice(lo);
    }
    Set::Wide(d)
}

/// A bitwise operation with a constant, over the values of a set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bitwise {
    And,
    Or,
    Xor,
}

/// The value bit `k < 6` of each bit position in a word.
const LANE: [u64; 6] = [
    0xAAAA_AAAA_AAAA_AAAA,
    0xCCCC_CCCC_CCCC_CCCC,
    0xF0F0_F0F0_F0F0_F0F0,
    0xFF00_FF00_FF00_FF00,
    0xFFFF_0000_FFFF_0000,
    0xFFFF_FFFF_0000_0000,
];

/// `s` (the values below `1 << bits`) mapped through `x op v`, in place.
pub fn bitwise(s: &mut [u64], op: Bitwise, v: u32, bits: u32) {
    for k in 0..bits {
        let set = v >> k & 1 != 0;
        let act = match op {
            Bitwise::And => !set,
            Bitwise::Or | Bitwise::Xor => set,
        };
        if !act {
            continue;
        }
        if k < 6 {
            let (m, sh) = (LANE[k as usize], 1u32 << k);
            for w in s.iter_mut() {
                *w = match op {
                    Bitwise::And => (*w & !m) | ((*w & m) >> sh),
                    Bitwise::Or => (*w & m) | ((*w & !m) << sh),
                    Bitwise::Xor => ((*w & m) >> sh) | ((*w & !m) << sh),
                };
            }
            continue;
        }
        let d = 1usize << (k - 6);
        for i in 0..s.len() {
            if i & d != 0 {
                continue;
            }
            let (lo, hi) = (s[i], s[i | d]);
            match op {
                Bitwise::And => {
                    s[i] = lo | hi;
                    s[i | d] = 0;
                }
                Bitwise::Or => {
                    s[i] = 0;
                    s[i | d] = lo | hi;
                }
                Bitwise::Xor => {
                    s[i] = hi;
                    s[i | d] = lo;
                }
            }
        }
    }
}

/// `{x op y}` for `x` in `l`, `y` in `m`.
pub fn bitwise8(l: &B8, m: &B8, op: Bitwise) -> B8 {
    let (big, small) = if count8(l) < count8(m) {
        (m, l)
    } else {
        (l, m)
    };
    let mut out = NONE8;
    for v in iter8(small) {
        let mut s = *big;
        bitwise(&mut s, op, v, 8);
        out = or8(&out, &s);
        if out == TOP8 {
            break;
        }
    }
    out
}

/// The nonempty pages of a set: `(high byte, low bytes)`.
pub fn pages(s: &Set) -> Vec<(u32, B8)> {
    match s {
        Set::Small(b) if empty8(b) => vec![],
        Set::Small(b) => vec![(0, *b)],
        Set::One(v) => vec![(*v as u32 >> 8, one8(*v as u32 & 0xFF))],
        Set::Wide(d) => d
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != NONE8)
            .map(|(h, c)| (h as u32, *c))
            .collect(),
    }
}

/// `{x op y}` over word sets given by their [`pages`]: page by page, the high bytes and the
/// low bytes each combined by `op`.
pub fn bitwise16(a: &[(u32, B8)], b: &[(u32, B8)], op: Bitwise) -> Set {
    let mut d = dense();
    for (h, l) in a {
        for (g, m) in b {
            let page = match op {
                Bitwise::And => h & g,
                Bitwise::Or => h | g,
                Bitwise::Xor => h ^ g,
            } as usize;
            let cur = [
                d[4 * page],
                d[4 * page + 1],
                d[4 * page + 2],
                d[4 * page + 3],
            ];
            if cur == TOP8 {
                continue;
            }
            let got = or8(&cur, &bitwise8(l, m, op));
            d[4 * page..4 * page + 4].copy_from_slice(&got);
        }
    }
    Set::norm(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotations_wrap() {
        assert_eq!(rot8(&one8(255), 1), one8(0));
        assert_eq!(rot8(&one8(3), 70), one8(73));
        let s = Set::one(0xFFFF);
        assert_eq!(rot(&s, 1, 2), Set::one(0));
        let w = word(&TOP8, &one8(0xFF));
        let r = rot(&w, 0x100, 2);
        assert_eq!(r, Set::Small(TOP8));
        assert_eq!(r.count(), 256);
    }

    #[test]
    fn forms_and_bytes() {
        assert_eq!(Set::one(5), Set::Small(one8(5)));
        assert_eq!(Set::one(0x1234).to_le_bytes(), {
            let mut b = vec![0u8; 0x1234 / 8 + 1];
            b[0x1234 / 8] = 1 << (0x1234 % 8);
            b
        });
        let w = word(&[3, 0, 0, 0], &[6, 0, 0, 0]);
        assert_eq!(w.values(), vec![0x100, 0x101, 0x200, 0x201]);
        assert_eq!((w.min(), w.max()), (0x100, 0x201));
        assert!(w.intersects(&Set::one(0x201)));
        assert!(!w.intersects(&Set::one(5)));
        assert_eq!(Set::norm(w.to_dense()), w);
        assert!(Set::top16().is_top16());
        assert_eq!(dense_bytes(&dense()), Vec::<u8>::new());
    }

    #[test]
    fn bitwise_maps_every_value() {
        let src = [0x8000_0000_0000_0421u64, 3, 0, 1 << 63];
        let vals: Vec<u32> = iter8(&src).collect();
        for (op, f) in [
            (Bitwise::And, (|x, v| x & v) as fn(u32, u32) -> u32),
            (Bitwise::Or, |x, v| x | v),
            (Bitwise::Xor, |x, v| x ^ v),
        ] {
            for v in [0, 1, 0x41, 0x80, 0xFF, 0x3C] {
                let mut got = src;
                bitwise(&mut got, op, v, 8);
                let mut want = NONE8;
                for &x in &vals {
                    want = or8(&want, &one8(f(x, v)));
                }
                assert_eq!(got, want, "{op:?} {v:#x}");
            }
        }
        let mut d = dense();
        d[0x1234 >> 6] = 1 << (0x1234 & 63);
        bitwise(&mut d[..], Bitwise::Xor, 0xFF00, 16);
        assert_eq!(Set::norm(d), Set::one(0x1234 ^ 0xFF00));
        let a = word(&[0x3, 0, 0, 0], &[0x30, 0, 0, 0]);
        let b = word(&[0x10, 0, 0, 1], &[0x5, 0, 0, 0]);
        for op in [Bitwise::And, Bitwise::Or, Bitwise::Xor] {
            let mut want = dense();
            for x in a.iter() {
                for y in b.iter() {
                    let v = match op {
                        Bitwise::And => x & y,
                        Bitwise::Or => x | y,
                        Bitwise::Xor => x ^ y,
                    };
                    want[(v >> 6) as usize] |= 1 << (v & 63);
                }
            }
            assert_eq!(bitwise16(&pages(&a), &pages(&b), op), Set::norm(want));
        }
        assert!(pages(&Set::default()).is_empty());
    }
}
