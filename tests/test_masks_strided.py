"""Address masks (``cloudchaymber.masks``) and strided intervals (``cloudchaymber.strided``)."""

import numpy as np

from cloudchaymber import masks, strided
from cloudchaymber.strided import Strided


def test_a_mask_s_runs_hull_and_membership():
    m = masks.mask([(0x10, 0x13)], at=[0x20, 0x21, 0xFFFF])
    assert masks.runs(m) == [(0x10, 3), (0x20, 2), (0xFFFF, 1)]
    assert masks.hull(m) == (0x10, 0x10000) and masks.hull(np.zeros(16, bool)) == (0, 0)
    assert masks.runs(masks.mask([(5, 6)], closed=True)) == [(5, 2)]
    assert masks.within(0x12, [(0x10, 0x13)]) and not masks.within(0x13, [(0x10, 0x13)])
    out = masks.mask([(1, 2)])
    assert masks.mask([(3, 4)], out=out) is out and masks.runs(out) == [(1, 1), (3, 1)]


def test_a_strided_interval_holds_its_members():
    s = Strided.of([4, 12, 8, 4])
    assert (s.lo, s.hi, s.stride, s.points, s.count) == (4, 12, 4, 3, 3)
    assert s.values() == [4, 8, 12] and 8 in s and 6 not in s and 16 not in s
    one = Strided.of([7])
    assert one.stride == 0 and one.points == 1 and 7 in one and one.values() == [7]
    j = s.join(Strided.of([20]))
    assert (j.lo, j.hi, j.stride) == (4, 20, 4) and j.values() == [4, 8, 12, 20] and 16 not in j
    assert Strided.from_list(s.to_list()) == s


def test_a_strided_interval_past_its_cap_keeps_only_its_bounds():
    wide = Strided.of(range(0, 2 * strided.CAP, 1))
    assert wide.bits is None and wide.count is None and wide.values() is None
    assert 300 in wide and wide.join(Strided.of([1000])).bits is None


def test_fold_joins_each_key_s_values():
    state = strided.fold({}, [1, 1, 2, 1], [3, 9, 5, 6])
    assert state[1].values() == [3, 6, 9] and state[1].stride == 3 and state[2].values() == [5]
    strided.fold(state, [1], [0])
    assert state[1].values() == [0, 3, 6, 9] and strided.fold(state, [], []) is state


def test_meet_intersects_closed_intervals():
    assert strided.meet((0, 10), (5, 20)) == (5, 10) and strided.meet((0, 4), (5, 9)) is None
