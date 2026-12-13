"""cloudchaymber-sem (``crates/cloudchaymber-sem``) against
:mod:`cloudchaymber.flow.semantics`: two readings of the same P-Code templates, one in Rust and
one in Python, agree on every opcode."""

import pytest

from cloudchaymber import _native
from cloudchaymber.flow import semantics


def _sem(op):
    return _native.sem(op)


@pytest.mark.parametrize("op", range(256))
def test_dependences_and_roles_agree(op):
    got = _sem(op)
    outs, addrs = semantics.deps(op)
    assert got["deps"] == outs
    assert [tuple(a) for a in got["addrs"]] == [tuple(a) for a in addrs]
    assert got["trees"] == semantics._compile(op)[2]  # pylint: disable=protected-access
    role = semantics.role(op)._asdict()
    role["ctrl"] = role["ctrl"][0]
    assert got["role"] == role


def test_bit_rules_name_their_gate():
    rules = {(d, s): (rows, gate) for d, s, rows, gate in _sem(0x29)["bits"]}
    rows, gate = rules[(0, 0)]
    assert gate == 16 and rows == sum(1 << 9 * i for i in range(8))
