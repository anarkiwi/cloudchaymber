"""cloudchaymber: 6502/6510 instruction semantics and value flow.

The P-Code of every opcode (:mod:`cloudchaymber.isa`), its roles, dependences and bit rules
(:mod:`cloudchaymber.flow.semantics`), a dataflow framework over a program's control flow
(:mod:`cloudchaymber.flow`), the value flow that bounds indexes (:mod:`cloudchaymber.ranges`)
and exact value-set steps (:mod:`cloudchaymber.vsa`). See ``docs/``.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("cloudchaymber")
except PackageNotFoundError:  # pragma: no cover - source tree without metadata
    __version__ = "0.0.0"
