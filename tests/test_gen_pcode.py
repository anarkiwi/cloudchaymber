"""``tools/gen_pcode.py`` and ``tools/gen_sem.py``: each writes and checks the file ``--out``
names (``tools/gencheck.py``); the checked-in files are current and the templates
cloudchaymber is built from are ``tools/lifter.py``'s."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import gen_pcode  # noqa: E402  pylint: disable=wrong-import-position
import gen_sem  # noqa: E402  pylint: disable=wrong-import-position
import lifter  # noqa: E402  pylint: disable=wrong-import-position

from cloudchaymber import isa  # noqa: E402  pylint: disable=wrong-import-position

GENERATED = {
    gen_pcode: ROOT / "crates/cloudchaymber-pcode/src/templates_gen.rs",
    gen_sem: ROOT / "crates/cloudchaymber-sem/src/names_gen.rs",
}


@pytest.mark.parametrize("op", range(256))
def test_cloudchaymber_templates_are_the_lifters(op):
    try:
        ours = lifter.template(op)
    except NotImplementedError:
        with pytest.raises(NotImplementedError):
            isa.template(op)
        return
    assert tuple(isa.template(op)) == tuple(ours)


@pytest.mark.parametrize("tool", [gen_pcode, gen_sem])
def test_check_reports_stale_and_write_refreshes(tool, tmp_path):
    out = ["--out", str(tmp_path / "gen.rs")]
    assert tool.main(["--check", *out]) == 1
    (tmp_path / "gen.rs").write_text("stale")
    assert tool.main(["--check", *out]) == 1
    assert tool.main(out) == 0 and (tmp_path / "gen.rs").read_text() == tool.generate()
    assert tool.main(["--check", *out]) == 0


@pytest.mark.parametrize("tool", list(GENERATED))
def test_the_checked_in_files_are_current(tool):
    assert tool.main(["--check", "--out", str(GENERATED[tool])]) == 0


@pytest.mark.parametrize("tool", [gen_pcode, gen_sem])
def test_out_is_required(tool):
    with pytest.raises(SystemExit):
        tool.main(["--check"])
