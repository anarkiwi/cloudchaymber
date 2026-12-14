#!/bin/sh
set -e
black --check cloudchaymber tests tools
pylint cloudchaymber tests tools
python tools/gen_pcode.py --check --out crates/cloudchaymber-pcode/src/templates_gen.rs
python tools/gen_sem.py --check --out crates/cloudchaymber-sem/src/names_gen.rs
pytest tests --pysayme --pysayme-behaviour --timeout=0 -k pysayme -p no:xdist -q
pytest tests -n auto -q --cov=cloudchaymber --cov-fail-under=85
