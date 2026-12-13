#!/bin/sh
set -e
black --check cloudchaymber tests
pylint cloudchaymber tests
pytest tests --pysayme --pysayme-behaviour --timeout=0 -k pysayme -p no:xdist -q
pytest tests -n auto -q --cov=cloudchaymber --cov-fail-under=85
