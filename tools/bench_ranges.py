"""Time :func:`cloudchaymber.ranges.index_ranges` on recorded inputs and check its results.

``python tools/bench_ranges.py FILE...``: each file a pickle of ``(code, IN, ranges)``. Each runs
with the semantic tables warm and the ranges caches cold, as within one lift; prints its CPU
seconds, the images it computed and whether its result is the recorded one.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time

from tqdm import tqdm

from cloudchaymber import ranges
from cloudchaymber.flow import semantics


def _cold():
    """Clear the caches one analysis fills."""
    # pylint: disable-next=protected-access
    for cached in (ranges._image, ranges._related, semantics._image):
        cached.cache_clear()  # pylint: disable=no-member
    for name in ("_IMAGES", "_OUTS", "_MEMOS", "_GRAPHS"):
        getattr(ranges, name, {}).clear()


def _misses():
    """The images computed so far."""
    # pylint: disable-next=protected-access,no-member,no-value-for-parameter
    return semantics._image.cache_info().misses


def bench(paths):
    """``[(path, seconds, images, same)]`` of each recorded call in ``paths``."""
    calls = []
    for path in paths:
        with open(path, "rb") as fh:
            calls.append((path, *pickle.load(fh)))
    for _, code, given, _ in calls:
        ranges.index_ranges(code, given)
    _cold()
    out = []
    for path, code, given, want in tqdm(calls, unit="call", file=sys.stderr):
        before = _misses()
        start = time.process_time()
        got = ranges.index_ranges(code, given)
        seconds = time.process_time() - start
        images = _misses() - before
        out.append((path, seconds, images, got == want))
    return out


def main(argv=None):
    """Print each call's timing; 1 where a result differs from the recorded one."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="pickles of (code, IN, ranges)")
    args = ap.parse_args(argv)
    sys.setrecursionlimit(100_000)
    rows = bench(args.files)
    for path, seconds, images, same in rows:
        print("%-40s %7.3fs %6d images %s" % (path, seconds, images, "same" if same else "DIFFERS"))
    print("total %.3fs" % sum(r[1] for r in rows))
    return 0 if all(r[3] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
