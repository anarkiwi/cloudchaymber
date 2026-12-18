"""Record and replay the range analyses (``ranges.solved``) of descents.

``ranges_calls.py record OUT.pkl SID...`` descends each tune with dejennings (needs
jennings-handler) and keeps each analysis' code with its whole fixpoint, ``IN`` per node;
``ranges_calls.py replay OUT.pkl`` solves them again cold, timed, and checks each result."""

import argparse
import pickle
import sys
import time

from tqdm import tqdm

from cloudchaymber import ranges


def _cold():
    """Clear the caches one analysis fills."""
    # pylint: disable=protected-access
    for cached in (ranges._image, ranges._related):
        cached.cache_clear()  # pylint: disable=no-member
    for name in ("_IMAGES", "_MEMOS", "_GRAPHS"):
        getattr(ranges, name).clear()


def record(out, sids):
    """Descend ``sids`` and pickle their analyses to ``out``."""
    import dejennings  # pylint: disable=import-outside-toplevel,import-error
    import jennings_handler  # pylint: disable=import-outside-toplevel,import-error

    calls = []
    solved = ranges.solved

    def logged(code, orphans=True, stop=None):
        whole = solved(code, orphans)
        calls.append((pickle.dumps(code), orphans, whole.IN))
        return solved(code, orphans, stop) if stop is not None else whole

    ranges.solved = logged
    for sid in tqdm(sids, unit="tune"):
        dejennings.descend(jennings_handler.load(sid))
    with open(out, "wb") as f:
        pickle.dump(calls, f)
    print("%d analyses" % len(calls))


def replay(path):
    """Solve the pickled analyses at ``path`` again, cold; 1 where any result differs."""
    with open(path, "rb") as f:
        calls = pickle.load(f)
    bad, t = 0, time.perf_counter()
    for code, orphans, want in tqdm(calls, unit="solve", mininterval=1):
        _cold()
        if ranges.analyse(pickle.loads(code), orphans) != want:
            bad += 1
    print("replay %.3f s, %d analyses, %d differ" % (time.perf_counter() - t, len(calls), bad))
    return 1 if bad else 0


def main(argv=None):
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("out")
    r.add_argument("sids", nargs="+")
    p = sub.add_parser("replay")
    p.add_argument("calls")
    args = ap.parse_args(argv)
    sys.setrecursionlimit(100_000)
    if args.cmd == "record":
        record(args.out, args.sids)
        return 0
    return replay(args.calls)


if __name__ == "__main__":
    sys.exit(main())
