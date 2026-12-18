"""Record, replay and stop the range analyses (``ranges.solved``) of descents.

``record OUT.pkl SID...`` keeps each analysis' code and whole fixpoint (needs jennings-handler);
``replay OUT.pkl`` solves them again cold and checks each; ``stops OUT.pkl`` checks a ``stop``
ends the native and Python analyses alike. ``--help`` of each for its options."""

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

    def logged(code, orphans=True, stop=None, native=True):
        whole = solved(code, orphans, native=native)
        calls.append((pickle.dumps(code), orphans, whole.IN))
        return solved(code, orphans, stop, native) if stop is not None else whole

    ranges.solved = logged
    for sid in tqdm(sids, unit="tune"):
        dejennings.descend(jennings_handler.load(sid))
    with open(out, "wb") as f:
        pickle.dump(calls, f)
    print("%d analyses" % len(calls))


def _picked(calls, only):
    """``[(index, call)]`` of ``calls`` whose index ``only`` (``"0,3,5-9"``) names, all for
    None."""
    if not only:
        return list(enumerate(calls))
    keep = set()
    for part in only.split(","):
        lo, _, hi = part.partition("-")
        keep.update(range(int(lo), int(hi or lo) + 1))
    return [(i, c) for i, c in enumerate(calls) if i in keep]


def _load(path, only):
    with open(path, "rb") as f:
        return _picked(pickle.load(f), only)


def replay(path, only=None, native=True, slowest=0):
    """Solve the pickled analyses at ``path`` (those ``only`` names) again, cold; 1 where any
    result differs."""
    calls = _load(path, only)
    bad, took, t = [], [], time.perf_counter()
    for i, (code, orphans, want) in tqdm(calls, unit="solve", mininterval=1):
        _cold()
        t0 = time.perf_counter()
        if ranges.analyse(pickle.loads(code), orphans, native=native) != want:
            bad.append(i)
        took.append((time.perf_counter() - t0, i))
    engine = "native" if native else "python"
    print(
        "replay %s %.3f s, %d analyses, %d differ"
        % (engine, time.perf_counter() - t, len(calls), len(bad))
    )
    if bad:
        print("differ: %s" % ",".join(map(str, bad)))
    for dt, i in sorted(took, reverse=True)[:slowest]:
        print("  %4d %.3f s" % (i, dt))
    return 1 if bad else 0


def _until(watched, after):
    """``(nodes, until, log)``: a stop over ``watched`` true at its ``after``-th call, ``log``
    each call's node and state."""
    log = []

    def until(n, s):
        log.append((n, s))
        return len(log) >= after

    return frozenset(watched), until, log


def stops(path, only=None, every=7, after=(1, 5, 40)):
    """Stop each pickled analysis at ``path`` (those ``only`` names) at the ``after``-th join at
    every ``every``-th branch, by both engines; 1 where their partial states or ``until``
    calls differ."""
    calls = _load(path, only)
    bad, runs = 0, 0
    for i, (code, orphans, _) in tqdm(calls, unit="solve", mininterval=1):
        code = pickle.loads(code)
        g = code.graph
        branches = [n for n in g.nodes if any(m == "rel" for _, m, _ in g.forms.get(n, ()))]
        for k in after:
            got = []
            for native in (True, False):
                _cold()
                nodes, until, log = _until(branches[::every], k)
                IN = ranges.analyse(code, orphans, (nodes, until), native)
                got.append((IN, log))
            runs += 1
            if got[0] != got[1]:
                bad += 1
                print("analysis %d stopped at its %d-th call differs" % (i, k))
    print("stops: %d runs, %d differ" % (runs, bad))
    return 1 if bad else 0


def _parser():
    """The command line's parser: a subcommand per check, each over a calls pickle."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("out")
    r.add_argument("sids", nargs="+")
    for cmd in ("replay", "stops"):
        p = sub.add_parser(cmd)
        p.add_argument("calls")
        p.add_argument("--only", help="the analyses to take, e.g. 0,3,5-9")
    sub.choices["replay"].add_argument("--python", action="store_true", help="by Python")
    sub.choices["replay"].add_argument("--slowest", type=int, default=0, help="the N slowest")
    sub.choices["stops"].add_argument("--every", type=int, default=7, help="every N-th branch")
    return ap


def main(argv=None):
    """Command line."""
    args = _parser().parse_args(argv)
    sys.setrecursionlimit(100_000)
    if args.cmd == "record":
        return record(args.out, args.sids) or 0
    if args.cmd == "stops":
        return stops(args.calls, args.only, args.every)
    return replay(args.calls, args.only, not args.python, args.slowest)


if __name__ == "__main__":
    sys.exit(main())
