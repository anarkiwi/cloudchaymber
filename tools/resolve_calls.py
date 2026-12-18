"""Record and replay the table-resolution runs (``vsa.resolve.Tables._fresh``) of descents.

``resolve_calls.py record OUT.pkl SID...`` descends each tune with dejennings (needs
jennings-handler) and keeps every run's inputs and result; ``resolve_calls.py replay OUT.pkl``
runs them again cold, times them and checks each result is the recorded one (``--every K``
every K-th run, ``--first N`` the first N of those, ``--reference`` through the Python
reference ``Tables._fresh_py``), counting the runs the native run left to the reference;
``resolve_calls.py fuzz N`` compares the native and reference runs of ``N`` random paths
(:func:`random_run`)."""

import argparse
import hashlib
import pickle
import sys
import time

import numpy as np
from tqdm import tqdm

from cloudchaymber.flow.graph import successors
from cloudchaymber.vsa import EXEC, resolve, template


def _key(a):
    return hashlib.blake2b(np.ascontiguousarray(a).tobytes(), digest_size=16).digest()


def record(out, sids):
    """Descend ``sids`` and pickle their runs to ``out``."""
    import dejennings  # pylint: disable=import-outside-toplevel,import-error
    import jennings_handler  # pylint: disable=import-outside-toplevel,import-error

    arrays, calls = {}, []
    fresh = resolve.Tables._fresh  # pylint: disable=protected-access

    def logged(self, path, split=None, trace=None):
        keys = []
        for a in (self.m, self.const, self.written, self.owned):
            k = _key(a)
            arrays.setdefault(k, np.array(a))
            keys.append(k)
        mine = None if trace is None else []
        got = fresh(self, path, split, mine)
        calls.append((tuple(keys), list(path), dict(split or {}), mine is not None, got, mine))
        if trace is not None:
            trace.extend(mine)
        return got

    resolve.Tables._fresh = logged  # pylint: disable=protected-access
    for sid in tqdm(sids, unit="tune"):
        resolve._RUNS.clear()  # pylint: disable=protected-access
        dejennings.descend(jennings_handler.load(sid))
    with open(out, "wb") as f:
        pickle.dump((arrays, calls), f)
    print("%d runs, %d arrays" % (len(calls), len(arrays)))


def replay(path, every=1, first=None, reference=False):
    """Run the pickled runs at ``path`` again; 1 where any result differs."""
    with open(path, "rb") as f:
        arrays, calls = pickle.load(f)
    calls = calls[::every][:first]
    fresh_py = resolve.Tables._fresh_py  # pylint: disable=protected-access
    fallbacks = []

    def counted(self, *args):
        fallbacks.append(1)
        return fresh_py(self, *args)

    resolve.Tables._fresh_py = counted  # pylint: disable=protected-access
    bad, t = 0, time.perf_counter()
    try:
        for keys, p, split, traced, want, want_trace in tqdm(calls, unit="run", mininterval=1):
            tables = resolve.Tables.__new__(resolve.Tables)
            tables.m, tables.const, tables.written, tables.owned = (arrays[k] for k in keys)
            trace = [] if traced else None
            run = tables._fresh_py if reference else tables._fresh
            got = run(p, split, trace)
            if got != want or trace != want_trace:
                bad += 1
    finally:
        resolve.Tables._fresh_py = fresh_py  # pylint: disable=protected-access
    n = len(fallbacks) - (len(calls) if reference else 0)
    print(
        "replay %.3f s, %d runs, %d differ, %d by the reference"
        % (time.perf_counter() - t, len(calls), bad, n)
    )
    return 1 if bad else 0


def random_run(rng, length=16):
    """``(tables, path, split, traced)``: random memory with random constant, written and
    owned bytes, a path of at most ``length`` instructions along their static flow (``JSR``
    to its callee) from a random start to an exit or the length, a split at up to one of its
    indexed loads, and whether to trace."""
    t = resolve.Tables.__new__(resolve.Tables)
    t.m = rng.integers(0, 0x100, 0x10000, dtype=np.uint8)
    t.const = rng.random(0x10000) < 0.7
    t.const[0x100:0x200] = False
    t.written, t.owned = rng.random(0x10000) < 0.1, rng.random(0x10000) < 0.3
    pc, path = int(rng.integers(0x10000)), []
    for _ in range(length):
        flow, _, callee = successors(t.m, pc)
        if template(int(t.m[pc])).ctrl[0] == "jsr":
            flow = [(EXEC, callee)]
        if not flow:
            path.append((pc, None))
            break
        kind, nxt = flow[int(rng.integers(len(flow)))]
        path.append((pc, kind))
        pc = nxt
    path[-1] = (path[-1][0], None)
    loads = [
        i
        for i, (a, _) in enumerate(path)
        if int(t.m[a]) in resolve._LOADS  # pylint: disable=protected-access
        and resolve._MODE[int(t.m[a])] in resolve._INDEX  # pylint: disable=protected-access
    ]
    split = {}
    if loads and rng.random() < 0.7:
        split[loads[int(rng.integers(len(loads)))]] = int(rng.integers(0x10000))
    return t, path, split, bool(rng.random() < 0.5)


def compare(tables, path, split, traced):
    """``(native, reference)`` ``(result, trace)`` of one run, the native one None where it
    left the run to the reference."""
    got = tables._native(path, split, traced)  # pylint: disable=protected-access
    trace = [] if traced else None
    return got, (tables._fresh_py(path, split, trace), trace)  # pylint: disable=protected-access


def fuzz(n, seed=0):
    """Compare ``n`` random runs (:func:`random_run`); 1 where any differs."""
    bad = left = 0
    for k in tqdm(range(n), unit="run", mininterval=1):
        got, want = compare(*random_run(np.random.default_rng((seed, k))))
        left += got is None
        bad += got is not None and got != want
    print("fuzz %d runs, %d differ, %d by the reference" % (n, bad, left))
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
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--first", type=int)
    p.add_argument("--reference", action="store_true")
    z = sub.add_parser("fuzz")
    z.add_argument("n", type=int)
    z.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.cmd == "record":
        record(args.out, args.sids)
        return 0
    if args.cmd == "fuzz":
        return fuzz(args.n, args.seed)
    return replay(args.calls, args.every, args.first, args.reference)


if __name__ == "__main__":
    sys.exit(main())
