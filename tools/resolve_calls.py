"""Record and replay the table-resolution runs (``vsa.resolve.Tables._fresh``) of descents.

``resolve_calls.py record OUT.pkl SID...`` descends each tune with dejennings (needs
jennings-handler) and keeps every run's inputs and result; ``resolve_calls.py replay OUT.pkl``
runs them again cold, times them and checks each result is the recorded one."""

import argparse
import hashlib
import pickle
import sys
import time

import numpy as np
from tqdm import tqdm

from cloudchaymber.vsa import resolve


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


def replay(path):
    """Run the pickled runs at ``path`` again; 1 where any result differs."""
    with open(path, "rb") as f:
        arrays, calls = pickle.load(f)
    bad, t = 0, time.perf_counter()
    for keys, p, split, traced, want, want_trace in tqdm(calls, unit="run", mininterval=1):
        tables = resolve.Tables.__new__(resolve.Tables)
        tables.m, tables.const, tables.written, tables.owned = (arrays[k] for k in keys)
        trace = [] if traced else None
        got = tables._fresh(p, split, trace)  # pylint: disable=protected-access
        if got != want or trace != want_trace:
            bad += 1
    print("replay %.3f s, %d runs, %d differ" % (time.perf_counter() - t, len(calls), bad))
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
    if args.cmd == "record":
        record(args.out, args.sids)
        return 0
    return replay(args.calls)


if __name__ == "__main__":
    sys.exit(main())
