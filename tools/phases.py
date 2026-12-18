"""Time where each tune's recursive descent goes: the unreachable-side proof, table
resolution (``vsa.resolve``) and the rest.

``phases.py BENCH.jsonl [-k K] [-j J] --out OUT.jsonl`` takes the ``K`` slowest tunes of a
dejennings ``tools/bench.py`` run and writes one JSON line per tune (needs dejennings and
jennings-handler)."""

import argparse
import functools
import json
import multiprocessing
import time
from pathlib import Path

from tqdm import tqdm


def _timed(mod, name, acc, key):
    fn = getattr(mod, name)

    @functools.wraps(fn)
    def wrapped(*a, **kw):
        t = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            acc[key] = acc.get(key, 0.0) + time.perf_counter() - t

    setattr(mod, name, wrapped)


def one(path):
    """``{path, s, unreachable, resolve, ranges}`` seconds of one tune's descent."""
    # pylint: disable=import-outside-toplevel,import-error
    import dejennings
    import jennings_handler

    from cloudchaymber import frontier, ranges
    from cloudchaymber.vsa import resolve

    acc = {}
    _timed(frontier, "_ranges_proof", acc, "unreachable")
    _timed(ranges, "solved", acc, "ranges")
    _timed(resolve.Tables, "_run", acc, "resolve")
    img = jennings_handler.load(path)
    t = time.perf_counter()
    dejennings.descend(img)
    return {
        "path": path,
        "s": round(time.perf_counter() - t, 3),
        **{k: round(v, 3) for k, v in acc.items()},
    }


def main(argv=None):
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench")
    ap.add_argument("-k", type=int, default=40)
    ap.add_argument("-j", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    recs = [json.loads(x) for x in Path(args.bench).read_text(encoding="utf-8").splitlines()]
    paths = [r["path"] for r in sorted((r for r in recs if "s" in r), key=lambda r: -r["s"])]
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(args.j, maxtasksperchild=1) as pool, open(args.out, "w", encoding="utf-8") as f:
        for rec in tqdm(pool.imap_unordered(one, paths[: args.k]), total=args.k, unit="tune"):
            f.write(json.dumps(rec) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
