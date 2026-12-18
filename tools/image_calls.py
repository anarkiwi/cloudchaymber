"""Record and replay the value-set images a descent asks of ``semantics.image``.

``image_calls.py record SID OUT.pkl`` descends one tune with dejennings (needs
jennings-handler) and keeps every ``(opcode, sets)`` the range analysis images;
``image_calls.py replay OUT.pkl [--check RESULTS.pkl] [--save RESULTS.pkl]`` images them again
cold, times it, and saves or compares the results."""

import argparse
import pickle
import sys
import time

from tqdm import tqdm

from cloudchaymber.flow import semantics as S


def record(sid, out):
    """Descend ``sid`` and pickle the images asked to ``out``."""
    import dejennings  # pylint: disable=import-outside-toplevel,import-error
    import jennings_handler  # pylint: disable=import-outside-toplevel,import-error

    calls = []
    inner = S._image  # pylint: disable=protected-access

    def logged(op, sets):
        calls.append((op, sets))
        return inner(op, sets)

    S._image = logged  # pylint: disable=protected-access
    img = jennings_handler.load(sid)
    t = time.perf_counter()
    dejennings.descend(img)
    print("descend %.3f s, %d images" % (time.perf_counter() - t, len(calls)))
    with open(out, "wb") as f:
        pickle.dump(calls, f)


def replay(path, check=None, save=None):
    """Image the calls pickled at ``path`` again; compare with or save the results."""
    with open(path, "rb") as f:
        calls = pickle.load(f)
    t = time.perf_counter()
    got = [S.image(op, sets) for op, sets in tqdm(calls, unit="image", mininterval=1)]
    print("replay %.3f s, %d images" % (time.perf_counter() - t, len(calls)))
    if save:
        with open(save, "wb") as f:
            pickle.dump(got, f)
    if check:
        with open(check, "rb") as f:
            want = pickle.load(f)
        bad = sum(a != b for a, b in zip(got, want))
        print("differ", bad)
        return 1 if bad else 0
    return 0


def main(argv=None):
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("sid")
    r.add_argument("out")
    p = sub.add_parser("replay")
    p.add_argument("calls")
    p.add_argument("--check")
    p.add_argument("--save")
    args = ap.parse_args(argv)
    if args.cmd == "record":
        record(args.sid, args.out)
        return 0
    return replay(args.calls, args.check, args.save)


if __name__ == "__main__":
    sys.exit(main())
