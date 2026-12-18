"""Summarise a ``py-spy record --native -f raw`` profile: the hottest frames of a native module.

``native_profile.py PROFILE [--match TEXT] [--top N]``: per frame the share of the samples
whose stack holds ``TEXT`` it runs itself (self) and runs under (incl)."""

import argparse
import collections
import re
import sys


def summary(path, match, top):
    """``(total, self, incl)`` sample counts of the stacks at ``path`` holding ``match``."""
    own, incl, total = collections.Counter(), collections.Counter(), 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            stack, _, n = line.rstrip().rpartition(" ")
            if match not in stack:
                continue
            frames = [re.sub(r" \(.*", "", x) for x in stack.split(";")]
            total += int(n)
            own[frames[-1]] += int(n)
            for x in set(frames):
                incl[x] += int(n)
    return total, own.most_common(top), incl.most_common(top)


def main(argv=None):
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile")
    ap.add_argument("--match", default="cloudchaymber_ranges")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args(argv)
    total, own, incl = summary(args.profile, args.match, args.top)
    print("samples", total)
    for kind, rows in (("self", own), ("incl", incl)):
        for name, n in rows:
            print("%s %5.1f%% %s" % (kind, 100 * n / max(total, 1), name[:140]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
