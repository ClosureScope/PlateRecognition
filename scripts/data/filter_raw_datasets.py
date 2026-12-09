#!/usr/bin/env python3
"""Supply configured path defaults to the unchanged filtering CLI."""

import argparse
import sys

from plate_recognition.paths import dataset_roots, location, select_configuration
from plate_recognition.training.data import raw_scope as kernel


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--paths")
    args, forwarded = parser.parse_known_args()
    if args.paths:
        select_configuration(args.paths)
    flags = {arg.split("=", 1)[0] for arg in forwarded}
    defaults = []
    if not flags & {"--ccpd", "--ccpd-green", "--crpd"}:
        for name, root in dataset_roots().items():
            defaults.extend(["--" + name, str(root)])
    if "--output" not in flags:
        defaults.extend(["--output", str(location("audit"))])
    original = sys.argv
    try:
        sys.argv = [original[0], *defaults, *forwarded]
        kernel.main()
    finally:
        sys.argv = original


if __name__ == "__main__":
    main()
