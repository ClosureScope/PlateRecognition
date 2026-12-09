#!/usr/bin/env python3
"""Supply configured generated paths to the unchanged split build/verify CLI."""

import argparse
import sys

from plate_recognition.paths import dataset_roots, location, select_configuration, split_directory
from plate_recognition.training.data import split_raw as kernel


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--paths")
    args, forwarded = parser.parse_known_args()
    if args.paths:
        select_configuration(args.paths)
    action = forwarded.pop(0) if forwarded and forwarded[0] in ("build", "verify") else "build"
    flags = {arg.split("=", 1)[0] for arg in forwarded}
    defaults = []
    if action == "build":
        for flag, path in (("--filter-dir", location("audit")), ("--output", split_directory())):
            if flag not in flags:
                defaults.extend([flag, str(path)])
    else:
        if "--split-dir" not in flags:
            defaults.extend(["--split-dir", str(split_directory())])
        if not flags & {"--ccpd", "--ccpd-green", "--crpd"}:
            for name, root in dataset_roots().items():
                defaults.extend(["--" + name, str(root)])
    original = sys.argv
    try:
        sys.argv = [original[0], action, *defaults, *forwarded]
        kernel.main()
    finally:
        sys.argv = original


if __name__ == "__main__":
    main()
