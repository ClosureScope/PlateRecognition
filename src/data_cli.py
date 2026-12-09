"""Pass every configured raw input and owned output to the unchanged frozen builder."""

import argparse
import subprocess
import sys

from plate_recognition.paths import (
    ARTIFACTS,
    PROJECT,
    dataset_roots,
    location,
    split_directory,
    workspace,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["paths", "prepare", "verify"])
    args = parser.parse_args()
    if args.action == "paths":
        import json

        print(
            json.dumps(
                {
                    "workspace": str(workspace()),
                    "split": str(split_directory()),
                    "datasets": {k: str(v) for k, v in dataset_roots().items()},
                    "locations": {k: str(location(k)) for k in ARTIFACTS},
                },
                indent=2,
            )
        )
        return
    command = [sys.executable, str(PROJECT / "scripts/data/frozen_split.py")]
    if args.action == "verify":
        command.append("--verify-only")
    for name, root in dataset_roots().items():
        command += ["--" + name, str(root)]
    command += [
        "--split-dir",
        str(split_directory()),
        "--filter-dir",
        str(location("audit")),
        "--reference-output",
        str(location("audit") / "reproduced-reference.json"),
        "--verification-output",
        str(location("audit") / "verification.json"),
    ]
    subprocess.run(command, cwd=PROJECT, check=True)
