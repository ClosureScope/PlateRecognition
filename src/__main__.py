"""Explicit data, training, evaluation and inference commands for the recognition package."""

import sys

from plate_recognition.paths import PROJECT, select_configuration


def main():
    import os

    # Global root flags work before or after the command; relative CLI arguments
    # consistently refer to the submitted project, independent of caller cwd.
    for flag in ("--paths",):
        for index, argument in enumerate(sys.argv[1:], 1):
            if argument == flag:
                if index + 1 == len(sys.argv):
                    raise SystemExit(f"{flag} requires a path")
                select_configuration(sys.argv[index + 1])
                del sys.argv[index : index + 2]
                break
            if argument.startswith(flag + "="):
                select_configuration(argument.split("=", 1)[1])
                del sys.argv[index]
                break
    os.chdir(PROJECT)
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(
            "Usage: plate-recognition [--paths CONFIG] "
            "data|workflow|yolo|color|evaluate|predict|gui [options]"
        )
        print(
            "workflow: prepare/check/run Color or SVTR; yolo: check/train YOLO; evaluate: VAL/TEST"
        )
        return 0
    command = sys.argv.pop(1)
    if command == "gui":
        from plate_recognition.gui.app import launch

        return launch()
    if command == "data":
        from plate_recognition.data_cli import main as run
    elif command == "workflow":
        from plate_recognition.training.workflow.cli import main as run
    elif command == "color":
        from plate_recognition.evaluation.color import main as run
    elif command == "yolo":
        from plate_recognition.training.detector.runner import main as run
    elif command == "predict":
        from plate_recognition.predict import main as run
    elif command == "evaluate":
        from plate_recognition.evaluation.runner import main as run

        sys.argv.insert(1, command)
    else:
        raise SystemExit(f"Unknown command: {command}")
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
