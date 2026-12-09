"""The normal YOLO command must select the current recipe without extra policy flags."""

import json

from plate_recognition.training.detector.runner import PROJECT_ROOT, build_parser


def test_workflow_command_and_meaningful_module_names(monkeypatch, capsys):
    from plate_recognition.__main__ import main
    from plate_recognition.training.workflow.cli import build_parser as workflow_parser

    monkeypatch.setattr("sys.argv", ["plate-recognition", "--help"])
    assert main() == 0
    assert "data|workflow|yolo" in capsys.readouterr().out
    args = workflow_parser().parse_args(["prepare", "--task", "all"])
    assert args.recipe == PROJECT_ROOT / "configs/training.json"


def test_default_training_uses_latest_recipe_and_independent_control():
    recipe = json.loads((PROJECT_ROOT / "configs/training.json").read_text())
    detector = recipe["detector"]
    args = build_parser().parse_args(["train", "--output", "runs/recipe-fixture"])
    assert args.precision == detector["precision"] == "bf16"
    assert args.device == detector["device"] == "cuda:0"
    assert args.batch_policy == PROJECT_ROOT / detector["batch_policy"]
    assert args.effective_batch_size == detector["effective_batch_size"] == 64
    assert args.training_control == PROJECT_ROOT / recipe["training_control"]
    policy = json.loads(args.training_control.read_text())
    control = {**policy["common"], **policy["yolo"]["real"]}
    assert control["reset_es_on_lr_reduction"] is False
    assert (control["min_epochs"], control["lr_patience"], control["es_patience"]) == (20, 6, 10)
    assert args.validation_batch_size == detector["validation_batch_size"]


def test_cpu_mechanics_override_is_explicit():
    args = build_parser().parse_args(
        [
            "train",
            "--output",
            "runs/mechanics-fixture",
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--batch-policy",
            "configs/cpu-fixture.json",
            "--input-workers",
            "0",
            "--validation-batch-size",
            "1",
        ]
    )
    assert args.device == "cpu" and args.precision == "fp32"
    assert args.input_workers == 0 and args.validation_batch_size == 1
