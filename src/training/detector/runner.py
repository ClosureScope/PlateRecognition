"""Explicit long-edge960 YOLO11 training; no additional framework image resizing."""

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import uuid
from pathlib import Path

import torch

from plate_recognition.detection.resolution import RESIZED_PROFILE
from plate_recognition.detection.yolo11 import ULTRALYTICS_VERSION, load_library
from plate_recognition.paths import PROJECT as PROJECT_ROOT
from plate_recognition.training.curves import plot_saved
from plate_recognition.training.detector.framework.runner import (
    initialization,
    no_plot_font_preflight,
    plot,
    resolve_device,
)
from plate_recognition.training.detector.native.data import (
    EpochSampler,
    NativeDataset,
    audit_release,
)
from plate_recognition.training.plate_detector.data import sha256, write_json

from .p2 import P2_ARCHITECTURE, P2_CONFIG, build_p2
from .policy import load_policy
from .resume import validate_batched_resume
from .trainer import NativeEvidence, trainer_factory


def prepare(args):
    from plate_recognition.paths import transform

    receipt = audit_release(args.selected, args.mechanics_fixture)
    datasets = {
        s: NativeDataset(args.selected, s, getattr(args, f"{s}_limit")) for s in ("train", "val")
    }
    long_edge = getattr(args, "long_edge", 960)
    for dataset in datasets.values():
        dataset.long_edge = long_edge
    pilot_ids = getattr(args, "pilot_ids", None)
    if pilot_ids:
        if args.train_limit or args.val_limit:
            raise ValueError("Pilot IDs cannot be combined with prefix limits")
        selected_ids = json.loads(Path(pilot_ids).read_text())
        if set(selected_ids) != {"train", "val"}:
            raise ValueError("Pilot must explicitly select TRAIN and VAL only")
        for split, dataset in datasets.items():
            ids = selected_ids[split]
            indexed = {r["id"]: i for i, r in enumerate(dataset.rows)}
            if not ids or len(set(ids)) != len(ids) or set(ids) - indexed.keys():
                raise ValueError("Pilot IDs must be unique members of their original split")
            indices = [indexed[i] for i in ids]
            dataset.rows = [dataset.rows[i] for i in indices]
            dataset.consumer.rows = [dataset.consumer.rows[i] for i in indices]
            dataset.im_files = [dataset.im_files[i] for i in indices]
    recipe = json.loads((PROJECT_ROOT / "configs/training.json").read_text())
    real_augmentation = recipe["classification"]["augmentation"]
    datasets["train"].real_augmentation = real_augmentation
    datasets["train"].augmentation_seed = args.seed
    datasets["train"].augmentation_epoch = 1
    sampling = (
        json.loads(args.sampling.read_text())
        if args.sampling
        else (
            json.loads((PROJECT_ROOT / recipe["detector"]["sampling"]).read_text())
            if receipt.get("version") == "final-native-detector-release-1"
            else {}
        )
    )
    sampler = EpochSampler(datasets["train"], args.seed, sampling)
    provenance = dict(
        release=receipt,
        sampling=sampling,
        sampling_summary=sampler.summary(),
        input_profile=RESIZED_PROFILE,
        detector_resolution=dict(
            long_edge=long_edge,
            interpolation=dict(downsample="INTER_AREA", upsample="INTER_LINEAR"),
            upsample=True,
            padding="bottom/right stride32",
        ),
        real_augmentation=real_augmentation,
        real_augmentation_policy="single-draw-no-checks-v2",
        records={s: d.rows for s, d in datasets.items()},
        test_pixels="NOT READ",
    )
    if pilot_ids:
        provenance["bounded_pilot_ids_sha256"] = sha256(Path(pilot_ids))
        provenance["bounded_pilot"] = "TRAIN/VAL subset; not full-validation acceptance"
    return datasets, sampling, transform(provenance)


def train(args):
    architecture = args.architecture
    policy = json.loads(args.training_control.read_text())
    optimizer = policy["optimizer"]["yolo"]
    if optimizer["type"] != "AdamW" or args.lr != optimizer["initial_lr"]:
        raise ValueError("YOLO arguments must match the configured AdamW/LR policy")
    weight_decay = optimizer["weight_decay"]
    control_settings = {**policy["common"], **policy["yolo"]["real"]}
    args.training_control = control_settings
    args.epochs = control_settings["max_epochs"]
    if (
        min(
            args.epochs,
            args.batch_size,
            args.effective_batch_size,
            args.threads,
            args.validation_batch_size,
        )
        < 1
        or args.lr <= 0
    ):
        raise ValueError("Training budget, batch sizes, threads and LR must be positive")
    datasets, sampling, provenance = prepare(args)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    os.environ["YOLO_OFFLINE"] = "true"
    uuid._node = 0x123456789ABC  # Avoid WSL interface discovery in offline mechanics runs.
    device = resolve_device(args.device)
    from plate_recognition.detection.execution import (
        configure_execution,
        require_bf16_device,
    )

    precision = getattr(args, "precision", "fp32")
    if precision == "bf16":
        require_bf16_device(device)
    execution = configure_execution(
        precision, getattr(args, "channels_last", False), getattr(args, "cudnn_benchmark", False)
    )
    torch.set_num_threads(args.threads)
    factory = load_library()
    weight, init = initialization(args.initialization)
    if init["schema"] != "generic-pretraining-weight-1":
        raise ValueError("The current detector requires official generic COCO initialization")
    args.batch_policy = load_policy(args.batch_policy, args.effective_batch_size, precision)
    args.batch_size = max(args.batch_policy["batches"].values())
    sources = list((PROJECT_ROOT / "src/training/detector/native").glob("*.py"))
    sources += list((PROJECT_ROOT / "src/training/detector").glob("*.py"))
    sources += list((PROJECT_ROOT / "src/training/detector/framework").glob("*.py"))
    sources += [
        PROJECT_ROOT / "src/paths.py",
        PROJECT_ROOT / "src/training/curves.py",
        PROJECT_ROOT / "src/training/control.py",
        PROJECT_ROOT / "src/training/data/disk_rows.py",
        PROJECT_ROOT / "src/training/data/artifacts.py",
        PROJECT_ROOT / "src/training/data/journal.py",
        PROJECT_ROOT / "src/training/plate_detector/data.py",
        PROJECT_ROOT / "src/training/plate_detector/evaluation.py",
        PROJECT_ROOT / "src/detection/geometry.py",
        *sorted((PROJECT_ROOT / "src/detection").glob("*.py")),
        PROJECT_ROOT / "src/training/augmentation.py",
        PROJECT_ROOT / "configs/training.json",
        PROJECT_ROOT / "configs/yolo-sampling.json",
    ]
    if architecture == P2_ARCHITECTURE:
        sources.append(P2_CONFIG)
    source_hashes = {str(p.relative_to(PROJECT_ROOT)): sha256(p) for p in sources}
    invariant = dict(
        data=provenance,
        initialization=init,
        sources=source_hashes,
        training_control=control_settings,
        batch_policy=args.batch_policy,
        weight_decay=weight_decay,
        architecture=architecture,
        execution=execution,
        parameters={
            k: getattr(args, k)
            for k in (
                "epochs",
                "batch_size",
                "effective_batch_size",
                "lr",
                "seed",
                "train_limit",
                "val_limit",
                "debug_random_init",
                "validation_batch_size",
            )
        },
    )
    fingerprint = hashlib.sha256(json.dumps(invariant, sort_keys=True).encode()).hexdigest()
    plan = validate_batched_resume(args, provenance, fingerprint) if args.resume else None
    if args.stop_after_epoch is not None and (
        args.stop_after_epoch < 1
        or args.stop_after_epoch > args.epochs
        or (plan and args.stop_after_epoch <= plan["completed_epochs"])
    ):
        raise ValueError(
            "Stop epoch must be an uncompleted absolute boundary within the total budget"
        )
    if plan:
        state = torch.load(plan["checkpoint"], map_location="cpu", weights_only=False)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    handler = logging.FileHandler(args.output / "console.log")
    logging.getLogger("ultralytics").addHandler(handler)
    evidence = None
    try:
        data = args.output / "data"
        data.mkdir()
        (data / "images").mkdir()
        yaml = data / "dataset.yaml"
        # Framework metadata only; custom loaders consume original source paths directly.
        yaml.write_text(
            json.dumps(
                dict(
                    path=str(data),
                    train="images",
                    val="images",
                    names={0: "plate"},
                    kpt_shape=[4, 3],
                    channels=3,
                )
            )
        )
        write_json(data / "provenance.json", provenance)
        write_json(
            args.output / "config.json",
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )
        write_json(args.output / "initialization.json", init)
        write_json(
            args.output / "environment.json",
            dict(
                torch=str(torch.__version__),
                python=sys.version,
                ultralytics_pin=ULTRALYTICS_VERSION,
                device=device,
                source_hashes=source_hashes,
                lock_hashes={
                    str(p.relative_to(PROJECT_ROOT)): sha256(p)
                    for p in (
                        PROJECT_ROOT / "uv.lock",
                        PROJECT_ROOT / "environments/cuda128/uv.lock",
                    )
                },
                native_fingerprint=fingerprint,
                global_step_definition="completed batches, not optimizer steps",
            ),
        )
        for source in sources:
            target = args.output / "source" / source.relative_to(PROJECT_ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        if plan:
            weight = args.output / "resume-input.pt"
            shutil.copyfile(plan["checkpoint"], weight)
            if sha256(weight) != plan["sha256"]:
                raise ValueError("Resume copy hash mismatch")
        torch.manual_seed(args.seed)
        model = factory(str(weight), task="pose")
        source_state = {k: v.detach().cpu().clone() for k, v in model.model.state_dict().items()}
        if plan:
            source_state = state["raw_model_state"]
        elif architecture == P2_ARCHITECTURE:
            model, architecture_receipt = build_p2(factory, model)
            write_json(args.output / "architecture-transfer.json", architecture_receipt)
        evidence = NativeEvidence(args.output, source_state, plan)
        evidence.metrics_sync_seconds = getattr(args, "metrics_sync_seconds", 0.0)
        evidence.expected_strides = (
            [4, 8, 16, 32] if architecture == P2_ARCHITECTURE else [8, 16, 32]
        )
        trainer, stop = trainer_factory(
            args.output,
            datasets,
            evidence,
            fingerprint,
            sampling,
            args.batch_policy,
            args.stop_after_epoch,
            fixture_model=model.model
            if (args.debug_random_init or architecture == P2_ARCHITECTURE) and not plan
            else None,
            control_settings=control_settings,
            validation_batch_size=args.validation_batch_size,
            input_workers=getattr(args, "input_workers", 0),
            input_prefetch=getattr(args, "input_prefetch", 2),
            channels_last=getattr(args, "channels_last", False),
            cudnn_benchmark=getattr(args, "cudnn_benchmark", False),
            precision=precision,
        )
        for name, callback in {
            "on_pretrain_routine_end": evidence.setup,
            "on_train_epoch_start": evidence.epoch_start,
            "on_train_batch_end": evidence.batch_end,
            "on_fit_epoch_end": evidence.epoch_end,
        }.items():
            model.add_callback(name, callback)
        model.add_callback("on_fit_epoch_end", stop)
        if args.stop_after_batches:

            def interrupt_probe(trainer):
                if evidence.batch >= args.stop_after_batches:
                    raise KeyboardInterrupt("Bounded batching integration probe")

            model.add_callback("on_train_batch_end", interrupt_probe)
        write_json(
            args.output / "lineage.json",
            dict(
                parent_run=str(plan["parent"]) if plan else None,
                parent_sha256=plan["sha256"] if plan else init["sha256"],
                initial_global_step=evidence.step,
                physical_batches=args.batch_policy,
                bitwise_replay=False,
                best_selection="segment-local; compare ancestor best explicitly",
            ),
        )
        write_json(args.output / "status.json", dict(state="running", test_evaluation="NOT RUN"))
        with no_plot_font_preflight():
            model.train(
                trainer=trainer,
                data=str(yaml),
                epochs=args.epochs,
                batch=args.batch_size,
                imgsz=args.imgsz,
                device=device,
                workers=0,
                amp=False,
                plots=False,
                cache=False,
                project=str(args.output),
                name="framework",
                exist_ok=False,
                seed=args.seed,
                deterministic=True,
                optimizer="AdamW",
                lr0=args.lr,
                weight_decay=weight_decay,
                nbs=args.effective_batch_size,
                multi_scale=False,
                rect=False,
                mosaic=0.0,
                mixup=0.0,
                copy_paste=0.0,
                scale=0.0,
                translate=0.0,
                fliplr=0.0,
                flipud=0.0,
                degrees=0.0,
                shear=0.0,
                perspective=0.0,
                close_mosaic=0,
                hsv_h=0.0,
                hsv_s=0.0,
                hsv_v=0.0,
                save=True,
                save_period=1,
                val=True,
                conf=0.001,
                iou=0.5,
                max_det=3000,
                resume=bool(plan),
                **({"warmup_epochs": 0.0, "patience": 0} if control_settings else {}),
            )
        checkpoints = {
            name: dict(
                path=f"framework/weights/{name}.pt",
                sha256=sha256(args.output / f"framework/weights/{name}.pt"),
            )
            for name in ("best", "last", "recovery")
        }
        write_json(args.output / "checkpoints.json", checkpoints)
        write_json(
            args.output / "status.json",
            dict(
                state="completed_segment",
                global_step=evidence.step,
                mechanics_only=args.mechanics_fixture,
                test_evaluation="NOT RUN",
                production_promoted=False,
            ),
        )
        plot_saved(args.output, "detection")
    except BaseException as error:
        write_json(
            args.output / "status.json",
            dict(
                state="failed_or_interrupted",
                error=repr(error),
                global_step=evidence.step if evidence else 0,
                test_evaluation="NOT RUN",
            ),
        )
        raise
    finally:
        if evidence:
            evidence.sync_metrics()
            active = getattr(model, "trainer", None)
            for name in ("train_loader", "test_loader"):
                loader = getattr(active, name, None)
                if hasattr(loader, "close"):
                    loader.close()
        if evidence and hasattr(evidence, "hook"):
            evidence.hook.remove()
        logging.getLogger("ultralytics").removeHandler(handler)
        handler.close()


def build_parser():
    from plate_recognition.paths import location, resolve

    recipe = json.loads((PROJECT_ROOT / "configs/training.json").read_text())
    detector = recipe["detector"]
    if detector["architecture"] != P2_ARCHITECTURE:
        raise ValueError("The current detector recipe requires YOLO P2")
    control = json.loads((PROJECT_ROOT / recipe["training_control"]).read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("check", "train"):
        command = sub.add_parser(action)
        command.add_argument(
            "--selected",
            type=resolve,
            default=location("detector") / "selected.json",
            help="Pinned detector release under the configured data root",
        )
        command.add_argument("--train-limit", type=int)
        command.add_argument("--val-limit", type=int)
        command.add_argument(
            "--pilot-ids", type=resolve, help="Explicit bounded TRAIN/VAL pilot IDs"
        )
        command.add_argument(
            "--sampling",
            type=resolve,
            help="Sampling policy JSON; raw-data releases default to yolo-sampling.json",
        )
        command.add_argument("--seed", type=int, default=recipe["seed"])
        command.add_argument("--mechanics-fixture", action="store_true")
    command = sub.choices["train"]
    command.add_argument(
        "--training-control",
        type=resolve,
        default=PROJECT_ROOT / recipe["training_control"],
        help="Validation/LR/ES policy; defaults to the current training recipe",
    )
    command.add_argument("--output", type=resolve, required=True)
    command.add_argument(
        "--initialization",
        type=resolve,
        default=PROJECT_ROOT / detector["initialization"],
    )
    command.add_argument(
        "--validation-batch-size", type=int, default=detector["validation_batch_size"]
    )
    command.add_argument(
        "--batch-policy",
        type=resolve,
        default=PROJECT_ROOT / detector["batch_policy"],
    )
    command.add_argument("--stop-after-batches", type=int)
    command.add_argument(
        "--effective-batch-size", type=int, default=detector["effective_batch_size"]
    )
    command.add_argument("--lr", type=float, default=control["optimizer"]["yolo"]["initial_lr"])
    command.add_argument("--threads", type=int, default=detector["threads"])
    command.add_argument("--long-edge", type=int, choices=[960], default=detector["long_edge"])
    command.add_argument("--input-workers", type=int, default=detector["input_workers"])
    command.add_argument("--input-prefetch", type=int, default=detector["input_prefetch"])
    command.add_argument("--channels-last", action="store_true")
    command.add_argument("--precision", choices=("fp32", "bf16"), default=detector["precision"])
    command.add_argument("--cudnn-benchmark", action="store_true")
    command.add_argument("--metrics-sync-seconds", type=float, default=0.0)
    command.add_argument("--device", default=detector["device"])
    command.add_argument("--resume", type=resolve)
    command.add_argument("--resume-sha256")
    command.add_argument("--stop-after-epoch", type=int)
    command.set_defaults(
        imgsz=640, batch_size=1, architecture=detector["architecture"], debug_random_init=False
    )  # Actual batch derives from the policy; only the current P2 architecture is exposed.
    command = sub.add_parser("plot")
    command.add_argument("--run", type=resolve, required=True)
    command.add_argument("--output", type=resolve, required=True)
    return parser


def main():
    args = build_parser().parse_args()
    if args.action == "train":
        train(args)
    elif args.action == "plot":
        plot(args)
    else:
        datasets, sampling, provenance = prepare(args)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in dict(
                        provenance, loaded_counts={s: len(d) for s, d in datasets.items()}
                    ).items()
                    if k != "records"
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
