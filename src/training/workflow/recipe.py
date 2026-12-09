"""Load the pinned training recipe and derive the Color/SVTR training parameters."""

from plate_recognition.paths import read_json
from plate_recognition.training.data.artifacts import ROOT
from plate_recognition.training.data.split_raw import FILTER_POLICY


def read(path):
    return read_json(path)


def recipe_inputs(recipe_path):
    recipe = read(recipe_path)
    control_path = (ROOT / recipe["training_control"]).resolve()
    control = read(control_path)
    if (
        recipe["schema"] != "final-training-recipe-1"
        or recipe["scope"]["layouts"] != ["single"]
        or recipe["scope"]["colors"] != ["blue", "green", "yellow"]
        or (recipe["input"]["resize"] is not False)
        or (recipe["scope"].get("exclusion_policy") != FILTER_POLICY)
        or (recipe["data"].get("explicit_exclusions") is not None)
    ):
        raise ValueError("Current native single-row training recipe required")
    return (recipe, control_path, control)


def job_parameters(recipe, control, task, architecture):
    is_color = task == "plate_color"
    section = recipe["classification"] if is_color else recipe["ocr"]
    policy = {**control["common"], **control["color" if is_color else "ocr"]["real"]}
    optimizer = control["optimizer"]["color" if is_color else "ocr"]
    if optimizer["type"] != "AdamW":
        raise ValueError("The current Color/SVTR recipe requires AdamW")
    physical = section.get("physical_batch_size", section["batch_size"])
    if type(physical) is not int or physical < 1 or section["batch_size"] % physical:
        raise ValueError("Physical batch must be a positive divisor of the configured batch")
    params = dict(
        task=task,
        architecture=architecture,
        stage="final",
        data_kind="real",
        seed=recipe["seed"],
        batch_size=physical,
        accumulation=(section["batch_size"] // physical)
        * (1 if is_color else section["accumulation"]),
        lr=optimizer["initial_lr"],
        weight_decay=optimizer["weight_decay"],
        epochs=policy["max_epochs"],
        training_control=policy,
        loader_workers=section["loader_workers"],
        validation_workers=section.get("validation_workers", 0),
        pin_memory=section["pin_memory"],
        compact_metadata=section.get("compact_metadata", False),
        augment=section["augment_real"] if is_color else section["real_augmentation"],
        dynamic_synthetic=False if is_color else section["dynamic_synthetic"],
        augmentation=recipe["classification"]["augmentation"],
    )
    if is_color:
        params.update(
            augmentation=section["augmentation"],
            color_sampling=section["color_sampling"],
        )
    else:
        if architecture not in section["architectures"]:
            raise ValueError("OCR architecture is not in the training recipe")
        params["fixed_pool_sampling"] = section["fixed_pool_sampling"]
    return params
