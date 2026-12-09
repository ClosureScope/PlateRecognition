"""Independent validation-driven scheduler, stopping and checkpoint state."""

import math
from copy import deepcopy


class TrainingControl:
    def __init__(self, settings):
        self.settings = deepcopy(settings)
        s = self.settings
        if not (1 <= s["min_epochs"] <= s["max_epochs"]):
            raise ValueError("Invalid min/max epochs")
        if s["mode"] not in ("min", "max") or s["min_delta"] < 0:
            raise ValueError("Invalid monitor direction/threshold")
        if min(s["es_patience"], s["lr_patience"]) < 1 or s["lr_cooldown"] < 0:
            raise ValueError("Invalid independent patience/cooldown")
        if (
            s["validate_every"] != 1
            or not s["restore_best"]
            or type(s["reset_es_on_lr_reduction"]) is not bool
            or s["lr_scheduler"] != "reduce_on_plateau"
            or s["lr_threshold_mode"] != "abs"
            or not 0 < s["lr_factor"] < 1
            or s["min_lr"] <= 0
        ):
            raise ValueError("Unsupported training control policy")
        if (
            s.get("lr_mode", s["mode"]) not in ("min", "max")
            or s.get("lr_threshold", s["min_delta"]) < 0
        ):
            raise ValueError("Invalid scheduler monitor/threshold")
        cp = self.checkpoint_settings
        if cp["mode"] not in ("min", "max") or cp.get("tie_mode", "min") not in ("min", "max"):
            raise ValueError("Invalid checkpoint direction")
        self.best = self.best_epoch = None  # Early-stopping reference, with min_delta.
        self.scheduler_best = self.scheduler_best_epoch = None
        self.checkpoint_best = self.checkpoint_best_epoch = self.checkpoint_tie = None
        self.checkpoint_updates = self.checkpoint_evaluations = 0
        self.epoch = self.es_bad = self.lr_bad = self.cooldown = 0
        self.stopped = False
        self.stop_reason = None

    @property
    def checkpoint_settings(self):
        return self.settings.get(
            "checkpoint", {"monitor": self.settings["monitor"], "mode": self.settings["mode"]}
        )

    @staticmethod
    def _improved(value, best, mode, delta=0.0):
        return best is None or (value < best - delta if mode == "min" else value > best + delta)

    def step(self, metrics, epoch, optimizer):
        s, cp = self.settings, self.checkpoint_settings
        if not isinstance(metrics, dict):
            metrics = {s["monitor"]: metrics}

        def metric(name):
            value = float(metrics[name])
            if not math.isfinite(value):
                raise ValueError("Control requires finite metric: " + name)
            return value

        value = metric(s["monitor"])
        scheduler_value = metric(s.get("lr_monitor", s["monitor"]))
        checkpoint_value = metric(cp["monitor"])
        tie = metric(cp["tie_breaker"]) if cp.get("tie_breaker") else None
        if epoch != self.epoch + 1 or self.stopped:
            raise ValueError("Control requires consecutive active epochs")
        improved = self._improved(value, self.best, s["mode"], s["min_delta"])
        scheduler_improved = self._improved(
            scheduler_value,
            self.scheduler_best,
            s.get("lr_mode", s["mode"]),
            s.get("lr_threshold", s["min_delta"]),
        )
        checkpoint_improved = self._improved(checkpoint_value, self.checkpoint_best, cp["mode"])
        if not checkpoint_improved and checkpoint_value == self.checkpoint_best and tie is not None:
            checkpoint_improved = self._improved(
                tie, self.checkpoint_tie, cp.get("tie_mode", "min")
            )
        self.epoch = epoch
        self.checkpoint_evaluations += 1
        if checkpoint_improved:
            self.checkpoint_best, self.checkpoint_best_epoch = checkpoint_value, epoch
            self.checkpoint_tie = tie
            self.checkpoint_updates += 1
        cooling = self.cooldown > 0
        if cooling:
            self.cooldown -= 1
        if improved:
            self.best, self.best_epoch, self.es_bad = value, epoch, 0
        else:
            self.es_bad += 1
        if scheduler_improved:
            self.scheduler_best, self.scheduler_best_epoch, self.lr_bad = scheduler_value, epoch, 0
        elif not cooling:
            self.lr_bad += 1
        before = [g["lr"] for g in optimizer.param_groups]
        reduced = False
        if self.lr_bad >= s["lr_patience"] and not cooling:
            for group in optimizer.param_groups:
                candidate = max(s["min_lr"], group["lr"] * s["lr_factor"])
                if candidate < group["lr"]:
                    group["lr"] = candidate
                    reduced = True
            if reduced:
                self.lr_bad = 0
                self.cooldown = s["lr_cooldown"]
                if s["reset_es_on_lr_reduction"]:
                    self.es_bad = 0
        if epoch >= s["max_epochs"]:
            self.stopped, self.stop_reason = True, "max_epochs"
        elif epoch >= s["min_epochs"] and self.es_bad >= s["es_patience"]:
            self.stopped, self.stop_reason = True, "early_stopping"
        return dict(
            epoch=epoch,
            monitor=s["monitor"],
            value=value,
            improved=improved,
            best=self.best,
            best_epoch=self.best_epoch,
            es_bad=self.es_bad,
            scheduler_monitor=s.get("lr_monitor", s["monitor"]),
            scheduler_value=scheduler_value,
            scheduler_improved=scheduler_improved,
            scheduler_best=self.scheduler_best,
            scheduler_best_epoch=self.scheduler_best_epoch,
            lr_bad=self.lr_bad,
            cooldown=self.cooldown,
            lr_reduced=reduced,
            es_reset_on_lr_reduction=reduced and s["reset_es_on_lr_reduction"],
            lr_before=before,
            lr_after=[g["lr"] for g in optimizer.param_groups],
            checkpoint_monitor=cp["monitor"],
            checkpoint_value=checkpoint_value,
            checkpoint_improved=checkpoint_improved,
            checkpoint_best=self.checkpoint_best,
            checkpoint_best_epoch=self.checkpoint_best_epoch,
            checkpoint_tie=self.checkpoint_tie,
            stopped=self.stopped,
            stop_reason=self.stop_reason,
        )

    def state_dict(self):
        return deepcopy(vars(self))

    def load_state_dict(self, state):
        if state["settings"] != self.settings:
            raise ValueError("Training control resume policy changed")
        for key in vars(self):
            if key not in state:
                raise ValueError("Incomplete training control recovery: " + key)
        self.__dict__.update(deepcopy(state))


class PassiveScheduler:
    """Framework epoch hook; LR changes belong exclusively to TrainingControl."""

    def __init__(self):
        self.last_epoch = -1

    def step(self):
        self.last_epoch += 1

    def state_dict(self):
        return dict(last_epoch=self.last_epoch)

    def load_state_dict(self, state):
        self.last_epoch = state["last_epoch"]
