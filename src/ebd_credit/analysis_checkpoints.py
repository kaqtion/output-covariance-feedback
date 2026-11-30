"""Inference/feature-analysis checkpoints, explicitly distinct from training replay state."""

import math
from pathlib import Path

from .state import cpu_tree, load_checkpoint, save_checkpoint, tree_hash


class AnalysisCheckpoints:
    """Keep initial, earliest best-stopping, and final states without changing RNG or model mode.

    Best state lives on CPU until finalization. Existing identical artifacts are accepted
    for an interrupted arm replay; differing artifacts are never overwritten.
    """

    def __init__(self, directory, model, *, family, config, context, allow_initial_selection=False):
        self.directory = Path(directory)
        self.family, self.config, self.context = family, config, context
        self.allow_initial_selection = bool(allow_initial_selection)
        self.best = None
        self.records = {"initial": self._save("initial", model.state_dict(), 0, 0, None)}

    def _save(self, role, state, epoch, step, stopping):
        snapshot = dict(schema=1, kind="analysis_only", family=self.family, config=self.config,
                        context=self.context, role=role, epoch=epoch, step=step,
                        stopping_accuracy=stopping, model=cpu_tree(state))
        path = self.directory / f"{role}.pt"
        if path.exists():
            if tree_hash(load_checkpoint(path)) != tree_hash(snapshot):
                raise ValueError(f"Analysis checkpoint differs from replay: {path}")
        else:
            save_checkpoint(path, snapshot)
        return dict(path=path.as_posix(), epoch=epoch, step=step,
                    model_sha256=tree_hash(snapshot["model"]), stopping_accuracy=stopping)

    def consider(self, model, *, epoch, step, stopping_accuracy):
        if epoch < 0 or (epoch == 0 and not self.allow_initial_selection) or not math.isfinite(stopping_accuracy):
            raise ValueError("Selection requires a positive epoch and finite stopping accuracy")
        if self.best is None or stopping_accuracy > self.best["accuracy"]:
            self.best = dict(model=cpu_tree(model.state_dict()), epoch=epoch, step=step, accuracy=stopping_accuracy)

    def finish(self, model, *, epoch, step):
        if self.best is None:
            raise ValueError("No evaluated training checkpoint to select")
        best = self.best
        self.records["selected"] = self._save("selected", best["model"], best["epoch"], best["step"], best["accuracy"])
        self.records["final"] = self._save("final", model.state_dict(), epoch, step, None)
        return self.records
