"""Matched BP/local-EBD source training with deterministic data and complete replay."""

from dataclasses import asdict, dataclass
import random

import numpy as np
import torch
from torch.nn import functional as F

from .classification import classification_metrics
from .cnn import EBDCNN, LAYER_NAMES
from .config import EBDConfig
from .data import epoch_order, json_hash, private_seed
from .histories import Histories, initialize_histories, validate_histories
from .history_calibration import calibrate_correlations, validate_calibration_record
from .local_update import commit_local_update, make_optimizer, propose_local_update
from .objectives import task_loss
from .state import capture_rng, cpu_tree, restore_rng, source_identity, tree_hash


@dataclass(frozen=True)
class TrainingConfig:
    method: str
    seed: int = 301
    batch_size: int = 16
    order_seed: int = 302
    augmentation_seed: int = 303
    augment: bool = False
    train_hidden: bool = True
    calibration_per_class: int = 0
    calibration_seed: int = 306
    calibration_batch_size: int = 16

    def __post_init__(self):
        if self.method not in {"bp", "ebd"}:
            raise ValueError("M2 supports BP and local EBD")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("Batch size must be a positive integer")
        if any(type(x) is not int or x < 0 for x in (self.seed, self.order_seed, self.augmentation_seed)):
            raise ValueError("Seeds must be nonnegative integers")
        if type(self.train_hidden) is not bool:
            raise ValueError("train_hidden must be an explicit boolean")
        if (type(self.calibration_per_class) is not int or self.calibration_per_class < 0
                or type(self.calibration_seed) is not int or self.calibration_seed < 0
                or type(self.calibration_batch_size) is not int or self.calibration_batch_size < 1):
            raise ValueError("Invalid calibration size/seed/batch configuration")


class SourceTrainer:
    def __init__(self, config, training, data, *, device="cpu", _restoring=False):
        if config.cnn.num_classes != data.classes:
            raise ValueError("Model class count differs from data")
        if config.task_normalization != "mean_squared" or config.decorrelation_coefficients[-1] != 1:
            raise ValueError("Source comparisons require the common mean-MSE readout convention")
        if training.method == "ebd" and config.cnn.negative_slope != 0:
            raise ValueError("Native EBD is implemented for ReLU networks only")
        calibrated = training.method == "ebd" and config.history_policy == "calibrated"
        if calibrated != (training.calibration_per_class > 0):
            raise ValueError("Only calibrated EBD requires a positive training calibration budget")
        self.config, self.training, self.data = config, training, data
        self.batches_per_epoch = len(data.splits["train"]) // training.batch_size
        if self.batches_per_epoch < 1:
            raise ValueError("Training split is smaller than one complete batch")
        random.seed(training.seed)
        np.random.seed(training.seed % 2**32)
        torch.manual_seed(training.seed)
        self.model = EBDCNN(config, device=device)
        for layer in self.model.layers[:-1]:
            layer.weight.requires_grad_(training.train_hidden)
        self.optimizer = make_optimizer(self.model)
        self.histories = None
        self.calibration = None
        if training.method == "ebd" and not _restoring:
            generator = torch.Generator(device=self.device).manual_seed(private_seed("ebd-history-v1", training.seed))
            correlations = None
            if calibrated:
                ids = data.fixed_probe("train", per_class=training.calibration_per_class, seed=training.calibration_seed)
                correlations, self.calibration = calibrate_correlations(self.model, data, ids, batch_size=training.calibration_batch_size)
            self.histories = initialize_histories(self.model, generator=generator, calibrated_correlations=correlations)
        self.step = 0
        self._order_epoch, self._order = None, None
        self.identity = dict(data=data.identity, model_config_sha256=json_hash(config.to_dict()),
                             training_config_sha256=json_hash(asdict(training)), source=source_identity())

    @property
    def device(self):
        return self.model.conv1.weight.device

    def next_batch(self):
        epoch, offset = divmod(self.step, self.batches_per_epoch)
        if self._order_epoch != epoch:
            self._order = epoch_order(self.data.splits["train"], seed=self.training.order_seed, epoch=epoch)
            self._order_epoch = epoch
        start = offset * self.training.batch_size
        return epoch, self._order[start:start + self.training.batch_size].copy()

    def _validate_trainability(self):
        for i, layer in enumerate(self.model.layers):
            if layer.weight.requires_grad != (self.training.train_hidden or i == 4) or layer.bias.requires_grad:
                raise ValueError("Parameter trainability differs from the checkpointed training policy")

    def train_step(self):
        self._validate_trainability()
        epoch, ids = self.next_batch()
        inputs, labels = self.data.batch(ids, partition="train", epoch=epoch, augment=self.training.augment,
                                         augmentation_seed=self.training.augmentation_seed, device=self.device,
                                         dtype=self.config.parameter_dtype)
        targets = F.one_hot(labels, self.data.classes).to(self.config.parameter_dtype)
        self.model.train()
        before_weights = tuple(layer.weight.detach().clone() for layer in self.model.layers)
        coefficients = self.config.schedule.at_epoch(epoch)
        if self.training.method == "ebd":
            proposal = propose_local_update(self.model, self.histories, inputs, targets, epoch=epoch)
            mse = proposal.mse
            norms = {name: dict(decorrelation_or_task=v.decorrelation_or_task.norm().item(),
                                covariance=v.covariance.norm().item(), sparsity=v.sparsity.norm().item(),
                                combined_gradient=g.norm().item())
                     for name, v, g in zip(LAYER_NAMES, proposal.components, proposal.gradients)}
            self.histories = commit_local_update(self.model, self.optimizer, self.histories, proposal)
        else:
            self.optimizer.zero_grad(set_to_none=True)
            for group in self.optimizer.param_groups:
                group["lr"] = coefficients["learning_rate"]
            logits = self.model(inputs)
            loss = task_loss(logits, targets, "mean_squared")
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite BP loss")
            loss.backward()
            if any(layer.weight.requires_grad and (layer.weight.grad is None or not torch.isfinite(layer.weight.grad).all())
                   for layer in self.model.layers):
                raise FloatingPointError("Non-finite BP gradients")
            norms = {name: dict(combined_gradient=None if layer.weight.grad is None else layer.weight.grad.norm().item())
                     for name, layer in zip(LAYER_NAMES, self.model.layers)}
            mse = loss.item()
            self.optimizer.step()
            if any(not torch.isfinite(p).all() for p in self.model.parameters()):
                raise FloatingPointError("BP optimizer produced non-finite state")
        for name, layer, before in zip(LAYER_NAMES, self.model.layers, before_weights):
            displacement = (layer.weight.detach() - before).norm().item()
            parameter_norm = before.norm().item()
            norms[name].update(gradient_applied=layer.weight.requires_grad, parameter_norm_before=parameter_norm,
                               displacement_norm=displacement,
                               relative_displacement=None if parameter_norm == 0 else displacement / parameter_norm)
            if not layer.weight.requires_grad and not torch.equal(before, layer.weight):
                raise AssertionError("Frozen hidden parameters moved; discard this failed branch")
        self.step += 1
        return dict(step=self.step, epoch=epoch, batch_ids=ids.tolist(), mse_before_step=mse,
                    history_commits=0 if self.histories is None else self.histories.commits,
                    coefficients=coefficients, layer_norms=norms)

    def snapshot(self):
        self._validate_trainability()
        epoch, ids = self.next_batch()
        return cpu_tree(dict(schema=2, config=self.config.to_dict(), training=asdict(self.training), identity=self.identity,
                             model=self.model.state_dict(), model_training=self.model.training,
                             optimizer=self.optimizer.state_dict(), histories=None if self.histories is None else self.histories.state_dict(),
                             calibration=self.calibration,
                             step=self.step, next_epoch=epoch, next_batch_ids=ids.tolist(), rng=capture_rng(),
                             environment=dict(torch=str(torch.__version__), cuda=torch.version.cuda, device=str(self.device),
                                              cudnn_enabled=torch.backends.cudnn.enabled),
                             assessment_evaluated=False, official_test_evaluated=False))

    @classmethod
    def from_snapshot(cls, state, data, *, device="cpu"):
        if state["schema"] != 2 or state["assessment_evaluated"] or state["official_test_evaluated"]:
            raise ValueError("Unexpected checkpoint schema or protected evaluation state")
        if state["identity"]["source"] != source_identity() or state["identity"]["data"] != data.identity:
            raise ValueError("Checkpoint source/data/split identity differs")
        environment = state["environment"]
        requested = torch.device(device)
        if requested.type == "cuda" and requested.index is None:
            requested = torch.device("cuda", torch.cuda.current_device())
        if (environment["torch"] != torch.__version__ or environment["cuda"] != torch.version.cuda
                or environment["device"] != str(requested) or environment["cudnn_enabled"] != torch.backends.cudnn.enabled):
            raise ValueError("Checkpoint replay requires the same declared numerical environment")
        trainer = cls(EBDConfig.from_dict(state["config"]), TrainingConfig(**state["training"]), data, device=requested, _restoring=True)
        if trainer.identity != state["identity"]:
            raise ValueError("Resolved checkpoint configuration identity differs")
        trainer.model.load_state_dict(state["model"])
        trainer.model.train(state["model_training"])
        # Optimizer.load_state_dict may retain same-device tensors (including
        # Adam's CPU step counter). Never let a replay mutate the input snapshot.
        trainer.optimizer.load_state_dict(cpu_tree(state["optimizer"]))
        if trainer.training.method == "ebd":
            trainer.histories = Histories.from_state_dict(state["histories"])
            trainer.histories = Histories(tuple(type(h)(h.correlation.to(requested), h.initial_correlation.to(requested),
                                                       None if h.covariance is None else h.covariance.to(requested))
                                               for h in trainer.histories.layers), trainer.histories.policy,
                                         trainer.histories.commits, trainer.histories.initial_retention)
            validate_histories(trainer.model, trainer.histories)
            if trainer.histories.commits != state["step"]:
                raise ValueError("History commits differ from source updates")
        elif state["histories"] is not None:
            raise ValueError("BP checkpoint unexpectedly contains EBD histories")
        trainer.calibration = cpu_tree(state["calibration"])
        validate_calibration_record(trainer.calibration, trainer.model, trainer.histories, data, trainer.training)
        if trainer.calibration is not None and state["step"] == 0 and tree_hash(state["model"]) != trainer.calibration["anchor_parameter_sha256"]:
            raise ValueError("Calibration parameter anchor differs from initialization")
        if type(state["step"]) is not int or state["step"] < 0:
            raise ValueError("Invalid checkpoint step")
        trainer.step = state["step"]
        epoch, ids = trainer.next_batch()
        if epoch != state["next_epoch"] or ids.tolist() != state["next_batch_ids"]:
            raise ValueError("Next data batch does not replay")
        restore_rng(state["rng"])
        return trainer

    @torch.no_grad()
    def evaluate(self, *, partition="development", indices=None, batch_size=64, return_scores=False):
        ids = self.data.splits[partition] if indices is None else np.asarray(indices)
        self.data.check_indices(ids, partition)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Evaluation batch size must be positive")
        rng, mode = capture_rng(), self.model.training
        try:
            self.model.eval()
            scores, labels = [], []
            for start in range(0, len(ids), batch_size):
                x, y = self.data.batch(ids[start:start+batch_size], partition=partition,
                                      device=self.device, dtype=self.config.parameter_dtype)
                scores.append(self.model(x).double().cpu().numpy())
                labels.append(y.cpu().numpy())
            all_scores, all_labels = np.concatenate(scores), np.concatenate(labels)
            result = classification_metrics(all_scores, all_labels)
            result.update(partition=partition, sample_ids=ids.tolist(), step=self.step,
                          complete_partition=bool(np.array_equal(np.sort(ids), self.data.splits[partition])))
            return (result, all_scores, all_labels) if return_scores else result
        finally:
            self.model.train(mode)
            restore_rng(rng)


def replay_next_update(trainer, snapshot):
    """A cloned branch's next state must match; parent and global RNG survive."""
    before = trainer.snapshot()
    rng = capture_rng()
    try:
        live_branch = SourceTrainer.from_snapshot(before, trainer.data, device=trainer.device)
        live_record = live_branch.train_step()
        live_hash = tree_hash(live_branch.snapshot())
        del live_branch
        loaded_branch = SourceTrainer.from_snapshot(snapshot, trainer.data, device=trainer.device)
        loaded_record = loaded_branch.train_step()
        loaded_hash = tree_hash(loaded_branch.snapshot())
        if live_record != loaded_record or live_hash != loaded_hash:
            raise AssertionError("Independent saved-state next update did not replay")
    finally:
        restore_rng(rng)
    if tree_hash(trainer.snapshot()) != tree_hash(before):
        raise AssertionError("Replay changed the live parent")
    return dict(passed=True, anchor_step=trainer.step, compared_step=live_record["step"],
                next_state_sha256=live_hash, parent_preserved=True)
