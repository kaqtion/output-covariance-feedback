"""Resolved, serializable configuration; native defaults follow the pinned CNN."""

from dataclasses import asdict, dataclass, field
import math

import torch


@dataclass(frozen=True)
class CNNConfig:
    num_classes: int = 10
    channels: tuple[int, int, int] = (128, 64, 64)
    hidden_width: int = 1024
    initialization: str = "gaussian"
    initialization_scale: float = 6.0
    negative_slope: float = 0.0  # hidden activation: ReLU at 0, leaky ReLU otherwise
    dropout: float = 0.0  # training-only inverted dropout on fc3's output; 0 disables it

    def __post_init__(self):
        if len(self.channels) != 3 or any(type(n) is not int or n < 1 for n in (*self.channels, self.hidden_width, self.num_classes)):
            raise ValueError("Positive integer dimensions and three convolution widths required")
        if self.num_classes < 2 or self.initialization not in {"gaussian", "uniform"}:
            raise ValueError("Invalid class count or initialization")
        if not math.isfinite(self.initialization_scale) or self.initialization_scale <= 0:
            raise ValueError("Initialization scale must be finite and positive")
        if not math.isfinite(self.negative_slope) or not 0 <= self.negative_slope < 1:
            raise ValueError("Negative slope must lie in [0, 1)")
        if type(self.dropout) not in (int, float) or not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("Dropout must lie in [0, 1)")


@dataclass(frozen=True)
class ScheduleConfig:
    kind: str = "native_source"
    learning_rate: float = 1e-4
    correlation_decay: float = .99999
    covariance_decay: float = .99999
    lr_factor: float = .97
    history_increment: float = .02

    def __post_init__(self):
        if self.kind not in {"native_source", "constant"}:
            raise ValueError("Unknown schedule")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if any(not 0 <= x < 1 for x in (self.correlation_decay, self.covariance_decay, self.history_increment)):
            raise ValueError("Decays/increments must lie in [0, 1)")
        if not 0 < self.lr_factor <= 1:
            raise ValueError("Invalid learning-rate factor")

    def at_epoch(self, epoch: int) -> dict[str, float]:
        """Zero-based; upstream changes the schedule at epochs 2, 3, ... ."""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Epoch must be a nonnegative integer")
        n = max(0, epoch - 1) if self.kind == "native_source" else 0
        # Iterate the source recurrence to preserve its floating-point ordering.
        lr, cor, cov = self.learning_rate, self.correlation_decay, self.covariance_decay
        for _ in range(n):
            lr *= self.lr_factor
            cor += self.history_increment * (1 - cor)
            cov += self.history_increment * (1 - cov)
        if cor >= 1 or cov >= 1:
            raise ValueError("Schedule rounded a decay to one")
        return dict(learning_rate=lr, correlation_decay=cor, covariance_decay=cov)


@dataclass(frozen=True)
class EBDConfig:
    cnn: CNNConfig = field(default_factory=CNNConfig)
    precision: str = "float64"
    task_normalization: str = "half_squared_sum"
    bias_policy: str = "frozen"
    history_policy: str = "native_random"
    correlation_gain: float = .01
    covariance_initial: float = 1e-8
    covariance_ridge: float = 1e-8
    convolution_ridge: float = 1e-5
    dense_solve_offset: float = 1e-8
    decorrelation_coefficients: tuple[float, ...] = (.1, .1, .1, .1, 10.)
    covariance_coefficients: tuple[float, ...] = (1e-6,) * 5
    sparsity_coefficients: tuple[float, ...] = (1e-10, 1e-10, 1e-10, 1e-8, 0.)
    weight_decay: float = 1e-5
    adam_betas: tuple[float, float] = (.9, .999)
    adam_epsilon: float = 1e-8
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)

    def __post_init__(self):
        if self.precision not in {"float64", "float32_stats64"}:
            raise ValueError("Precision must be float64 or float32_stats64")
        if self.task_normalization not in {"half_squared_sum", "mean_squared"}:
            raise ValueError("Unknown output gradient normalization")
        if self.bias_policy != "frozen":
            raise ValueError("Only the audited frozen-bias policy is implemented")
        if self.history_policy not in {"native_random", "zero", "calibrated"}:
            raise ValueError("Unknown history policy")
        for values in (self.decorrelation_coefficients, self.covariance_coefficients, self.sparsity_coefficients):
            if len(values) != 5 or any(not math.isfinite(x) or x < 0 for x in values):
                raise ValueError("Five finite nonnegative layer coefficients required")
        for value in (self.correlation_gain, self.covariance_initial, self.dense_solve_offset, self.weight_decay):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Initial scales, offset and weight decay must be finite and nonnegative")
        for value in (self.covariance_ridge, self.convolution_ridge, self.adam_epsilon):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Ridges and optimizer epsilon must be finite and positive")
        if len(self.adam_betas) != 2 or any(not 0 <= x < 1 for x in self.adam_betas):
            raise ValueError("Invalid Adam betas")

    @property
    def parameter_dtype(self):
        return torch.float64 if self.precision == "float64" else torch.float32

    @property
    def statistics_dtype(self):
        return torch.float64

    def to_dict(self):
        value = asdict(self)
        if value["cnn"]["negative_slope"] == 0:
            del value["cnn"]["negative_slope"]  # ReLU configurations keep their recorded dictionaries and hashes
        if value["cnn"]["dropout"] == 0:
            del value["cnn"]["dropout"]  # likewise for every configuration without dropout
        return value

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        cnn = dict(value.pop("cnn"))
        cnn["channels"] = tuple(cnn["channels"])
        schedule = ScheduleConfig(**value.pop("schedule"))
        for key in ("decorrelation_coefficients", "covariance_coefficients", "sparsity_coefficients", "adam_betas"):
            value[key] = tuple(value[key])
        return cls(cnn=CNNConfig(**cnn), schedule=schedule, **value)

    @classmethod
    def transfer_pilot(cls, *, num_classes=10):
        """Transfer convention; calibrated training requires an explicit sample budget."""
        return cls(cnn=CNNConfig(num_classes=num_classes), history_policy="calibrated",
                   task_normalization="mean_squared",
                   decorrelation_coefficients=(.1, .1, .1, .1, 1.),
                   schedule=ScheduleConfig(kind="constant"))

    @classmethod
    def source_pilot(cls, *, num_classes=100):
        """Comparison convention: native EBD statistics, matched MSE readout."""
        return cls(cnn=CNNConfig(num_classes=num_classes), task_normalization="mean_squared",
                   decorrelation_coefficients=(.1, .1, .1, .1, 1.))
