from dataclasses import replace
import json

import pytest
import torch

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import CNNConfig, EBDConfig, ScheduleConfig
from ebd_credit.histories import initialize_histories
from ebd_credit.runtime import configure_device
from ebd_credit.validation import validate_native_cnn


@pytest.mark.parametrize("classes", [10, 100])
def test_architecture_caches_and_class_dependent_state(classes):
    config = EBDConfig(cnn=CNNConfig(num_classes=classes, channels=(4, 3, 3), hidden_width=8))
    model = EBDCNN(config)
    x = torch.randn(2, 3, 32, 32, dtype=torch.float64)
    logits, caches = model.forward_with_cache(x)
    assert logits.shape == (2, classes)
    assert [v.activity.shape[2:] for v in caches[:3]] == [torch.Size([32, 32]), torch.Size([16, 16]), torch.Size([4, 4])]
    assert caches[3].incoming.shape == (2, 48)
    assert caches[4].incoming.shape == (2, 8)
    assert all(not layer.bias.requires_grad and layer.bias.count_nonzero() == 0 for layer in model.layers)
    histories = initialize_histories(model)
    assert all(tuple(h.correlation.shape) == shape for h, shape in zip(histories.layers, model.history_shapes))
    assert histories.layers[-1].covariance.shape == (classes, classes)
    with torch.no_grad():
        model.fc4.weight.zero_()
        model.fc4.bias.fill_(-1)
    assert model(x).max() == -1  # Linear readout, no final ReLU.


def test_resolved_config_roundtrip_schedule_and_calibration_guard():
    config = EBDConfig.transfer_pilot()
    assert EBDConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    assert config.precision == "float64" and config.history_policy == "calibrated"
    assert config.schedule.at_epoch(100) == config.schedule.at_epoch(0)
    native = ScheduleConfig()
    assert native.at_epoch(0) == native.at_epoch(1)
    assert native.at_epoch(2)["learning_rate"] == 1e-4 * .97
    assert native.at_epoch(2)["correlation_decay"] == .99999 + .02 * (1 - .99999)
    tiny = replace(config, cnn=CNNConfig(channels=(2, 2, 2), hidden_width=4))
    with pytest.raises(ValueError, match="calibration pass"):
        initialize_histories(EBDCNN(tiny))
    with pytest.raises(ValueError):
        replace(config, covariance_ridge=0)
    with pytest.raises(ValueError):
        native.at_epoch(-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Original full CNN helpers require CUDA")
def test_full_native_cnn_forward_components_adam_histories_and_schedule():
    result = validate_native_cnn(device=configure_device("cuda"))
    assert result["passed"] and result["history_commits"] == 2
