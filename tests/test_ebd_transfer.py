import pytest
import torch

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import CNNConfig, EBDConfig
from ebd_credit.transfer import BACKBONE_KEYS, backbone_from_snapshot, backbone_hash, build_target, warm_head
from test_ebd_data import synthetic_data


def tiny_config(classes):
    return EBDConfig(cnn=CNNConfig(num_classes=classes, channels=(4, 3, 3), hidden_width=8))


def snapshot(model):
    return dict(schema=2, model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                assessment_evaluated=False, official_test_evaluated=False)


def test_backbone_copy_is_exact_head_is_paired_and_warmup_moves_only_the_head():
    torch.manual_seed(1)
    source = EBDCNN(tiny_config(5))  # different source label space, as in CIFAR-100 -> CIFAR-10
    backbone = backbone_from_snapshot(snapshot(source))
    rng = torch.get_rng_state()
    a = build_target(tiny_config(2), backbone, head_seed=7, device="cpu")
    b = build_target(tiny_config(2), backbone, head_seed=7, device="cpu")
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(a.state_dict()[k], source.state_dict()[k]) for k in BACKBONE_KEYS)
    assert torch.equal(a.fc4.weight, b.fc4.weight)
    assert not torch.equal(a.fc4.weight, build_target(tiny_config(2), backbone, head_seed=8, device="cpu").fc4.weight)
    data = synthetic_data()
    x, y = data.batch(data.splits["train"], partition="train", dtype=torch.float32)
    head, frozen = a.fc4.weight.detach().clone(), backbone_hash(a)
    record = warm_head(a, x, y, epochs=3, learning_rate=1e-2, weight_decay=0., batch_size=4, seed=0)
    assert record["steps"] == 9  # 12 training examples, complete batches only
    assert backbone_hash(a) == frozen and not torch.equal(a.fc4.weight, head)
    assert a.fc4.bias.count_nonzero() == 0 and not a.fc4.bias.requires_grad


def test_rejects_protected_or_incomplete_backbones():
    source = EBDCNN(tiny_config(5))
    state = snapshot(source)
    with pytest.raises(ValueError, match="protected"):
        backbone_from_snapshot({**state, "assessment_evaluated": True})
    with pytest.raises(ValueError, match="hidden blocks"):
        backbone_from_snapshot({**state, "model": {k: v for k, v in state["model"].items() if not k.startswith("conv2.")}})
    partial = {k: v for k, v in backbone_from_snapshot(state).items() if k != "fc3.weight"}
    with pytest.raises(ValueError, match="exactly"):
        build_target(tiny_config(2), partial, head_seed=1, device="cpu")
