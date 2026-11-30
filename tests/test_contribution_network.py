from copy import deepcopy

import pytest
import torch

from ebd_credit.analysis_checkpoints import AnalysisCheckpoints
from ebd_credit.contribution_network import cache_stage_features
from ebd_credit.resnet import task_loss
from ebd_credit.state import tree_hash
from test_contribution_feedback import tiny


@pytest.mark.parametrize("coupling", [0., .2])
def test_forward_parity_and_frozen_backbone(coupling):
    model = tiny(coupling=coupling)
    x = torch.randn(6, 3, 32, 32, dtype=torch.float64)
    before = tree_hash(model.backbone.state_dict())
    full, local = model(x), model(x, local=True)
    torch.testing.assert_close(full.logits, local.logits, rtol=0, atol=0)
    assert [c.shape for c in full.codes] == [(6, 3)] * 3
    model.train()
    assert all(not m.training for m in model.modules())
    optimizer = torch.optim.Adam(model.modules_local.parameters(), lr=.001)
    task_loss(model(x).logits, torch.arange(6) % 3, "mse").backward()
    optimizer.step()
    assert tree_hash(model.backbone.state_dict()) == before


def test_cache_matches_forward_and_coupling_rejects_stale_features():
    model, x = tiny(), torch.randn(6, 3, 32, 32, dtype=torch.float64)
    rng = torch.get_rng_state().clone()
    state = tree_hash(model.state_dict())
    features = cache_stage_features(model, x, batch_size=3)
    torch.testing.assert_close(model.from_features(features).logits, model(x).logits, rtol=1e-12, atol=1e-12)
    assert torch.equal(rng, torch.get_rng_state()) and state == tree_hash(model.state_dict())
    model.coupling = .1
    with pytest.raises(ValueError, match="isolated"):
        model.from_features(features)
    with pytest.raises(ValueError, match="change"):
        cache_stage_features(model, x)


def test_initial_selection_is_opt_in_and_ties_keep_zero(tmp_path):
    model = tiny()
    old = AnalysisCheckpoints(tmp_path / "old", model, family="test", config={}, context={})
    with pytest.raises(ValueError):
        old.consider(model, epoch=0, step=0, stopping_accuracy=.5)
    writer = AnalysisCheckpoints(tmp_path / "new", model, family="test", config={}, context={}, allow_initial_selection=True)
    writer.consider(model, epoch=0, step=0, stopping_accuracy=.5)
    with torch.no_grad():
        next(model.modules_local.parameters()).add_(1)
    writer.consider(model, epoch=1, step=1, stopping_accuracy=.5)
    records = writer.finish(model, epoch=1, step=1)
    assert records["selected"]["epoch"] == 0
    assert records["selected"]["model_sha256"] == records["initial"]["model_sha256"]
