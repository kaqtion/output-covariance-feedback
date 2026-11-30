import copy
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from ebd_credit.cnn import EBDCNN
from ebd_credit.config import CNNConfig, EBDConfig
from ebd_credit.histories import Histories, initialization_contributions, initialize_histories
from ebd_credit.local_update import commit_local_update, make_optimizer, propose_local_update


def setup():
    torch.manual_seed(57)
    model = EBDCNN(EBDConfig(cnn=CNNConfig(channels=(2, 2, 2), hidden_width=4)))
    return (model, initialize_histories(model), torch.randn(2, 3, 32, 32, dtype=torch.float64),
            F.one_hot(torch.tensor([0, 1]), 10).double())


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_tree_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for aa, bb in zip(a, b):
            assert_tree_equal(aa, bb)
    else:
        assert a == b


def test_proposal_preserves_parent_and_rejects_reuse_and_different_anchor():
    model, histories, x, y = setup()
    optimizer = make_optimizer(model)
    before = copy.deepcopy((model.state_dict(), histories.state_dict(), optimizer.state_dict(), torch.get_rng_state()))
    proposal = propose_local_update(model, histories, x, y)
    assert_tree_equal(before, (model.state_dict(), histories.state_dict(), optimizer.state_dict(), torch.get_rng_state()))
    with pytest.raises(ValueError, match="different anchor"):
        commit_local_update(model, optimizer, histories.clone(), proposal)
    updated = commit_local_update(model, optimizer, histories, proposal)
    with pytest.raises(ValueError, match="stale"):
        commit_local_update(model, optimizer, histories, proposal)
    before[1]["layers"][0]["correlation"].zero_()
    assert updated.layers[0].correlation.count_nonzero() > 0


def test_complete_next_step_replays_after_model_optimizer_history_reload():
    model, histories, x, y = setup()
    optimizer = make_optimizer(model)
    histories = commit_local_update(model, optimizer, histories, propose_local_update(model, histories, x, y))
    clone = EBDCNN(model.config)
    clone.load_state_dict(copy.deepcopy(model.state_dict()))
    other_optimizer = make_optimizer(clone)
    other_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    other_histories = Histories.from_state_dict(histories.state_dict())
    for current, opt, state in ((model, optimizer, histories), (clone, other_optimizer, other_histories)):
        next_state = commit_local_update(current, opt, state, propose_local_update(current, state, x, y, epoch=2))
        if current is model:
            expected = copy.deepcopy((current.state_dict(), opt.state_dict(), next_state.state_dict()))
        else:
            assert_tree_equal(expected, (current.state_dict(), opt.state_dict(), next_state.state_dict()))


def test_nonfinite_proposal_fails_before_parent_changes_and_ema_split_is_reported():
    model, histories, x, y = setup()
    x[0, 0, 0, 0] = float("nan")
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="finite"):
        propose_local_update(model, histories, x, y)
    assert_tree_equal(before, model.state_dict())
    report = initialization_contributions(histories)
    assert all(row["accumulated_data_norm"] == 0 and row["data_to_initial_norm"] == 0 for row in report)


def test_random_history_cannot_be_silently_used_as_calibrated_arm():
    model, histories, x, y = setup()
    model.config = replace(model.config, history_policy="calibrated")
    with pytest.raises(ValueError, match="History policy differs"):
        propose_local_update(model, histories, x, y)
