import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("analyze_fc3_bp_followup", Path(__file__).resolve().parents[1] / "scripts/analyze_fc3_bp_followup.py")
followup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(followup)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_readings_and_answers_cover_every_case():
    assert followup.reading(-2., -.1, -1., .5, "full BP", "fc3-only BP") == "fc3-only BP ahead"
    assert followup.reading(.2, 1.8, 1., .5, "full BP", "fc3-only BP") == "full BP ahead by at least the margin on average"
    assert followup.reading(.1, .5, .3, .5, "full BP", "fc3-only BP") == "full BP ahead, by less than the margin"
    assert followup.reading(-.3, .4, .05, .5, "full BP", "fc3-only BP") == "no advantage for full BP of the margin or more"
    assert followup.reading(-1., 1., 0., .5, "full BP", "fc3-only BP") == "inconclusive"
    assert followup.answer("fc3-only BP ahead").startswith("BP's gain also comes from fc3")
    assert followup.answer("full BP ahead by at least the margin on average").startswith("BP gains at least the margin")
    assert followup.answer("inconclusive") == "inconclusive"


def test_followup_analysis_pairs_with_the_reference_cells_and_decomposes_the_gap(tmp_path, monkeypatch):
    monkeypatch.setattr(followup, "ROOT", tmp_path)
    backbones, seeds = ["bp_s1", "bp_s2", "bp_s3"], [1, 2, 3]
    cells = [f"{b}_pc500_t{s}" for b in backbones for s in seeds]
    common = dict(backbones=[dict(name=b) for b in backbones], subset_per_class=[500], target_seeds=seeds, batch_size=16,
                  head_warmup=dict(epochs=2, learning_rate=1e-3), weight_decay=1e-5, readout_covariance_coefficient=2e-9, epochs=4, evaluation_epochs=[0, 2, 4])
    manifest = dict(status="completed", assessment_evaluated=False, official_test_evaluated=False)
    audit = dict(passed=True, failed_arms=0)

    def record(values, epochs):
        return dict(status="completed", curve={str(e): dict(accuracy=values.get(e, values[max(values)])) for e in range(0, epochs + 1, 2)})

    reference = tmp_path / "reference"
    write(reference / "protocol.json", dict(common, arms=[dict(name="head", rule="head", learning_rate=1e-4, epochs=2),
                                                         dict(name="bp", rule="bp", learning_rate=1e-4, epochs=4),
                                                         dict(name="cosine", rule="ocf", learning_rate=1e-4, epochs=2, lr_schedule="cosine"),
                                                         dict(name="ocf_fc3", rule="ocf", learning_rate=1e-4, epochs=2, frozen_layers=["conv1", "conv2", "conv3"])]))
    write(reference / "manifest.json", manifest)
    write(reference / "audit.json", audit)
    write(reference / "analysis.json", dict(done=True))
    layer = [.3, -.1, .3, -.1, .3, -.1, .3, -.1, .1]  # full BP minus fc3-only BP: mean +0.1, interval straddling zero, below the margin
    for i, c in enumerate(cells):
        write(reference / "cells" / c / "anchor.json", dict(anchor_sha256=f"a{i}", subset_ids=[i]))
        write(reference / "cells" / c / "head.json", record({2: .45}, 2))
        write(reference / "cells" / c / "bp.json", record({4: .54}, 4))
        write(reference / "cells" / c / "cosine.json", record({2: .53}, 2))
        write(reference / "cells" / c / "ocf_fc3.json", record({2: .53}, 2))
    rule = dict(status="post hoc", evaluation_role="development", reference_run="reference", margin_points=.5, fc3_bp_arm="bp_fc3",
                reference_arms=dict(head="head", bp="bp", ocf_cosine="cosine", ocf_fc3="ocf_fc3"),
                reference_analysis_sha256=hashlib.sha256((reference / "analysis.json").read_bytes()).hexdigest())
    run = tmp_path / "followup"
    protocol = dict(common, arms=[dict(name="bp_fc3", rule="bp", learning_rate=1e-4, epochs=4, frozen_layers=["conv1", "conv2", "conv3"])], analysis=rule)
    write(run / "protocol.json", protocol)
    write(run / "manifest.json", manifest)
    write(run / "audit.json", audit)
    for i, c in enumerate(cells):
        write(run / "cells" / c / "anchor.json", dict(anchor_sha256=f"a{i}", subset_ids=[i]))
        write(run / "cells" / c / "bp_fc3.json", record({2: .538, 4: .54 - layer[i] / 100}, 4))
    result = followup.analyze(run)
    assert result["layer_effect_within_bp"]["mean"] == pytest.approx(.1, abs=1e-6)
    assert result["layer_effect_within_bp"]["reading"] == "no advantage for full BP of the margin or more"
    assert result["answer"].startswith("BP's gain also comes from fc3")
    assert result["rule_effect_at_fc3"]["reading"] == "fc3-only BP ahead by at least the margin on average"
    assert result["gap_decomposition"]["full_bp_minus_cosine_ocf"]["mean"] == pytest.approx(1., abs=1e-6)
    assert result["gap_decomposition"]["largest_identity_error"] < 1e-9
    with pytest.raises(FileExistsError):
        followup.analyze(run)
    write(run / "cells" / cells[4] / "anchor.json", dict(anchor_sha256="different", subset_ids=[4]))
    with pytest.raises(ValueError, match="Anchor"):
        followup.analyze(run, write=False)
