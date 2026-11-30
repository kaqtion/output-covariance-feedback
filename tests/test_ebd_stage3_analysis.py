import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("analyze_ocf_stage3a", Path(__file__).resolve().parents[1] / "scripts/analyze_ocf_stage3a.py")
stage3a = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage3a)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_t_quantile_and_development_tolerance():
    assert stage3a.t_quantile(.975, 26) == pytest.approx(2.0555, abs=1e-3)
    assert stage3a.t_quantile(.975, 8) == pytest.approx(2.3060, abs=2e-3)
    assert stage3a.development_tolerance(1.1133) == 1.6


def test_interpretation_covers_every_declared_reading():
    assert stage3a.interpret(-2., -.1, -1., .5) == "fc3-only recipe ahead"
    assert stage3a.interpret(.2, 1.8, 1., .5) == "all-layer recipe ahead by at least the margin on average"
    assert stage3a.interpret(.1, .5, .3, .5) == "all-layer recipe ahead, by less than the margin"
    assert stage3a.interpret(-.3, .4, .05, .5) == "no addition of the margin or more"
    assert stage3a.interpret(-1., 1., 0., .5) == "inconclusive"


def test_stage3a_analysis_applies_the_declared_rules(tmp_path):
    estimate = tmp_path / "tolerance.json"
    write(estimate, dict(largest_stable_ocf_paired_se_points=1.1133))
    backbones, seeds = ["bp_s1", "bp_s2", "bp_s3"], [1, 2, 3]
    rule = dict(reference="head", comparator="bp", secondary_recipe="ocf_fc3", primary=dict(recipe="ocf_cosine", min_mean_points=1., min_positive_cells=7),
                reliability=dict(recipes=["ocf_cosine", "ocf_fc3"], max_failures=1), convolutional_addition=dict(margin_points=.5),
                failure_tolerance_points=1.6, failure_tolerance_source=dict(path=str(estimate), sha256=hashlib.sha256(estimate.read_bytes()).hexdigest()))
    arms = [dict(name="head", epochs=2), dict(name="bp", epochs=4), dict(name="ocf_cosine", epochs=4), dict(name="ocf_fc3", epochs=4)]
    protocol = dict(backbones=[dict(name=b) for b in backbones], subset_per_class=[500], target_seeds=seeds, epochs=4, evaluation_epochs=[0, 2, 4],
                    arms=arms, analysis=rule)
    run = tmp_path / "run"
    write(run / "protocol.json", protocol)
    write(run / "manifest.json", dict(status="completed", assessment_evaluated=False, official_test_evaluated=False))
    write(run / "audit.json", dict(passed=True, failed_arms=0))
    gains = dict(bp=[9.] * 9, ocf_cosine=[8.] * 9, ocf_fc3=[7.5] * 9)
    gains["ocf_cosine"][4] = -3.  # one failure beyond the 1.6-point tolerance, on bp_s2
    gains["ocf_fc3"][0] = -1.     # a dip inside the tolerance

    def record(accuracy, epochs):
        return dict(status="completed", curve={str(e): dict(accuracy=accuracy) for e in range(0, epochs + 1, 2)})

    for i, cell in enumerate(f"{b}_pc500_t{s}" for b in backbones for s in seeds):
        write(run / "cells" / cell / "head.json", record(.45, 2))
        for name, values in gains.items():
            write(run / "cells" / cell / f"{name}.json", record(.45 + values[i] / 100, 4))
    result = stage3a.analyze(run)
    assert result["primary"]["supported"] and result["primary"]["positive"] == 8
    cosine, fc3 = result["reliability"]["ocf_cosine"], result["reliability"]["ocf_fc3"]
    assert cosine["failures"] == 1 and cosine["failures_by_backbone"] == {"bp_s1": 0, "bp_s2": 1, "bp_s3": 0} and cosine["meets_cap"]
    assert fc3["failures"] == 0
    assert result["secondary"]["primary_minus_secondary"]["reading"] == "inconclusive"
    assert result["secondary"]["comparator_minus_primary"]["mean"] == pytest.approx(20 / 9, abs=1e-6)
    assert result["stage3b_condition_met"]
    with pytest.raises(FileExistsError):
        stage3a.analyze(run)
    rule["failure_tolerance_points"] = 1.5
    write(run / "protocol.json", protocol)
    with pytest.raises(ValueError, match="recomputation"):
        stage3a.analyze(run, write=False)
    rule["failure_tolerance_source"]["sha256"] = "0" * 64
    write(run / "protocol.json", protocol)
    with pytest.raises(ValueError, match="hash"):
        stage3a.analyze(run, write=False)
