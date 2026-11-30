import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("analyze_ocf_stage3b", Path(__file__).resolve().parents[1] / "scripts/analyze_ocf_stage3b.py")
stage3b = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage3b)

BACKBONES, SEEDS = ["bp_s1", "bp_s2", "bp_s3"], [1, 2, 3]
CELLS = [f"{b}_pc500_t{s}" for b in BACKBONES for s in SEEDS]
ARMS = dict(head="head_only", fc3_bp="fc3_bp", fc3_ocf="fc3_ocf", full_bp="full_bp", full_ocf="full_ocf_cosine")
HORIZONS = dict(head_only=2, fc3_bp=4, fc3_ocf=4, full_bp=4, full_ocf_cosine=2)
SMALL = [.10, -.10, .05, -.05, 0., .10, -.10, .05, -.05]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def record(horizon, assessment_points):
    validation = {0: .45, 2: .50} if horizon == 2 else {0: .45, 2: .52, 4: .51}
    stop = max((e for e in validation if e >= 2), key=lambda e: (validation[e], -e))
    return dict(status="completed", curve={str(e): dict(accuracy=a) for e, a in validation.items()}, stopped_epoch=stop,
                final_assessment=dict(accuracy=assessment_points / 100))


def build(root, points):
    run = root / "run"
    arms = [dict(name=name, rule="head" if name == "head_only" else "bp", learning_rate=1e-4, epochs=HORIZONS[name]) for name in ARMS.values()]
    rule = dict(status="test", evaluation_role="test", arms=ARMS, equivalence_margin_points=.5, benefit_margin_points=.5,
                failure_tolerance_points=1.6, chance_accuracy_points=10., first_stopping_epoch=2)
    write(run / "protocol.json", dict(backbones=[dict(name=b) for b in BACKBONES], subset_per_class=[500], target_seeds=SEEDS, epochs=4,
                                      evaluation_epochs=[0, 2, 4], arms=arms, analysis=rule))
    write(run / "manifest.json", dict(status="completed", assessment_evaluated=True, official_test_evaluated=False, development_evaluated=False))
    write(run / "audit.json", dict(passed=True, assessment_unlock_verified=True, assessment_evaluations=len(CELLS) * len(ARMS)))
    for role, name in ARMS.items():
        for i, cell in enumerate(CELLS):
            write(run / "cells" / cell / f"{name}.json", record(HORIZONS[name], points[role][i]))
    return run


def scenario(ocf_offset=0.):
    head = [45.8 + s for s in SMALL]
    fc3_bp = [53.5 + 2 * s for s in SMALL]
    fc3_ocf = [b + ocf_offset + s for b, s in zip(fc3_bp, reversed(SMALL))]
    full_bp = [b + 1.4 + s for b, s in zip(fc3_bp, SMALL[3:] + SMALL[:3])]
    full_ocf = [o + s for o, s in zip(fc3_ocf, SMALL[5:] + SMALL[:5])]
    return dict(head=head, fc3_bp=fc3_bp, fc3_ocf=fc3_ocf, full_bp=full_bp, full_ocf=full_ocf)


def test_readings_cover_equivalence_direction_and_failure_to_show_either():
    entry = lambda i90, i95: dict(interval90=i90, interval95=i95)
    assert stage3b.equivalence_reading(entry([-.3, .2], [-.4, .3]), .5, "a", "b") == "equivalent within 0.5 points"
    assert stage3b.equivalence_reading(entry([.1, .4], [.05, .45]), .5, "a", "b") == "equivalent within 0.5 points"
    assert stage3b.equivalence_reading(entry([.3, .9], [.2, 1.]), .5, "a", "b") == "a ahead"
    assert stage3b.equivalence_reading(entry([-.9, -.3], [-1., -.2]), .5, "a", "b") == "b ahead"
    assert stage3b.equivalence_reading(entry([-.6, .6], [-.7, .7]), .5, "a", "b") == "equivalence not shown"
    assert stage3b.equivalence_reading(entry([-.5, .2], [-.6, .3]), .5, "a", "b") == "equivalence not shown"


def test_supported_claims_on_equivalent_fc3_and_a_bp_only_convolution_gain(tmp_path):
    result = stage3b.analyze(build(tmp_path, scenario()))
    assert result["claims"] == dict(claim2_supported=True, claim3_supported=True)
    assert result["h2_fc3_equivalence"]["mean"] == pytest.approx(0., abs=1e-9)
    assert result["h3a_bp_layer_effect"]["mean"] == pytest.approx(1.4, abs=1e-9)
    assert result["h3b_layer_effect_difference"]["mean"] == pytest.approx(1.4, abs=1e-9)
    assert result["h3c_ocf_layer_effect"]["reading"] == "no advantage for all-layer OCF of the margin or more"
    assert result["stopped_epochs"]["fc3_bp"]["mean"] == 2 and result["stopped_epochs"]["head"]["at_horizon"] == 9
    assert not any(result["failures"].values())
    with pytest.raises(FileExistsError):
        stage3b.analyze(tmp_path / "run")


def test_claim_2_fails_when_bp_leads_at_fc3(tmp_path):
    result = stage3b.analyze(build(tmp_path, scenario(ocf_offset=-1.)), write=False)
    assert result["h2_fc3_equivalence"]["reading"] == "fc3-only BP ahead" and not result["claims"]["claim2_supported"]
    assert result["claims"]["claim3_supported"]


def test_stopped_epoch_mismatch_and_missing_audit_count_are_refused(tmp_path):
    run = build(tmp_path, scenario())
    path = run / "cells" / CELLS[0] / "fc3_bp.json"
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["stopped_epoch"] = 4
    write(path, tampered)
    with pytest.raises(ValueError, match="Stopped epoch"):
        stage3b.analyze(run, write=False)
    other = build(tmp_path / "second", scenario())
    write(other / "audit.json", dict(passed=True, assessment_unlock_verified=True, assessment_evaluations=44))
    with pytest.raises(ValueError, match="one assessment evaluation"):
        stage3b.analyze(other, write=False)
    write(other / "audit.json", dict(passed=True, assessment_unlock_verified=False, assessment_evaluations=45))
    with pytest.raises(ValueError, match="unlock"):
        stage3b.analyze(other, write=False)


def test_a_run_without_a_finite_model_scores_chance_and_counts_as_a_failure(tmp_path):
    run = build(tmp_path, scenario())
    write(run / "cells" / CELLS[4] / "fc3_ocf.json", dict(status="failed_nonfinite", curve={"0": dict(accuracy=.45)}, stopped_epoch=None, final_assessment=None))
    result = stage3b.analyze(run, write=False)
    assert result["scores"]["fc3_ocf"][CELLS[4]] == 10.
    assert result["runs_without_finite_model"]["fc3_ocf"] == [CELLS[4]] and result["failures"]["fc3_ocf"] == [CELLS[4]]
    assert not result["claims"]["claim2_supported"]
