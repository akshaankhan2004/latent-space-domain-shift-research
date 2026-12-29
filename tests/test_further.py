import numpy as np

from domain_shift.estimation import PerformanceEstimator
from domain_shift.experiments.further import Pool, class_balance, gain_interval, uneven_classes
from domain_shift.experiments.study import StudyConfig
from domain_shift.visualization.figures import draw_dispersion, draw_uneven_classes


def make_pool(generator, centres, family, corruption, level, pool, shift):
    """Ten classes whose features move together while accuracy falls with the shift."""
    labels = np.tile(np.arange(10), 40)
    features = centres[labels] + shift + generator.normal(size=(400, 12))
    correct = (generator.random(400) > 0.25 * shift).astype(float)
    return Pool(family, corruption, level, pool, features, correct, correct * 0.9, labels, labels)


def make_study():
    """An estimator and all pools of a small artificial study."""
    generator = np.random.default_rng(0)
    centres = 8 * np.eye(10, 12)
    labels = np.tile(np.arange(10), 100)
    estimator = PerformanceEstimator(centres[labels] + generator.normal(size=(1000, 12)), labels)
    pools = [make_pool(generator, centres, "artificial", kind, level, pool, 3 * level)
             for kind in ("gaussian", "uniform", "salt_and_pepper", "speckle") for level in (0.0, 0.25, 0.5, 0.75, 1.0) for pool in ("calibration", "target")]
    pools += [make_pool(generator, centres, "realistic", "fog", severity, "target", severity / 2) for severity in range(1, 6)]
    return pools, estimator


def test_class_matching_repairs_the_estimate_for_one_class():
    pools, estimator = make_study()
    config = StudyConfig(balance_sizes=(30,), balance_subsets=2, subsets_per_condition=4)

    rows, summary = class_balance(pools, estimator, config, seed=0)

    one, everything = summary["realistic"]["30"]["1"], summary["realistic"]["30"]["10"]
    assert one["fid"] > 3 * one["matched_fid"]
    assert abs(everything["fid"] - everything["matched_fid"]) < 5
    assert all(row["pool"] == "target" for row in rows)


def test_class_matching_helps_more_the_more_uneven_the_classes_are(tmp_path):
    pools, estimator = make_study()
    results = uneven_classes(pools, estimator, StudyConfig(uneven_sizes=(20, 40), uneven_shares=(0.5, 0.7), uneven_subsets=4))
    draw_uneven_classes({"model": results}, tmp_path / "uneven.png")
    assert (tmp_path / "uneven.png").stat().st_size > 10_000
    summary = results["40"]
    assert list(summary) == ["random", "0.5", "0.7"]
    assert summary["random"]["subsets"] == 5 * 4
    assert summary["0.7"]["fid"] > summary["0.5"]["fid"] > summary["random"]["fid"]
    assert summary["0.7"]["gain"][0] > summary["random"]["gain"][0] and summary["0.7"]["matched_fid"] < summary["0.7"]["fid"]


def test_the_dispersion_score_works_for_all_classes_but_not_for_one(tmp_path):
    pools, estimator = make_study()
    config = StudyConfig(balance_sizes=(40,), balance_subsets=2, uneven_sizes=(40,), uneven_shares=(0.5, 0.7), uneven_subsets=4, subsets_per_condition=4)
    balance = class_balance(pools, estimator, config, seed=0)[1]
    uneven = uneven_classes(pools, estimator, config)
    one, everything = balance["realistic"]["40"]["1"], balance["realistic"]["40"]["10"]
    assert one["dispersion"] > 2 * one["matched_fid"] and one["dispersion"] > 2 * everything["dispersion"]
    assert one["dispersion_bias"] < 0
    assert uneven["40"]["0.7"]["gain_over_dispersion"][0] > uneven["40"]["random"]["gain_over_dispersion"][0]
    draw_dispersion({"model": uneven}, {"model": balance}, tmp_path / "dispersion.png", size="40")
    assert (tmp_path / "dispersion.png").stat().st_size > 10_000


def test_the_gain_interval_contains_the_average_gain():
    rows = [{"corruption": name, "actual": 0.5, "fid_prediction": 0.5 + gap, "matched_fid_prediction": 0.51} for name, gap in (("fog", 0.03), ("snow", 0.05), ("frost", 0.07))]
    gain, low, high = gain_interval(rows, "matched_fid", "fid")
    assert abs(gain - 4) < 1e-9 and 2 - 1e-9 <= low < gain < high <= 6 + 1e-9
