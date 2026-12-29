import numpy as np

from domain_shift.estimation import PerformanceEstimator
from domain_shift.experiments.further import Pool, class_balance
from domain_shift.experiments.study import StudyConfig


def make_pool(generator, centres, family, corruption, level, pool, shift):
    """Ten classes whose features move together while accuracy falls with the shift."""
    labels = np.tile(np.arange(10), 40)
    features = centres[labels] + shift + generator.normal(size=(400, 12))
    correct = (generator.random(400) > 0.25 * shift).astype(float)
    return Pool(family, corruption, level, pool, features, correct, correct * 0.9, labels, labels)


def test_class_matching_repairs_the_estimate_for_one_class():
    generator = np.random.default_rng(0)
    centres = 8 * np.eye(10, 12)
    labels = np.tile(np.arange(10), 100)
    estimator = PerformanceEstimator(centres[labels] + generator.normal(size=(1000, 12)), labels)
    pools = [make_pool(generator, centres, "artificial", kind, level, pool, 3 * level)
             for kind in ("gaussian", "uniform", "salt_and_pepper", "speckle") for level in (0.0, 0.25, 0.5, 0.75, 1.0) for pool in ("calibration", "target")]
    pools += [make_pool(generator, centres, "realistic", "fog", severity, "target", severity / 2) for severity in range(1, 6)]
    config = StudyConfig(balance_sizes=(30,), balance_subsets=2, subsets_per_condition=4)

    rows, summary = class_balance(pools, estimator, config, seed=0)

    one, everything = summary["realistic"]["30"]["1"], summary["realistic"]["30"]["10"]
    assert one["fid"] > 3 * one["matched_fid"]
    assert abs(everything["fid"] - everything["matched_fid"]) < 5
    assert all(row["pool"] == "target" for row in rows)
