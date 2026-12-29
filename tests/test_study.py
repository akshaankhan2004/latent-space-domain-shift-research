import copy

import numpy as np

from domain_shift.data.corruptions import ARTIFICIAL_NOISES
from domain_shift.experiments.study import Condition, StudyConfig, add_predictions, measure_subsets, summarise


def make_rows():
    rows = []
    for family, kinds in (("artificial", ARTIFICIAL_NOISES), ("realistic", ("fog", "snow"))):
        for kind in kinds:
            for level in np.linspace(0, 1, 6):
                for pool in ("calibration", "target") if family == "artificial" else ("target",):
                    rows += [{"family": family, "corruption": kind, "level": level, "pool": pool, "images": 100, "actual": 0.9 - 0.8 * level, "fid": 10 + 100 * level + offset} for offset in (0, 1)]
    return rows


def test_a_noise_never_influences_its_own_estimate():
    rows = make_rows()
    spoiled = copy.deepcopy(rows)
    for row in spoiled:
        if row["pool"] == "calibration" and row["corruption"] == "speckle":
            row["actual"] = 0.0

    def estimates(data, kind):
        return [row["fid_prediction"] for row in add_predictions(data, ("fid",)) if row["corruption"] == kind]

    assert estimates(rows, "speckle") == estimates(spoiled, "speckle")
    assert estimates(rows, "gaussian") != estimates(spoiled, "gaussian")


def test_target_performance_is_never_used_for_an_estimate():
    rows = make_rows()
    changed = copy.deepcopy(rows)
    for row in changed:
        if row["pool"] == "target":
            row["actual"] = 0.123
    first, second = ([row["fid_prediction"] for row in add_predictions(data, ("fid",))] for data in (rows, changed))
    assert first == second


def test_measuring_and_summarising_a_small_study():
    generator = np.random.default_rng(0)
    config = StudyConfig(noise_levels=4, subset_size=40, subsets_per_condition=2, sweep_sizes=(20,), sweep_subsets=2)

    def data(level):
        return generator.normal(3 * level, 1, size=(200, 5)), (generator.random(200) > 0.8 * level).astype(float)

    conditions = [Condition("artificial", kind, level, data(level), data(level)) for kind in ARTIFICIAL_NOISES for level in np.linspace(0, 1, 4)]
    conditions += [Condition("realistic", "fog", level, None, data(level / 5)) for level in range(1, 6)]
    methods = ("fid", "knn_distance", "pca_spectrum", "magnitude_dimension", "twonn", "phdim")
    targets = add_predictions(measure_subsets(iter(conditions), generator.normal(size=(500, 5)), config, workers=1), methods)
    summary = summarise(targets, methods, config.subset_size)
    assert summary["artificial"]["subsets"] == 4 * 4 * 2 and summary["realistic"]["subsets"] == 5 * 2
    assert set(summary["realistic"]["fid_error_by_images"]) == {"20", "40"}
    assert summary["artificial"]["error"]["fid"] < 0.1 and summary["realistic"]["error"]["fid"] < 0.1
