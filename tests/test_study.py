import copy

import numpy as np

from domain_shift.data.corruptions import ARTIFICIAL_NOISES
from domain_shift.experiments.study import Condition, StudyConfig, add_predictions, embed, measure_subsets, summarise, write_csv
from domain_shift.visualization.figures import draw_latent_space, read_rows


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


def test_the_latent_map_separates_shifted_images_from_the_training_classes():
    generator = np.random.default_rng(0)
    centres = 12 * np.eye(4, 60)
    labels = np.repeat(np.arange(4), 60)
    training = centres[labels] + generator.normal(size=(240, 60))

    def images(shift):
        return centres[generator.integers(0, 4, 40)] + shift + generator.normal(size=(40, 60)), 0.8, {"correct": np.ones(40)}

    rows = embed(training, {"class": np.array(list("abcd"))[labels]}, [("clean", 0.0, *images(0)), ("gaussian", 1.0, *images(8))], 30, 0)
    clean, noisy = ([row for row in rows if row["corruption"] == name] for name in ("clean", "gaussian"))
    assert len(rows) == 240 + 30 + 30 and {row["class"] for row in rows[:240]} == set("abcd")
    assert clean[0]["training_neighbours"] > 0.7 and noisy[0]["training_neighbours"] < 0.1
    assert noisy[0]["fid"] > 10 * clean[0]["fid"]


def test_the_latent_map_is_drawn_for_both_tasks(tmp_path):
    generator = np.random.default_rng(0)
    reference, new = generator.normal(size=(200, 8)), generator.normal(size=(20, 8)) + 3
    ages, classes = np.linspace(1, 90, 200), np.array(list("ab") * 100)
    known = {"classification": {"class": classes}, "regression": {"age": ages}}
    each = {"classification": {"correct": np.ones(20)}, "regression": {"age": ages[:20], "predicted": ages[:20] + 30}}
    for task in known:
        rows = embed(reference, known[task], [("clean", 0.0, reference[:20], 0.9, each[task]), ("gaussian", 1.0, new, 0.2, each[task])], 20, 0)
        write_csv(tmp_path / f"{task}.csv", rows)
        draw_latent_space(task, "model", read_rows(tmp_path / f"{task}.csv"), tmp_path / f"{task}.png")
        assert (tmp_path / f"{task}.png").stat().st_size > 10_000
