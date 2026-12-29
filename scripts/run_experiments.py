"""Run the whole study: download what is missing, evaluate the models, draw the figures.

    python scripts/run_experiments.py                       # everything
    python scripts/run_experiments.py --task classification # one part (or regression, calibration, further)
    python scripts/run_experiments.py --quick               # small check of the installation
    python scripts/run_experiments.py --figures-only        # redraw from the saved results
"""

from __future__ import annotations

import argparse
from pathlib import Path

from domain_shift.experiments.calibration import run_calibration
from domain_shift.experiments.further import run_further_experiments
from domain_shift.experiments.study import CLASSIFIERS, REGRESSORS, StudyConfig, run_classification, run_regression
from domain_shift.utils import choose_device
from domain_shift.visualization.figures import draw_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["all", "classification", "regression", "calibration", "further"], default="all")
    parser.add_argument("--models", nargs="+", choices=[*CLASSIFIERS, *REGRESSORS], help="limit the run to these models")
    parser.add_argument("--quick", action="store_true", help="use far fewer images; results go to experiments/quick")
    parser.add_argument("--figures-only", action="store_true")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--weights-root", type=Path, default=Path("weights"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    args = parser.parse_args()

    output = args.output_dir or Path("experiments/quick" if args.quick else "experiments")
    if not args.figures_only:
        device = choose_device(args.device)
        config = StudyConfig.quick() if args.quick else StudyConfig()
        print(f"device: {device}", flush=True)
        for task, available, run in (("classification", CLASSIFIERS, run_classification), ("regression", REGRESSORS, run_regression), ("further", CLASSIFIERS, run_further_experiments)):
            models = [name for name in available if not args.models or name in args.models]
            if args.task in ("all", task) and models:
                run(config, device, args.data_root, args.weights_root, output, models)
        if args.task == "calibration" or (args.task == "all" and not args.models and not args.quick):
            run_calibration(device, args.data_root, args.weights_root, output)
    draw_all(output)


if __name__ == "__main__":
    main()
