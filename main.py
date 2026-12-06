"""PSX multivariate anomaly detection - pipeline entry point.

Stages (run all, or any subset in order):
  inspect   data quality report + PSX date-integrity check           -> results/data_inspection_report.md
  clean     clean, merge PSX + NCCPL, select universe                 -> data/processed/
  eda       exploratory analysis and figures                          -> results/eda, results/figures/eda
  features  sliding windows + per-stock train-only normalisation      -> data/processed/windows/
  run       train + evaluate 3 models x E1-E4 x folds (resumable)    -> results/runs, checkpoints
  aggregate comparison / ablation / significance tables, predictions -> results/*.csv
  figures   result figures and per-stock reports                     -> results/figures
  findings  research findings report from the actual numbers          -> results/research_findings.md

Examples
  python main.py                                  # full pipeline
  python main.py --stages run aggregate figures findings --workers 2
  python main.py --symbols OGDC HUBC --stages features run aggregate figures findings
      (one stock / small group: everything goes to results_<tag>/ so the main experiment is untouched)

The PSX date repair (preprocessing/psx_date_repair.py) opens a visible browser and is run separately by the
user; afterwards re-run `python main.py --stages inspect clean eda features run aggregate figures findings
--fresh` to rebuild everything on the repaired data.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

ALL = ["inspect", "clean", "eda", "features", "run", "aggregate", "figures", "findings"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="*", default=ALL, choices=ALL)
    ap.add_argument("--symbols", nargs="*", help="restrict to these universe symbols (separate run tag)")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--experiments", nargs="*")
    ap.add_argument("--folds", nargs="*")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--fresh", action="store_true",
                    help="delete windows, synthetic sets, checkpoints and run outputs before running")
    a = ap.parse_args()
    if a.symbols:
        os.environ["PSX_RUN_TAG"] = "_".join(sorted(a.symbols))[:60]
    import config                                         # imported after the run tag is set
    if a.fresh:
        for p in [config.DATA_WINDOWS, config.DATA_SYNTHETIC, config.CHECKPOINTS, config.RESULTS / "runs"]:
            shutil.rmtree(p, ignore_errors=True)

    if "inspect" in a.stages:
        from preprocessing import data_inspection
        data_inspection.main()
    if "clean" in a.stages:
        from preprocessing import data_cleaning
        data_cleaning.main()
    if "eda" in a.stages:
        from experiments import eda
        eda.main()
    if "features" in a.stages:
        from preprocessing import feature_engineering
        feature_engineering.main(a.symbols, a.folds)
    if "run" in a.stages:
        from experiments import ablation_study as ab
        ab.prepare(a.symbols, a.folds)
        ab.run_grid(a.models, a.experiments, a.folds, a.workers or config.PARALLEL_RUNS)
    if "aggregate" in a.stages:
        from experiments import ablation_study as ab
        ab.aggregate()
    if "figures" in a.stages:
        from visualization import plots
        plots.make_result_figures()
    if "findings" in a.stages:
        from experiments import findings
        findings.main()


if __name__ == "__main__":
    sys.exit(main())
