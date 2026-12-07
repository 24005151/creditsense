"""Run every post-freeze side experiment, with a before-and-after check that nothing else in the project changed.

Run from the project folder, with the project's .venv active:
    python experiments/post_freeze_checks/run_all.py            # full run (6 fold splits)
    python experiments/post_freeze_checks/run_all.py --quick    # project folds only, about a sixth of the time
"""
from datetime import datetime
from importlib.metadata import version
import platform
import time

import check_unchanged
from common import RESULTS, standard_args
import exp0_baseline_check
import exp1_region_income
import exp2_feature_removal
import exp3_new_features
import exp4_combined_models
import exp5_self_declared_fields
import exp6_renter_false_flags


def main():
    args, seeds = standard_args(__doc__)
    started = time.time()
    check_unchanged.snapshot()
    if not exp0_baseline_check.main(args.jobs):
        raise SystemExit("Baseline check failed; stopping before the comparisons.")
    for module in (exp1_region_income, exp2_feature_removal, exp3_new_features, exp4_combined_models,
                   exp5_self_declared_fields, exp6_renter_false_flags):
        module.main(seeds, args.jobs)
    unchanged = check_unchanged.verify()
    def installed(package):
        try:
            return version(package)
        except Exception:
            return "unknown"

    versions = ", ".join(f"{p} {installed(p)}" for p in ("scikit-learn", "interpret-core", "pandas", "numpy"))
    lines = [
        "# Post-freeze side experiments: run record", "",
        f"- Run finished: {datetime.now():%d %B %Y %H:%M}; took {(time.time() - started) / 60:.1f} minutes.",
        f"- Fold splits: {', '.join(map(str, seeds))} (42 = the project's usual folds).",
        f"- Python {platform.python_version()}; {versions}.",
        "- Data: data/processed/train.csv only (4,800 development rows). The reserved test set was not opened.",
        f"- Project files outside this folder unchanged: {'yes' if unchanged else 'NO - see results/fingerprint_check.json'}.",
        "", "## Reports", "",
        *[f"- [{name}]({name}/report.md)" for name in ("exp0_baseline_check", "exp1_region_income",
                                                       "exp2_feature_removal", "exp3_new_features",
                                                       "exp4_combined_models", "exp5_self_declared_fields",
                                                       "exp6_renter_false_flags")],
        ""]
    (RESULTS / "RUN_RECORD.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
