"""Experiment 0: check this folder's baseline is exactly the project's selected model before trusting any comparison.

1. Held-out scores from the project's own fit_final() (src/model/final_model.py) on the usual folds.
2. Held-out scores from this folder's default Spec (no changes) on the same folds: they must match (1).
3. If reports/14_final_model/final_model_oof_predictions.csv exists, it is read (not changed) and compared too.
Run from the project folder: python experiments/post_freeze_checks/exp0_baseline_check.py
"""
import numpy as np
import pandas as pd

from common import ROOT, RANDOM_STATE, TARGET, Spec, evaluate, folds, held_out_scores, load_development, output_dir
from common import standard_args


def _project_fold(X, y, fit_rows, check_rows):
    from src.model.final_model import fit_final

    return check_rows, fit_final(X.iloc[fit_rows], y.iloc[fit_rows]).predict_proba(X.iloc[check_rows])[:, 1]


def main(jobs):
    from joblib import Parallel, delayed

    print("Experiment 0: baseline check")
    train = load_development()
    y = train[TARGET]
    splits, fold_ids = folds(train)
    project = np.full(len(train), np.nan)
    for check_rows, scores in Parallel(n_jobs=jobs)(delayed(_project_fold)(train, y, f, c) for f, c in splits):
        project[check_rows] = scores
    ours = held_out_scores(Spec("baseline"), train, RANDOM_STATE, jobs)
    lines = [f"- Project fit_final() vs this folder's baseline: largest difference in any applicant's score "
             f"{np.abs(project - ours).max():.2e} (0 means identical).",
             f"- Baseline on the project folds: AUC {evaluate(train, ours)['auc']:.6f}, "
             f"defaults caught {evaluate(train, ours)['defaults_caught']} for {evaluate(train, ours)['false_flags']} "
             "false flags."]
    saved_path = ROOT / "reports" / "14_final_model" / "final_model_oof_predictions.csv"
    if saved_path.is_file():
        saved = pd.read_csv(saved_path)[["application_id", "fold", "probability"]]
        merged = train[["application_id"]].assign(fold=fold_ids, ours=ours).merge(saved, on="application_id",
                                                                                   suffixes=("", "_saved"))
        lines += [f"- Saved project held-out scores (reports/14_final_model): {len(merged)} of {len(train)} applicants "
                  f"matched; same folds: {bool((merged['fold'] == merged['fold_saved']).all())}; largest score "
                  f"difference {np.abs(merged['ours'] - merged['probability']).max():.2e}."]
    else:
        lines.append("- Saved project held-out scores not found, so that comparison was skipped.")
    identical = np.abs(project - ours).max() < 1e-12
    lines.append("- Result: " + ("PASS. The comparisons in this folder start from the selected model."
                                 if identical else "FAIL. Do not trust the other experiments until this is fixed."))
    folder = output_dir("exp0_baseline_check")
    (folder / "report.md").write_text("# Experiment 0: baseline check\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return identical


if __name__ == "__main__":
    args, _ = standard_args(__doc__)
    raise SystemExit(0 if main(args.jobs) else 1)
