"""I check whether the selected model's notice reasons stay the same when it is refitted with other seeds.

The EBM's bagging depends on its random seed. I refit the selected model with five seeds on all development
records and compare the reasons each version would give. Only development records are read.
Run from the project root with OMP_NUM_THREADS=1 python -m src.studies.review_explanation_stability
"""

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.config import ID_COL, PROCESSED_DIR, ROOT, TARGET
from src.core.preprocessing import select_model_inputs
from src.model.assess_final import FINAL_EXAMPLES, grouped_contributions, top_reasons
from src.model.final_model import STABILITY_SEEDS, load_final_model, load_final_policy, load_seed_models
from src.model.predict_applicant import _prepare_record
from src.studies.tune_logistic_policy import validate_training_path


REPORT_DIR = ROOT / "reports" / "15_explanation_stability"
SEEDS = (42, *STABILITY_SEEDS)


def compare(reference, others):
    """This gives me agreement between the reference model's reasons and each refitted model's reasons."""
    rows = []
    for position, ref in enumerate(reference):
        alternatives = [other[position] for other in others]
        rows.append(dict(
            reference_reasons=" | ".join(ref),
            first_reason_stable=all(alt[:1] == ref[:1] for alt in alternatives),
            reason_set_stable=all(set(alt) == set(ref) for alt in alternatives),
            reasons_always_in_top_three=sum(all(reason in alt for alt in alternatives) for reason in ref),
            reason_count=len(ref)))
    return pd.DataFrame(rows)


def run(train_file=PROCESSED_DIR / "train.csv", report_dir=REPORT_DIR, review_date="2026-11-23", seeds=SEEDS):
    """I compare the notice reasons of the saved model and its four seed refits for every declined applicant."""
    date.fromisoformat(review_date)
    train_file = validate_training_path(train_file)
    data = pd.read_csv(train_file)
    X, y = select_model_inputs(data), data[TARGET].astype(int)
    policy, reference_model = load_final_policy(), load_final_model()
    cutoff = float(policy["cutoff"])
    declined = reference_model.predict_proba(X)[:, 1] >= cutoff
    examples = pd.concat([_prepare_record(record) for record in FINAL_EXAMPLES.values()], ignore_index=True)
    # The saved model uses seed 42; the other versions are the saved seed refits the app also uses.
    models = {seeds[0]: reference_model, **load_seed_models()}
    if tuple(models) != tuple(seeds):
        raise ValueError("The saved seed refits do not match the declared seeds.")
    applicants = X.loc[declined]
    reasons = {seed: top_reasons(grouped_contributions(model, applicants)) for seed, model in models.items()}
    example_reasons = {seed: top_reasons(grouped_contributions(model, examples)) for seed, model in models.items()}
    decisions = np.column_stack([model.predict_proba(X)[:, 1] >= cutoff for model in models.values()])
    table = compare(reasons[seeds[0]], [reasons[seed] for seed in seeds[1:]])
    table.insert(0, ID_COL, data.loc[declined, ID_COL].to_numpy())
    summary = dict(
        review_date=review_date, seeds=list(seeds), cutoff=cutoff, declined_applicants=int(declined.sum()),
        first_reason_stable=float(table.first_reason_stable.mean()), reason_set_stable=float(table.reason_set_stable.mean()),
        reasons_always_in_top_three=float(table.reasons_always_in_top_three.sum() / table.reason_count.sum()),
        decision_agreement=float((decisions == decisions[:, :1]).all(axis=1).mean()),
        decisions_that_change=int((~(decisions == decisions[:, :1]).all(axis=1)).sum()),
        examples={name: {str(seed): list(example_reasons[seed][i]) for seed in seeds}
                  for i, name in enumerate(FINAL_EXAMPLES)},
        final_test_used=False,
        training_sha256=hashlib.sha256(Path(train_file).read_bytes()).hexdigest())
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(report_dir / "reason_stability.csv", index=False)
    (report_dir / "stability_metadata.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    lines = [
        "# How stable the notice reasons are", "", f"Review date: {review_date}", "",
        "The guidance asks for explanations to be re-run with different seeds and for only stable reasons to be reported. "
        f"The EBM averages {8} bagged fits, and the seed decides how the records are sampled for each bag. I refitted the "
        f"selected model on all {len(X):,} development records with seeds {', '.join(map(str, seeds[1:]))}, kept the saved "
        "model's cutoff (seed 42), and compared the up-to-three reasons each version would put in a decline notice. "
        "The app uses the same refits and lists a reason only when every version has it in its top three.", "",
        "## Results", "",
        f"- Development applicants declined by the saved model: {summary['declined_applicants']:,}.",
        f"- The first reason is the same under every seed for {summary['first_reason_stable']:.1%} of them.",
        f"- The same set of reasons appears under every seed for {summary['reason_set_stable']:.1%} of them.",
        f"- {summary['reasons_always_in_top_three']:.1%} of individual reasons shown by the saved model are among the top "
        "three under every seed.",
        f"- The decision itself is the same under every seed for {summary['decision_agreement']:.1%} of all development "
        f"applicants; {summary['decisions_that_change']} decisions change with the seed.", "",
        "## The fictional examples", ""]
    for name, by_seed in summary["examples"].items():
        same = len({tuple(value) for value in by_seed.values()}) == 1
        lines.append(f"- {name}: " + ("the same reasons under every seed: " + ", ".join(next(iter(by_seed.values())))
                                      if same else "; ".join(f"seed {seed}: {', '.join(value) or 'none'}" for seed, value in by_seed.items()))
                     + ".")
    lines += ["", "## What this shows and what it cannot", "",
              "Where a reason is not stable, it sits close to another reason in size, so either could be listed. The first "
              "reason is the most stable part of the notice. This checks sensitivity to the model's own randomness only: it "
              "does not show that the reasons cause default, and refitting on different data could change them more.", "",
              "[Reasons for each declined applicant](reason_stability.csv) · [Summary](stability_metadata.json)", "",
              "```bash", "OMP_NUM_THREADS=1 python -m src.studies.review_explanation_stability", "```", ""]
    (report_dir / "explanation_stability.md").write_text("\n".join(lines))
    return dict(summary=summary, table=table)


def main():
    """When I run this file from the terminal, I run the check and print the headline agreement rates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-date", default="2026-11-23")
    args = parser.parse_args()
    summary = run(review_date=args.review_date)["summary"]
    print(json.dumps({k: summary[k] for k in ["declined_applicants", "first_reason_stable", "reason_set_stable",
                                              "reasons_always_in_top_three", "decision_agreement"]}, indent=2))


if __name__ == "__main__":
    main()
