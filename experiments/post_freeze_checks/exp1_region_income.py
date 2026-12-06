"""Experiment 1: does adjusting income for region improve the selected model?

The data dictionary notes that annual income is not adjusted for region. The dataset has no cost-of-living data,
so the adjustment tested here divides income by the median income of the applicant's region, learned from the
training rows of each fold only.
Run from the project folder: python experiments/post_freeze_checks/exp1_region_income.py [--quick]
"""
from common import CATEGORIES, Spec, compare, load_development, markdown_table, standard_args, write_report

REGION_PAIRS = tuple(("annual_income_gbp", f"region_{value}") for value in CATEGORIES["region"][1:])

SPECS = [
    Spec("baseline", note="The selected model, unchanged."),
    Spec("add_relative_income", region_income="add",
         note="Adds income / regional median as one extra input, constrained to lower risk as it rises."),
    Spec("replace_income_with_relative", region_income="replace",
         note="Income itself becomes income / regional median; the three ratios still use own income."),
    Spec("income_x_region_pairs", interactions=REGION_PAIRS,
         note="Reference only: nine income-by-region pair terms. Breaks the one-input-per-term constraint."),
]


def main(seeds, jobs):
    print("Experiment 1: region-adjusted income")
    train = load_development()
    detail, summary = compare(train, SPECS, seeds, jobs)
    medians = (train.groupby("region")["annual_income_gbp"].agg(applicants="size", median_income="median")
               .sort_values("median_income").reset_index())
    extra = ("## Regional median income in the development rows\n\n" + markdown_table(medians, 0) + "\n\n"
             "Northern Ireland has the fewest applicants, so its median is the least certain.")
    write_report("exp1_region_income", "Experiment 1: region-adjusted income",
                 "Plan fixed before fitting: compare the selected model with two ways of adjusting income for region, "
                 "plus an income-by-region pair model as a reference for how much signal exists.", summary, detail, extra)


if __name__ == "__main__":
    args, seeds = standard_args(__doc__)
    main(seeds, args.jobs)
