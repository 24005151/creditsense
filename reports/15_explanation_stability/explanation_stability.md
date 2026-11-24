# How stable the notice reasons are

Review date: 2026-11-23

The guidance asks for explanations to be re-run with different seeds and for only stable reasons to be reported. The EBM averages 8 bagged fits, and the seed decides how the records are sampled for each bag. I refitted the selected model on all 4,800 development records with seeds 43, 44, 45, 46, kept the saved model's cutoff (seed 42), and compared the up-to-three reasons each version would put in a decline notice. The app uses the same refits and lists a reason only when every version has it in its top three.

## Results

- Development applicants declined by the saved model: 687.
- The first reason is the same under every seed for 98.1% of them.
- The same set of reasons appears under every seed for 87.5% of them.
- 95.7% of individual reasons shown by the saved model are among the top three under every seed.
- The decision itself is the same under every seed for 98.4% of all development applicants; 76 decisions change with the seed.

## The fictional examples

- Declined example: the same reasons under every seed: Repayment history, Debt compared with income, Loan purpose.
- Approved example: the same reasons under every seed: Repayment history, Loan purpose, Previous declined application.

## What this shows and what it cannot

Where a reason is not stable, it sits close to another reason in size, so either could be listed. The first reason is the most stable part of the notice. This checks sensitivity to the model's own randomness only: it does not show that the reasons cause default, and refitting on different data could change them more.

[Reasons for each declined applicant](reason_stability.csv) · [Summary](stability_metadata.json)

```bash
OMP_NUM_THREADS=1 python -m src.studies.review_explanation_stability
```
