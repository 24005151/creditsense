# Whole-pipeline development study

This study investigates training objectives and feature redundancy after the preprocessing comparisons. It leaves the live predictor, cut-off, application policy and explanation artifacts unchanged. The separate training utility now protects existing outputs; that software fix is not a model-performance gain.

[Results and conclusions](../../reports/25_pipeline_review/pipeline_review.md) · [Full pipeline audit](../../reports/25_pipeline_review/pipeline_audit.md).

The [evidence index](../../reports/25_pipeline_review/evidence.md) links the figure, training and actual-terminal logs, 58 integrated checks, reconstruction and preservation receipts. The native capture did not show the new run reliably, so no new test screenshot is claimed.

All probabilities in this experiment concern records passing the fixed repayment rule. Failed-rule records have `riskstage_scored=False` and a blank/NaN probability, and are declined by that rule. They are not assigned an invented zero probability. Conditional experts trained on passers alone are research candidates whose narrower scope needs assessment before any change to the all-applicant application.

| File | Purpose |
| --- | --- |
| `models.py` | Nine fixed candidates: EBM regularisation/weighting 2×2, conditional EBM, raw-burden ablation and three logistic controls/treatments |
| `protocol.json` | Before-fit settings, populations, selection criteria and limits |
| `run.py` | Training-only preprocessing/weights, five outer and three inner folds, passer cut-offs and complete combined decisions |
| `verify.py` | Independent saved-result reconstruction; no fitting |
| `report.py` | Report and figure from saved evidence; no fitting |
| `results/fit_events.csv` | Parent and actual fitting-row hashes, conditional membership, medians, weights, terms, constraint checks and warnings |
| `results/inner_oof_predictions.csv` | All 19,200 inner appearances; genuine risk scores only for passers |
| `results/oof_predictions.csv` | All 4,800 records for each of ten procedures, including the rule-alone baseline |
| `results/inner_thresholds.csv` | Every training-only cut-off, negative denominator and allowance |
| `results/summary.csv` | Combined confusion counts, passer-only probability metrics, fold means/SDs and paired changes |
| `results/group_metrics.csv` | Sizes, denominators, full-policy outcomes and risk-stage results for all five audit attributes |
| `results/stress_results.csv` | Twenty-one fictional records under the fixed gate-first experimental workflow |
| `../../tests/test_pipeline_followup.py` | Training membership, weights, features, probability scopes and reserved-path isolation |
| `../../tests/test_final_training_outputs.py` | Refusal to overwrite existing model/seed/report outputs, paths, dates and report history |

From the project root with the existing environment activated:

```bash
python -m pytest -p no:cacheprovider tests/test_pipeline_followup.py tests/test_final_training_outputs.py tests/test_final_model.py -q
python -m experiments.pipeline_followup.verify
MPLCONFIGDIR=/tmp/creditsense-mpl python -m experiments.pipeline_followup.report
```

To refit the comparison, use a separate project copy with its recorded `experiments/pipeline_followup/results` omitted. Keep the original recorded results and live artifacts intact:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.pipeline_followup.run
```

The runner refuses an existing results directory. The protocol and source hashes identify the before-fit code. Verify and report commands operate on recorded results and do not perform another final-test evaluation or publish to GitHub.
