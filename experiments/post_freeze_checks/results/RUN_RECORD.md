# Post-freeze side experiments: run record

- Run finished: 03 December 2026 13:39; took 8.2 minutes.
- Fold splits: 42, 1, 2, 3, 4, 5 (42 = the project's usual folds).
- Python 3.12.2; scikit-learn 1.7.2, interpret-core 0.7.8, pandas 3.0.6, numpy 2.5.4.
- Data: data/processed/train.csv only (4,800 development rows). The reserved test set was not opened.
- Project files outside this folder unchanged: yes.

## Reports

- [exp0_baseline_check](exp0_baseline_check/report.md)
- [exp1_region_income](exp1_region_income/report.md)
- [exp2_feature_removal](exp2_feature_removal/report.md)
- [exp3_new_features](exp3_new_features/report.md)
- [exp4_combined_models](exp4_combined_models/report.md)
- [exp5_self_declared_fields](exp5_self_declared_fields/report.md) (run separately on 7 December 2026 with the same settings and fold splits)
- [exp6_renter_false_flags](exp6_renter_false_flags/report.md) (run separately on 7 December 2026 with the same settings and fold splits)
