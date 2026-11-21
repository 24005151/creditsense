# Neural tuning, calibration and additive boosting

I followed up the fixed neural-network benchmark with four limited checks:

1. Learning curves for the original eight-unit network and logistic regression.
2. Four neural settings: 4 or 8 hidden units, each with alpha=1 or alpha=10.
3. Sigmoid calibration of the fixed eight-unit, alpha=1 network.
4. An additive Explainable Boosting Machine with no interaction terms.

The [protocol](protocol.json) records the choices before the follow-up fits. The choices were informed by the earlier development results. The [results report](results/report.md) contains the outcomes, figures and links to the supporting tables.

I used the 4,800 development records with five outer and three inner folds. Settings and cutoffs were chosen within each outer training partition. Calibration wraps the whole input pipeline and has its own validation folds inside each fitting partition. The learning-curve subsets are nested and shared across seeds and models. All three neural training seeds are reported separately.

I kept the reserved final evaluation separate. This experiment does not save a replacement fitted model or change the live logistic app, provisional cutoff or SHAP reference. An alternative live model would need its own design justification and compatible explanation and notice checks.

## Reproducing the study

From the project root, using the project virtual environment:

```bash
python -m pip install -r requirements.txt -r requirements-experiments.txt
OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=2 MPLBACKEND=Agg python -m experiments.neural_followup.run
```

The command requires an empty results directory so an earlier run cannot be silently overwritten. To reproduce it after results are present, use a new directory:

```bash
OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=2 MPLBACKEND=Agg python -m experiments.neural_followup.run --output-dir /tmp/creditsense-followup-reproduction
```

The numerical limits are 5,000 iterations and 100,000 function evaluations for this study's neural fits. I increased these stopping limits before fitting to allow the smaller calibration and learning-curve subsets to converge. The remaining neural settings match the fixed benchmark. A convergence warning stops the study and records an incomplete run rather than silently accepting it. More iterations do not by themselves establish better generalisation.

The metadata records the input, protocol, source and output hashes, dependency versions and actual model-fit counts, including calibration's internal clones. The EBM receives the same 47 transformed inputs without scaling. Its additivity applies to those inputs, which include ratios combining original fields.

Previous experiments used this development sample. Outer-fold results from this follow-up therefore support development decisions; they are not an untouched final performance estimate. Neither the 5% nor 2.5% inner false-positive allowance guarantees the error rate on future applications.

Method references: [scikit-learn neural networks](https://scikit-learn.org/1.7/modules/neural_networks_supervised.html), [probability calibration](https://scikit-learn.org/1.7/modules/calibration.html), [InterpretML EBM](https://interpret.ml/docs/ebm.html).
