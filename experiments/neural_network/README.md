# Neural network benchmark

This is a separate development experiment. I compare a small neural network with the existing logistic regression and histogram gradient-boosting settings to see whether it offers a better balance of false flags and detected defaults. It does not replace the live app's model, cutoff or SHAP explanation.

## Run the experiment

From the CreditSense project root, with the project virtual environment active:

```bash
OMP_NUM_THREADS=1 MPLBACKEND=Agg python -m experiments.neural_network.run
```

The experiment uses the existing scikit-learn installation. It reads `data/processed/train.csv`; the reserved test split is excluded. The command writes its own results under this experiment's `results/` folder. It does not save a replacement fitted model.

## Comparison plan

The [protocol](protocol.json) was recorded before the new fits. The neural network has one hidden layer with eight tanh units, L2 regularisation of 1 and an L-BFGS solver. It has 393 fitted weights and biases for the current 47 transformed inputs. I assess training seeds 42, 43 and 44 separately, without choosing the best seed or combining their probabilities into an ensemble. This is a small declared configuration, not a search for the best neural architecture.

All five series use the same five outer folds and three inner folds. Preprocessing is fitted only on each fitting partition. Logistic regression and the neural networks use numeric scaling; boosting retains its established unscaled numeric setup. For each series, inner held-out scores set cutoffs for 5% and 2.5% false-positive allowances. The outer fit applies those cutoffs unchanged. The allowances remain exploratory targets rather than guarantees or agreed lending requirements.

The same 4,800 applicants appear in every seed's assessment. The seeds provide a limited check on training variability; they are not independent samples of applicants. The comparisons retain false flags, detected and missed defaults, probability metrics, calibration and errors across all five audit attributes. A convergence failure is recorded and stops the study as incomplete.

## Results and scope

The [results report](results/report.md) records every model and seed, both allowances, the chart and links to the supporting CSVs and provenance metadata. Earlier exploration used the same development sample, so these results remain development evidence. The final test evaluation is separate.

The run completed all 100 planned fits on 20 November without convergence warnings. At the primary inner allowance, the logistic comparator made 175 false flags and detected 474 defaults; boosting made 161 false flags and detected 505. The three network seeds made 94–106 false flags but detected only 250–286 defaults, missing substantially more observed defaults. Their average precision and Brier scores were also worse than both comparators. This fixed configuration therefore gives no clear reason to replace the current model. It does not establish that every neural-network configuration would perform the same way.

These counts use fold-specific inner-selected cutoffs, rather than the app's single 55.75% candidate. Each seed remains a separate assessment on the same 4,800 records.

A conventional neural network remains a benchmark under my chosen intrinsic-interpretability constraint. Using one in the final app would require reconsidering that choice and building a supported explanation path, matching references and applicant-notice checks. The existing app continues to use logistic regression and its linear SHAP explanation.

## Method references

- [Scikit-learn 1.7 neural-network guidance](https://scikit-learn.org/1.7/modules/neural_networks_supervised.html)
- [MLPClassifier parameters](https://scikit-learn.org/1.7/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [Choosing decision thresholds](https://scikit-learn.org/1.7/modules/classification_threshold.html)
