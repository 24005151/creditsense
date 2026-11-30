# Three checks against the assessment guidance

I read the COM300 assessment guidance against the project and ran three checks it prompts that the earlier studies did not cover.
All use saved development out-of-fold scores only. Nothing is refitted, the reserved split is not read, the frozen cut-off is not
changed, and I adopt nothing from the results.

1. Is the EBM's lead over logistic regression larger than fold-to-fold variation? (guidance step 4: prefer the simpler model if not)
   I compare the EBM with logistic regression and three unconstrained models on the same five folds, as paired differences.
2. What would the five audit attributes add if they were allowed into the model? (steps 2 and 7: include or exclude, argued)
   I add them one at a time and all together as a small correction on the model's own score, fitted on four folds and scored on
   the fifth. This estimates the gain; it is not a refit of the EBM with those inputs.
3. Does a missing value tell you anything? (step 2: savings balance and years at current address)
   I compare default rates for applicants with and without a missing value and check the model's predicted rate for the missing group.

The three checks were first run interactively on 27 November 2026 and then saved as this script. The script stops unless it
reproduces those numbers, and `protocol.json` records this.

Run from the project root:

```
python -m experiments.guidance_checks.run
python -m pytest tests/test_guidance_checks_experiment.py -q
```

The run refuses to overwrite existing results. Start with `results/report.md`.
