"""Produce a report and figure from saved results, without fitting a predictor."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.config import ID_COL, ROOT, TARGET

RESULTS = ROOT/'experiments/ebm_preprocessing/results'
REPORTS = ROOT/'reports/24_preprocessing_check'
LABELS = {'baseline': 'Current EBM control', 'missing_flags': 'Add missing-value flags',
          'native_missing': 'Native missing-value bins', 'native_categories': 'Native categories',
          'native_categories_flags': 'Native categories + missing flags',
          'ordinal_both': 'Ordinal scores + off-scale flags'}


def markdown_table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |',
                      *['| '+' | '.join(str(value) for value in row)+' |' for row in rows]])


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS/'figures').mkdir(exist_ok=True)
    summary = pd.read_csv(RESULTS/'summary.csv')
    predictions = pd.read_csv(RESULTS/'oof_predictions.csv', float_precision='round_trip')
    groups = pd.read_csv(RESULTS/'group_metrics.csv')
    fits = pd.read_csv(RESULTS/'fit_events.csv')
    metadata = json.loads((RESULTS/'metadata.json').read_text())
    verification = json.loads((RESULTS/'verification.json').read_text())
    assert verification['passed']
    primary = summary.loc[summary.policy.eq('combined_application') & summary.regime.eq('passer_1pct')].copy()
    baseline = primary.loc[primary.candidate.eq('baseline')].iloc[0]
    primary['tp_delta'] = primary.tp-baseline.tp
    primary['fp_delta'] = primary.fp-baseline.fp
    rows = [[LABELS[r.candidate], r.tp, r.fp, r.fn, f'{r.tp_delta:+d}', f'{r.fp_delta:+d}',
             f'{r.average_precision:.4f}', f'{r.brier_score:.4f}'] for r in primary.itertuples()]
    primary_table = markdown_table(['Variant', 'Defaults detected', 'False flags', 'Defaults missed',
                                    'TP change', 'FP change', 'AP', 'Brier'], rows)
    folds_table = markdown_table(['Variant', 'TP fold mean ± SD', 'FP fold mean ± SD', 'AP fold mean ± SD'], [
        [LABELS[r.candidate], f'{r.tp_fold_mean:.1f} ± {r.tp_fold_std:.2f}',
         f'{r.fp_fold_mean:.1f} ± {r.fp_fold_std:.2f}',
         f'{r.average_precision_fold_mean:.4f} ± {r.average_precision_fold_std:.4f}'] for r in primary.itertuples()
    ])
    sensitivity = summary.loc[summary.policy.eq('combined_application') & summary.regime.eq('passer_0_5pct')]
    secondary_table = markdown_table(['Variant', 'Defaults detected', 'False flags', 'AP'], [
        [LABELS[r.candidate], r.tp, r.fp, f'{r.average_precision:.4f}'] for r in sensitivity.itertuples()
    ])
    pooled = predictions.set_index(['candidate', ID_COL])
    old = pooled.loc['baseline']
    reclass_rows = []
    for name in LABELS:
        if name == 'baseline':
            continue
        new = pooled.loc[name].loc[old.index]
        y = old[TARGET]
        old_flag = old.passer_1pct_combined_flag.eq(1)
        new_flag = new.passer_1pct_combined_flag.eq(1)
        removed = int((old_flag & ~new_flag & y.eq(0)).sum())
        added = int((~old_flag & new_flag & y.eq(0)).sum())
        gained = int((~old_flag & new_flag & y.eq(1)).sum())
        lost = int((old_flag & ~new_flag & y.eq(1)).sum())
        reclass_rows.append([LABELS[name], removed, added, gained, lost, removed+added+gained+lost])
    reclass_table = markdown_table(['Variant', 'Old FP removed', 'New FP introduced',
                                    'Extra defaults detected', 'Old detections lost', 'Decisions changed'], reclass_rows)
    pd.DataFrame(reclass_rows, columns=['variant', 'false_flags_removed', 'false_flags_added',
                                     'detections_added', 'detections_lost', 'decisions_changed']).to_csv(RESULTS/'individual_changes.csv', index=False)
    group_rows = []
    for name in LABELS:
        block = groups.loc[groups.candidate.eq(name) & groups.regime.eq('passer_1pct')
                           & groups.policy.eq('combined_application')].set_index(['attribute', 'group'])
        female = block.loc[('sex', 'Female')]
        male = block.loc[('sex', 'Male')]
        rent = block.loc[('housing_status', 'Renting')]
        mortgage = block.loc[('housing_status', 'Mortgage')]
        group_rows.append([LABELS[name], f'{female.false_positive_rate:.2%}', f'{male.false_positive_rate:.2%}',
                           f'{rent.false_positive_rate:.2%}', f'{mortgage.false_positive_rate:.2%}',
                           f'{rent.false_negative_rate:.2%}', f'{mortgage.false_negative_rate:.2%}'])
    group_table = markdown_table(['Variant', 'Female FPR', 'Male FPR', 'Renting FPR', 'Mortgage FPR',
                                  'Renting FNR', 'Mortgage FNR'], group_rows)
    alternatives = primary.loc[~primary.candidate.eq('baseline')]
    qualifying = alternatives.loc[alternatives.tp.ge(baseline.tp) & alternatives.fp.lt(baseline.fp)]
    finding = ('No tested preprocessing change reduced primary false flags while maintaining the baseline detection count.'
               if qualifying.empty else
               'The following changes reduced primary false flags while retaining at least the baseline detection count on this development run: '
               +'; '.join(f"{LABELS[r.candidate]} ({r.tp} detected defaults / {r.fp} false flags)" for r in qualifying.itertuples())+'.')

    fig, ax = plt.subplots(figsize=(11, 6), layout='constrained')
    ypos = np.arange(len(alternatives))
    ax.barh(ypos-.17, alternatives.tp_delta, height=.32, label='Change in defaults detected: positive is better', color='#136f63')
    ax.barh(ypos+.17, alternatives.fp_delta, height=.32, label='Change in false flags: negative is better', color='#b05319')
    for i, row in enumerate(alternatives.itertuples()):
        for offset, value in [(-.17, row.tp_delta), (.17, row.fp_delta)]:
            ax.annotate(f'{value:+d}', (value, i+offset), xytext=(4 if value >= 0 else -4, 0),
                        textcoords='offset points', ha='left' if value >= 0 else 'right', va='center', fontsize=10)
    ax.axvline(0, color='#333333', linewidth=1)
    ax.set(yticks=ypos, yticklabels=[LABELS[name] for name in alternatives.candidate],
           xlabel='Difference from the current EBM control across 4,800 development records',
           title='Does changing EBM preprocessing improve the error trade-off?\nSame folds, repayment rule and primary inner 1% passer allowance')
    ax.invert_yaxis()
    low = min(alternatives.tp_delta.min(), alternatives.fp_delta.min(), 0)
    high = max(alternatives.tp_delta.max(), alternatives.fp_delta.max(), 0)
    ax.set_xlim(low-4, high+4)
    ax.grid(axis='x', alpha=.17)
    fig.legend(*ax.get_legend_handles_labels(), loc='outside lower center', fontsize=9)
    fig.savefig(REPORTS/'figures/preprocessing_differences.png', dpi=180)
    plt.close(fig)

    text = f'''# EBM preprocessing and false flags

27 November 2026. This is a separate development experiment. The live app, saved model, cut-off and explanation references were left unchanged, and nothing was uploaded to GitHub. The reserved test and full raw application CSV were excluded from the fitting copy and were not used by this experiment.

## Answer

{finding}

The small primary gains did not persist at the stricter allowance. Native missing bins gave **804 detections / 692 false flags**, compared with the control's **804 / 691**; ordinal scores gave **804 / 697**. Missing-value flags changed neither primary nor secondary decisions. No tested representation improved pooled average precision over the current EBM control. There is no consistent benefit here that justifies replacing the live preprocessing.

These comparisons use cut-offs selected inside each outer training partition. Their **current EBM control is 822 detections / 711 false flags**, matching the previous controlled study. The deployed predictor with its single saved cut-off plus the repayment rule remains **810 / 704** on development data. These scopes must not be mixed when claiming an improvement.

Preprocessing cannot remove the **681 non-default declines imposed by the unchanged repayment rule**. At most 23 of the current app's 704 default-label false flags are additional model declines. That upper bound is not a promise that all 23 can be removed without missing defaults. A non-default-within-24-months label does not prove affordability or full repayment.

## What was checked in the existing code

| Check | Evidence | Finding |
| --- | --- | --- |
| Savings blanks and genuine zeros | `src/core/preprocessing.py`, `ApplicationFeatures.fit/transform` | Median learned from observed account-holder balances inside each fitting partition; no-account zero stays zero. |
| Address-tenure blanks | `build_preprocessor` numeric pipeline | Median learned inside the fitted pipeline, not before cross-validation. |
| Income ratios | `ApplicationFeatures.transform`, `src/model/final_model.py::AffordabilityFeatures` | Debt uses annual income; monthly expenses and principal repayments use monthly income. No annual/monthly mismatch found. |
| Structural zeros | `_validate_inputs` | Unemployed job tenure and no-account savings are checked separately from missing data. |
| Categories | `CATEGORIES`, `OneHotEncoder` | Allowed levels fixed from the dictionary; off-scale categories remain distinguishable. One-hot encoding is a deliberate representation, not an ordinal-coding bug. |
| Scaling | `build_final_pipeline` | Scaling disabled for EBM; retained inside fitting partitions for the earlier logistic pipeline. |
| Leakage and protected inputs | `select_model_inputs` and fit logs | ID, target and all five audit attributes excluded from model inputs. Every learned preprocessing statistic uses fitting rows only. |
| Invalid counts and booleans | `src/model/predict_applicant.py::_prepare_record`, `src/model/assess_final.py::assess` | The actual application rejects fractional counts and Yes/No numeric values. Four boundary records were checked and rejected. Direct pipeline callers must still respect the schema; a raw-validator acceptance is not evidence that the customer app accepts that record. |

No existing preprocessing coding error was found that explains the current false flags. This is a source/test review, not a proof that the synthetic data or every possible input is error-free.

## Is median filling causing the current false flags?

The saved current outer predictions were joined to development rows by ID at the unchanged app cut-off:

| Population | Records | Missing savings | Missing address | Either missing |
| --- | ---: | ---: | ---: | ---: |
| All recorded non-defaults | 3,574 | 160 | 105 | 259 |
| Model-only false flags | 178 | 4 | 4 | 8 |
| Model-added false flags among repayment-rule passers | 23 | 0 | 1 | 1 |
| Repayment-rule false flags | 681 | 23 | 19 | 41 |

Twenty-two of the 23 additional model false flags have neither missing field. Changing imputation may still alter learned curves and other decisions, but there is no evidence that a widespread median-filling error is the cause. The [missingness audit](../../experiments/ebm_preprocessing/results/current_missingness_audit.csv) and [application-boundary checks](../../experiments/ebm_preprocessing/results/validation_boundaries.json) retain the exact counts and messages.

## Controlled alternatives

| Variant | Transformed inputs | Change from the relevant control |
| --- | ---: | --- |
| Current EBM | 48 | Exact unchanged pipeline and EBM settings. |
| Missing-value flags | 50 | Add two 0/1 indicators before median filling; retain existing values and structural zeros. |
| Native missing-value bins | 48 | Keep genuine savings/address blanks for EBM's separate missing bins instead of replacing with medians. |
| Native categories | 23 | Pass six original categorical fields as nominal strings, replacing their one-hot groups. Keep numerical preparation and all six category meanings. |
| Native categories + missing flags | 25 | Add the same two flags to the native-category variant; together these complete a 2×2 comparison. |
| Ordinal scores + off-scale flags | 45 | Replace the two ordinal one-hot groups with the semantic scores and off-scale flags already defined in study 13. Other category groups stay one-hot. |

All variants retain the same original nine financial direction constraints and no interactions. Native categories remain unordered, including `No account` and `No credits taken`. The ordinal EBM variant learns nonlinear curves; it does **not** assume equal log-odds changes per step. No new direction constraint was added to its score/flag terms. Every fitted model passed the single-input-term and original-direction checks. The native-category representation also activates EBM's native categorical grouping/smoothing defaults, so its effects cannot be attributed to reducing the column count alone.

The [InterpretML API](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html) documents native nominal inputs, separate missing bins and post-fit monotonisation. Separate missing bins can overfit when missingness is rare. Missingness flags can encode collection practices or proxy information that later changes. Neither treatment is automatically superior. The [scikit-learn imputation documentation](https://scikit-learn.org/1.7/modules/impute.html) describes the median-and-indicator alternatives.

## Validation design

Six fixed variants used the same five stratified outer folds (seed 42) and three inner folds (seed 42 + outer-fold number). All medians, model fitting and cut-off selection occurred inside outer training partitions. Every outer validation row was excluded from all inner fits for its fold. There were **{metadata['fits']} base fits in {metadata['elapsed_seconds']:.1f} seconds**. Fitting warnings: **{int(fits.warnings.fillna('').ne('').sum())}**.

All 20 warning rows belong to native missing-value fits. InterpretML warns that its standard visualisations omit the missing bin; the bin's effect must be inspected explicitly in `term_scores_[term_index][0]`. These are retained warnings, not ignored training failures. Adoption would require displaying and explaining missing-bin contributions as well as rebuilding the reference artifacts. The one-record primary gain does not justify that change on the evidence here.

The primary inner cut-off allows at most 1% additional false flags among repayment-rule-passing non-defaults. A stricter 0.5% scenario is secondary; the earlier 5% model-only scenario is also saved. These are exploratory selection allowances, not agreed lender cost limits or guarantees about outer/future rates. The combined rule still has a 681/3,574 = 19.05% minimum development FPR. No model or rule was changed to make that floor disappear.

The protocol and source hashes were saved before fitting. Inner OOF probabilities are retained for all 19,200 outer-training appearances, alongside outer probabilities, medians, thresholds, group metrics and fitting-row hashes. The control's probabilities reproduced the prior study with maximum absolute difference **{metadata['baseline_max_probability_error']:.3g}**, and every control decision matched under all three regimes. This rules out a changed control procedure masquerading as a preprocessing gain.

## Primary results

Counts combine the five outer folds across 4,800 development records. TP is labelled defaults declined; FP is recorded non-defaults declined. AP and Brier describe predictor probabilities, not the separate binary rule. Higher AP and lower Brier are preferable, but do not replace the operating-point error counts.

{primary_table}

![Paired preprocessing changes](figures/preprocessing_differences.png)

Each fold contains 960 held-out rows. The following are means and sample SDs over those folds; they are descriptive spreads, not confidence intervals. Pooled AP above and mean fold AP below are different summaries.

{folds_table}

The full [summary CSV](../../experiments/ebm_preprocessing/results/summary.csv) also contains paired fold differences in TP, FP, recall, FPR, AP and Brier. Overlapping fitting partitions, repeated reuse of development data and examination of several variants limit any claim of a reliably better model.

## Stricter secondary allowance

{secondary_table}

The same fitted outer models supply the primary and secondary results. Changing the threshold allowance changes the trade-off, not the fitted representation. A variant that looks favourable at one allowance may lose detections or add false flags at another. The 5% model-only scenario is retained in the CSV; it must not be described as a 5% overall combined-policy FPR.

## Which individual decisions change?

Net totals can conceal errors moving between applicants. The primary paired decisions show:

{reclass_table}

Removing a false flag necessarily changes a decision for that record. A net increase in detections does not establish that no previously detected default is now missed. Any future replacement needs this distinction in the justification.

## Group consequences

Selected primary rates follow. Female/Male FPR denominators are 1,700/1,874 non-defaults; Renting/Mortgage FPR denominators are 1,443/1,230. Renting/Mortgage FNR denominators are 826/182 defaults. The [complete group CSV](../../experiments/ebm_preprocessing/results/group_metrics.csv) gives every group size, default/decline rates, FP/FN counts and denominators for all five audit attributes, Wilson FPR intervals and warnings below 50 per class.

{group_table}

Overall improvement does not establish improvement for every group. The repayment rule itself already produces large housing differences. Excluding protected inputs does not remove proxies. Small-group results and fixed-prediction intervals omit fitting and selection uncertainty; multiple group comparisons are exploratory. This experiment adds no new intersectional results and does not establish legal compliance.

## Repayment and boundary checks

All six variants were applied to the same 21 fictional stress records in each outer fold under all three regimes: £13,000 income/£1 million loans at six terms, exact equality, a £1 income change across equality, exhausted income and loan-size sweeps. The **1,890 procedure/regime/case results** contain no approval that bypasses a failed unchanged repayment rule. These have no outcome labels, so they are behaviour checks rather than accuracy measurements.

The lower bound remains expenses plus principal/term against gross monthly income. Passing it does not account fully for tax, interest, fees or verified existing commitments. Fitting a more flexible representation cannot create the missing affordability information or validate predictions far outside the observed loan range.

## Existing evidence and practical conclusion

Earlier log-savings, missing-flag and ordinal studies 09/13 were logistic-only. They showed small, inconsistent changes across allowances. Class weighting at a fixed 0.5 cut-off increased false flags substantially; it did not improve the matched-budget logistic result. The recent extra-cashflow/regularisation EBM comparisons also did not improve the primary operating point. Those histories are evidence against presenting a generic preprocessing technique as a guaranteed fix.

{finding}

However, those two one-record primary gains reverse at the stricter allowance, and every alternative has slightly lower pooled AP than the control. The evidence supports retaining the current preprocessing. Equal net detections for ordinal scores also hide two newly missed defaults offset by two newly detected defaults; native missing bins changed only one primary non-default decision in this run.

The current frozen EBM's separate post-run cut-off exploration removed only one false flag while retaining 810 detections on reused development scores; larger reductions lost detections. That exploratory result remains in [study 23](../23_model_followup/model_followup.md) and was not deployed.

Keep the live pipeline and explanations consistent while reviewing this evidence. If an alternative is later chosen, it requires a matching fitted artifact, cut-off, SHAP/LIME references, reason grouping, fairness checks and validation plan that acknowledges the original reserved sample has already been used. No result here is a new independent final evaluation. Further reduction of the rule-imposed declines requires a justified policy/data decision, not a preprocessing adjustment presented as an accuracy improvement.

## Reproduction and verification

[Experiment README](../../experiments/ebm_preprocessing/README.md) · [Training receipt](../../experiments/ebm_preprocessing/results/run_started.json) · [Metadata](../../experiments/ebm_preprocessing/results/metadata.json) · [Verification](../../experiments/ebm_preprocessing/results/verification.json) · [Focused software checks](../../experiments/ebm_preprocessing/results/software-tests.txt).

The 39 focused software tests cover the 27 existing preprocessing tests and 12 new representation/isolation tests. They do not measure predictive accuracy. Reconstructing saved results and checking software are separate from evaluating predictions on genuinely new applicants.
'''
    (REPORTS/'preprocessing_check.md').write_text(text)
    print(primary[['candidate', 'tp', 'fp', 'fn', 'tp_delta', 'fp_delta', 'average_precision']].to_string(index=False))
    print('\n'+finding)
    print('Report and figure saved; live app unchanged.')


if __name__ == '__main__':
    main()
