"""Render saved experiment tables and figures; this command does not fit a model."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.config import ROOT

RESULTS = ROOT / 'experiments/income_loan_followup/results'
REPORTS = ROOT / 'reports/23_model_followup'
LABELS = {
    'logistic_current': 'Logistic: existing inputs',
    'logistic_cashflow': 'Logistic: + cashflow',
    'tree_cashflow': 'Shallow tree: + cashflow',
    'forest_cashflow': 'Random forest: + cashflow',
    'hist_cashflow': 'Histogram boosting: + cashflow',
    'hist_monotone_cashflow': 'Monotone histogram boosting',
    'hist_additive_monotone_cashflow': 'Additive monotone histogram boosting',
    'ebm_current': 'EBM control: existing inputs',
    'ebm_cashflow': 'EBM: + cashflow',
    'ebm_regularised_cashflow': 'Regularised EBM: + cashflow',
    'mlp_cashflow_42': 'Neural network: seed 42',
    'mlp_cashflow_43': 'Neural network: seed 43',
    'mlp_cashflow_44': 'Neural network: seed 44',
    'mlp_seed_ensemble': 'Neural network: mean of three seeds',
    'ebm_inner_selected': 'EBM configuration selected in inner folds',
    'majority_approve_all': 'Always approve predictor + repayment rule',
}


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                      *['| ' + ' | '.join(str(value) for value in row) + ' |' for row in rows]])


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    figures = REPORTS / 'figures'
    figures.mkdir(exist_ok=True)
    summary = pd.read_csv(RESULTS / 'summary.csv')
    folds = pd.read_csv(RESULTS / 'fold_metrics.csv')
    stress = pd.read_csv(RESULTS / 'stress_results.csv')
    groups = pd.read_csv(RESULTS / 'group_metrics.csv')
    diagnostics = pd.read_csv(RESULTS / 'current_ebm_cutoff_diagnostics.csv', float_precision='round_trip')
    metadata = json.loads((RESULTS / 'metadata.json').read_text())
    verification = json.loads((RESULTS / 'verification.json').read_text())
    assert verification['passed']
    primary = summary.loc[summary.regime.eq('passer_1pct') & summary.policy.eq('combined_application')]
    indexed = primary.set_index('candidate')
    rows = [[LABELS[r.candidate], r.tp, r.fp, r.fn, f'{r.recall:.2%}',
             f'{r.false_positive_rate:.2%}',
             f'{r.average_precision:.4f} ({r.average_precision_fold_std:.4f})']
            for r in primary.itertuples()]
    comparison = table(['Procedure', 'Defaults detected', 'False flags', 'Defaults missed',
                        'Recall', 'FPR', 'Pooled AP (fold SD)'], rows)
    fold_summary = table(['Procedure', 'TP fold mean ± SD', 'FP fold mean ± SD', 'AP fold mean ± SD'], [
        [LABELS[r.candidate], f'{r.tp_fold_mean:.1f} ± {r.tp_fold_std:.2f}',
         f'{r.fp_fold_mean:.1f} ± {r.fp_fold_std:.2f}',
         f'{r.average_precision_fold_mean:.4f} ± {r.average_precision_fold_std:.4f}']
        for r in primary.itertuples()
    ])
    fold_table = table(['Outer fold', 'Logistic TP', 'EBM TP', 'TP difference',
                        'Logistic FP', 'EBM FP', 'FP difference'], [
        [fold, int(l.tp), int(e.tp), int(l.tp-e.tp), int(l.fp), int(e.fp), int(l.fp-e.fp)]
        for fold in range(1, 6)
        for l in [folds.loc[folds.candidate.eq('logistic_current') & folds.fold.eq(fold)
                           & folds.regime.eq('passer_1pct') & folds.policy.eq('combined_application')].iloc[0]]
        for e in [folds.loc[folds.candidate.eq('ebm_current') & folds.fold.eq(fold)
                           & folds.regime.eq('passer_1pct') & folds.policy.eq('combined_application')].iloc[0]]
    ])
    alternatives = summary.loc[summary.candidate.isin(['logistic_current', 'ebm_current', 'mlp_seed_ensemble'])
                               & summary.policy.eq('combined_application')]
    alternate_table = table(['Procedure', 'Inner threshold rule', 'Detected defaults', 'False flags'], [
        [LABELS[r.candidate], r.regime, r.tp, r.fp] for r in alternatives.itertuples()
    ])
    subgroup = groups.loc[groups.candidate.isin(['logistic_current', 'ebm_current'])
                          & groups.regime.eq('passer_1pct') & groups.policy.eq('combined_application')
                          & groups.attribute.isin(['sex', 'housing_status'])]
    group_table = table(['Procedure', 'Group', 'Applicants', 'Defaults', 'Non-defaults', 'FP', 'FPR', 'FNR'], [
        [LABELS[r.candidate], r.group, r.applicants, r.defaults, r.non_defaults, r.fp,
         f'{r.false_positive_rate:.2%}', f'{r.false_negative_rate:.2%}'] for r in subgroup.itertuples()
    ])
    stress_table = table(['Procedure', 'Model-only approvals / 30', 'Combined approvals / 30'], [
        [LABELS[name], int((~block.model_decline).sum()), int((~block.application_decline).sum())]
        for name, block in stress.loc[stress.regime.eq('passer_1pct') & stress.kind.eq('million_regression')].groupby('candidate')
    ])
    no_loss = diagnostics.loc[diagnostics.defaults_lost.eq(0)].sort_values(['fp', 'cutoff']).iloc[0]

    # Plot all procedures, rather than selecting only favourable comparisons.
    fig, ax = plt.subplots(figsize=(11, 6.5), layout='constrained')
    for r in primary.itertuples():
        colour = '#136f63' if r.candidate.startswith('logistic') else '#b05319' if r.candidate.startswith('ebm') else '#596a89'
        ax.scatter(r.fp, r.tp, color=colour, s=48)
    annotations = {
        'logistic_current': (9, 14), 'ebm_current': (8, -18),
        'mlp_seed_ensemble': (8, 9), 'hist_cashflow': (-142, -15),
        'majority_approve_all': (12, 0),
    }
    for name, offset in annotations.items():
        r = indexed.loc[name]
        ax.annotate(LABELS[name], (r.fp, r.tp), xytext=offset, textcoords='offset points',
                    fontsize=9, arrowprops=dict(arrowstyle='-', color='#777777'))
    ax.axvline(681, color='#b02a37', linestyle='--', linewidth=1.2,
               label='681 false flags imposed by unchanged repayment rule')
    ax.set(xlabel='Recorded non-defaults declined (fewer is better)',
           ylabel='Recorded defaults detected (more is better)', xlim=(678, 730), ylim=(773, 839),
           title='Development comparison with the same repayment rule\nFive outer folds; primary 1% inner allowance among rule passers')
    ax.grid(alpha=.17)
    ax.legend(loc='lower right', fontsize=9)
    fig.savefig(figures / 'primary_operating_points.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
    names = ['logistic_current', 'ebm_current', 'mlp_seed_ensemble']
    colours = ['#136f63', '#b05319', '#596a89']
    for name, colour in zip(names, colours):
        block = folds.loc[folds.candidate.eq(name) & folds.regime.eq('passer_1pct')
                          & folds.policy.eq('combined_application')].sort_values('fold')
        axes[0].plot(block.fold, block.tp, 'o-', label=LABELS[name], color=colour)
        axes[1].plot(block.fold, block.fp, 'o-', label=LABELS[name], color=colour)
    axes[0].set(ylabel='Defaults detected per 960 held-out rows', title='Default detections vary by fold')
    axes[1].set(ylabel='False flags per 960 held-out rows', title='False flags vary by fold')
    for ax in axes:
        ax.set(xlabel='Outer fold', xticks=range(1, 6))
        ax.grid(alpha=.17)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=1, fontsize=9)
    fig.savefig(figures / 'outer_fold_comparison.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5), layout='constrained')
    show = diagnostics.loc[diagnostics.false_flags_removed.le(23)]
    ax.step(show.fp, show.tp, where='post', color='#b05319', label='Raise current EBM cut-off; repayment rule fixed')
    ax.scatter([704, no_loss.fp, 681], [810, no_loss.tp, 779], color=['#222222', '#136f63', '#596a89'], zorder=3)
    ax.annotate('Current: 810 / 704', (704, 810), xytext=(-130, 12), textcoords='offset points')
    ax.annotate('Exploratory: 810 / 703', (no_loss.fp, no_loss.tp), xytext=(-165, -25), textcoords='offset points')
    ax.annotate('Rule alone: 779 / 681', (681, 779), xytext=(14, 0), textcoords='offset points')
    ax.set(xlabel='Recorded non-defaults declined', ylabel='Recorded defaults detected',
           title='Raising the existing cut-off has limited scope\nPost-run exploration of reused development predictions; no deployment',
           xlim=(679, 706), ylim=(775, 814))
    ax.grid(alpha=.17)
    ax.legend(loc='lower right', fontsize=9)
    fig.savefig(figures / 'current_cutoff_tradeoff.png', dpi=180)
    plt.close(fig)

    text = f'''# Income, loan size and false flags: development follow-up

27 November 2026. The live application, saved predictor, cut-off, explanation references and GitHub were left unchanged. This is subsequent development after the earlier frozen-model reserved evaluation, not another independent final test.

## What the results mean

The repayment rule is now the main source of default-label false flags. It declines **681 recorded non-defaults** before any classifier is considered. The current combined application declines 704 non-defaults, so replacing or retuning only the predictor could remove **at most 23** of those false flags while preserving this rule. That upper bound says nothing about how many defaults would then be missed.

In the primary controlled comparison, logistic regression with the existing inputs detected **829 defaults with 706 false flags**, compared with **822 / 711** for the EBM control. This is a useful candidate for further assessment, not a confirmed replacement. The result depends on the operating point; individual decisions and group errors still change. The neural ensemble ranked records best by pooled average precision (**0.6905**), but did not give the best primary detection/false-flag trade-off and falls outside the current intrinsic-interpretability constraint.

Adding the two cashflow features did not improve the EBM's ranking: pooled AP changed from **0.6788 to 0.6752**. The more regularised EBM and inner-selected EBM procedure also gave no primary improvement. These negative results are retained.

## Repayment rule and error definitions

The current rule declines when `monthly_expenses + loan_amount / term >= annual_income / 12`, including equality. It is a necessary arithmetic lower bound, not a complete affordability assessment. Income is gross and repayment is principal only; tax, interest, fees and incomplete debt-service information remain missing. Passing it does not establish that a loan is affordable. A synthetic `default_within_24m = 0` label does not establish full repayment or genuine affordability either.

Of the 4,800 development records, 1,226 have a default label and 3,574 do not. The rule alone declines 1,460: **779 defaults and 681 non-defaults**. The combined policy therefore has a minimum possible default-label FPR of **681 / 3,574 = 19.05%**, regardless of classifier. A 5% overall false-positive allowance is impossible with this fixed rule. This is a policy/data mismatch to explain, not a reason to quietly relax the rule to fit the labels.

The current saved EBM at its fixed cut-off gives **810 TP, 704 FP, 416 FN and 2,870 TN** when combined with the rule. Its model-only development result remains **511 TP / 178 FP**. Only 23 non-default declines are model additions among rule passers, alongside 31 additional detected defaults. These are different questions from the model-only reserved result; the later combined policy has no independent final-test estimate.

## Comparison design

The same stratified five outer folds (seed 42) were used for every procedure. Every preprocessing median, scale, fitted estimator, EBM configuration choice and cut-off was learned within each outer training partition. Three inner folds (seed 42 + outer fold) supplied training-only predictions for selection. There were **{metadata['base_fits']} base fits**, with no fitting warnings. The EBM control reproduced the earlier outer-fold probabilities to a maximum absolute difference of **{metadata['baseline_probability_max_error']:.3g}**.

The 13 fixed candidates cover logistic regression, a depth-three tree, random forest, histogram boosting with and without directional constraints/interactions, three EBM configurations and three fixed neural seeds. Three additional procedures use a fixed equal-weight neural ensemble, an EBM choice made in inner folds, and an always-approve predictor. Full estimator settings are in [models.py](../../experiments/income_loan_followup/models.py); the protocol and training-source hashes were recorded before fitting in [run_started.json](../../experiments/income_loan_followup/results/run_started.json).

Existing variants have 48 transformed inputs. Cashflow variants have 50, adding `(expenses + principal/term) / (annual income/12)` and `annual income/12 - expenses - principal/term`. They use information available at application time; no missing APR, tax or verified net-income value was invented. Comparisons between a current variant and its cashflow counterpart isolate those additions. Comparisons between estimator families are complete procedure benchmarks, not single-parameter causal experiments.

The **primary** inner allowance is at most 1% extra non-default flags among records passing the rule. Secondary checks use 0.5% among passers, or the earlier 5% model-only allowance over all non-defaults. An inner allowance is a training selection rule, not a guaranteed rate in outer folds or future use. Fold-specific cut-offs are experimental and do not replace the app's single frozen cut-off. Ties can make a no-model-declines cut-off necessary for the shallow tree.

The 1% and 0.5% values are deliberately restrictive development scenarios for additional model declines, not validated lender risk limits. No monetary false-decline/default cost model, verified affordability outcome or agreed operational allowance was supplied. Selecting a final allowance would require those priorities to be justified rather than treating the best observed total as the business objective.

All five audit attributes and the ID are excluded from fitting. Audit columns are retained for group analysis. Preprocessing is fitted afresh in every partition. Saved inner-budget records, fit-row hashes, outer predictions, fold metrics and group metrics are retained. The verifier reconstructs the fold memberships and metrics without fitting; reproducing every inner probability requires rerunning the study.

## Primary results

Every row below uses the same rule and threshold-selection regime. TP means labelled defaults declined; FP means recorded non-defaults declined. The naive predictor alone would decline nobody; its combined row is therefore the rule alone. AP describes the predictor's ranking, not a probability produced by the combined binary rule. The AP in the final column is pooled outer-fold AP; the parenthesis is the SD of the five fold APs, not a confidence interval.

{comparison}

Each outer fold contains 960 held-out records. The corresponding fold means and sample SDs are below. Mean fold AP and pooled AP are different summaries; each is labelled. The CSV also records fold recall/FPR/Brier means and SDs, plus paired differences from the EBM control.

{fold_summary}

These are descriptive measures: outer training sets overlap, the data is reused for development, and many candidates were examined. They do not establish a statistically certain or future improvement.

![Primary operating points](figures/primary_operating_points.png)

## Does logistic regression improve every applicant's outcome?

No. Compared with the EBM control under the primary procedure, logistic removes 17 EBM false flags but introduces 12 different ones. It detects 15 defaults missed by EBM, while missing eight defaults that EBM detected. Net totals improve by seven detections and five false flags, but **52 applicant decisions change**. Reducing false flags cannot mean that no applicant decisions change.

{fold_table}

The paired per-fold TP difference has mean +1.4 and SD 1.67; the FP difference has mean -1.0 and SD 2.12. In two folds logistic creates an extra false flag. Neither model dominates for every group or every individual. The simpler model deserves discussion under the assessment guidance, but the small effects and changed development procedure do not justify silently swapping the final application.

![Fold variation](figures/outer_fold_comparison.png)

## Sensitivity to the inner allowance

`model_5pct` limits model-only inner false flags over all non-defaults. `passer_1pct` and `passer_0_5pct` limit extra inner flags only among rule passers. Their combined rates must not be described as 5%, 1% or 0.5% overall.

{alternate_table}

The current app's **810 / 704** uses one previously selected pooled-development cut-off. It is a descriptive reference, not an identically nested comparison with these rows. The primary EBM control is **822 / 711**, rather than 810 / 704. This scope difference must remain visible when discussing a prospective replacement.

## Can the current EBM cut-off remove false flags without losing detections?

An additional **post-run exploratory** check held the saved current EBM probabilities and repayment rule fixed, then inspected higher cut-offs. On these reused development predictions, **{no_loss.cutoff:.17g}** gives **{int(no_loss.tp)} TP / {int(no_loss.fp)} FP**: one fewer false flag with the same 810 detections. The live cut-off remains **0.5499752098111433**.

This one-record gap was found after looking at outcomes. It is not independently validated and does not guarantee no additional missed defaults on future applications. More substantial reductions lose detections: around 0.575742 there are 808 detections and 700 false flags. Removing all 23 model-added false flags would leave the rule alone at 779 / 681. Raising the cut-off cannot recover the 681 non-defaults already declined by the rule.

![Current cut-off trade-off](figures/current_cutoff_tradeoff.png)

## Low-income / very-large-loan behaviour

The stress set includes £13,000 annual income with a £1,000,000 loan at all six supported terms, an exact repayment boundary, a £1 annual-income change across that boundary, expenses exhausting income, and loan-size sweeps at two incomes. There are 21 fictional records per outer model. These have no outcome labels and are behaviour checks, not measures of accuracy. The count of 30 below is six terms across five fitted outer models, not 30 independent applicants.

{stress_table}

All 5,040 stress procedure/regime combinations obey the unchanged gate; no rule failure is approved. The equality case declines and the £1 extra-income case passes the gate. Its eventual model decision may still be a decline. Some standalone models, including the EBM, still approve all 30 very-large-loan configurations under the primary cut-off. Their probabilities must not be treated as validated extrapolations. Directional terms and more engineered features do not remove this limitation; the deterministic rule remains separate and its reason needs explaining separately from SHAP.

## Group consequences

The complete [group CSV](../../experiments/income_loan_followup/results/group_metrics.csv) includes all five audit attributes: age bands, sex, marital status, residency status and housing status. It records group sizes, class denominators, default and decline rates, FPR, FNR, fixed-prediction Wilson FPR intervals and a warning when either class has fewer than 50 records. Selected primary comparisons follow.

{group_table}

For renters, logistic's FPR is slightly higher than the EBM control despite the better overall total. Large housing differences remain under both models. The rule alone already declines 551 / 1,443 renting non-defaults (38.18%), compared with 63 / 1,230 for mortgage holders (5.12%). Excluding audit attributes does not eliminate proxy effects or make the policy fair. This study provides no new intersectional analysis; the current-policy sex-by-housing analysis remains in [study 22](../22_feedback/application_policy_intersections.csv). Group comparisons are exploratory, small classes are uncertain, labels are synthetic, and the intervals omit fitting/selection uncertainty. These findings do not establish legal compliance.

## A current failure to demonstrate

[APP-005602](../../experiments/income_loan_followup/results/current_bad_case.md) is a development non-default that passes the repayment rule but is declined by both its outer model and the current saved full-development model. Its 20 inputs, current notice and technical explanation are saved separately. The outer prediction and full-development app score differ and must be labelled honestly. This supplies a current failure example; the previously fixed million-pound approval should be shown as a resolved boundary problem, not as the only remaining error.

## Conclusion and next decision

Retain the current application while reviewing the evidence. The EBM cashflow and regularisation changes did not improve the primary results. Logistic is the strongest simple alternative for the new primary operating point; the neural ensemble is a ranking benchmark. No replacement can solve the dominant rule-imposed false flags by itself, and none has a new independent final evaluation.

A justified next release would need an explicit choice of what default risk and affordability each mean, an agreed operating objective, a frozen candidate and cut-off, matching model/SHAP/LIME references, renewed group and input checks, and a transparent validation plan acknowledging that the original reserved sample has already been used. It must not re-use that sample and describe the result as a new untouched final test. The experiment is evidence for this decision, not authority to weaken repayment protection or deploy a new model.

## Files and reproduction

See the [experiment README](../../experiments/income_loan_followup/README.md) for commands and file purposes. [Verification](../../experiments/income_loan_followup/results/verification.json) checks {verification['fitting_events_checked']} fit memberships, {verification['prediction_rows_checked']:,} predictions, {verification['summary_rows_checked']} summaries, {verification['fold_rows_checked']} fold rows, {verification['group_rows_checked']:,} group rows and {verification['stress_rows_checked']:,} stress rows. These are checks of experiment implementation and arithmetic, not predictive successes.

The estimator options follow the [scikit-learn 1.7 histogram-boosting documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) and [InterpretML EBM API](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html). Intrinsic interpretability here concerns readability of the fitted function in transformed inputs; monotonic terms alone do not prove every raw-input behaviour or legal compliance.
'''
    (REPORTS / 'model_followup.md').write_text(text)
    print(primary[['candidate', 'tp', 'fp', 'fn', 'recall', 'false_positive_rate', 'average_precision']].to_string(index=False))
    print('\nSaved development report and three figures. No model fitting or application changes.')


if __name__ == '__main__':
    main()
