"""Summarise the complete experimental decision pipeline without fitting or deploying."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.config import ID_COL, TARGET, ROOT

RESULTS = ROOT/'experiments/pipeline_followup/results'
REPORTS = ROOT/'reports/25_pipeline_review'
LABELS = {
    'ebm_all': 'EBM control', 'ebm_lambda5': 'EBM: lambda 5',
    'ebm_weight4': 'EBM: passer weights 4:1', 'ebm_lambda5_weight4': 'EBM: lambda 5 + weights',
    'ebm_passers_only': 'EBM: trained on passers', 'ebm_ratios_instead_of_raw': 'EBM: remove three raw burdens',
    'logistic_all': 'Logistic control', 'logistic_weight4': 'Logistic: passer weights 4:1',
    'logistic_passers_only': 'Logistic: trained on passers', 'rule_alone': 'Repayment rule alone',
}


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |',
                      *['| '+' | '.join(str(value) for value in row)+' |' for row in rows]])


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS/'figures').mkdir(exist_ok=True)
    summary = pd.read_csv(RESULTS/'summary.csv')
    folds = pd.read_csv(RESULTS/'fold_metrics.csv')
    predictions = pd.read_csv(RESULTS/'oof_predictions.csv', float_precision='round_trip')
    groups = pd.read_csv(RESULTS/'group_metrics.csv')
    fits = pd.read_csv(RESULTS/'fit_events.csv')
    meta = json.loads((RESULTS/'metadata.json').read_text())
    assert json.loads((RESULTS/'verification.json').read_text())['passed']
    primary = summary.loc[summary.regime.eq('passer_1pct')].copy()
    baseline = primary.loc[primary.candidate.eq('ebm_all')].iloc[0]
    primary_table = table(['Procedure', 'Defaults detected', 'False flags', 'Defaults missed',
                           'Extra TP after rule', 'Extra FP after rule', 'Passer AP', 'Passer Brier'], [
        [LABELS[r.candidate], r.tp, r.fp, r.fn, r.risk_tp, r.risk_fp,
         f'{r.risk_average_precision:.4f}', f'{r.risk_brier_score:.4f}'] for r in primary.itertuples()
    ])
    means = table(['Procedure', 'TP fold mean ± SD', 'FP fold mean ± SD', 'Passer AP fold mean ± SD'], [
        [LABELS[r.candidate], f'{r.tp_fold_mean:.1f} ± {r.tp_fold_std:.2f}', f'{r.fp_fold_mean:.1f} ± {r.fp_fold_std:.2f}',
         f'{r.risk_average_precision_fold_mean:.4f} ± {r.risk_average_precision_fold_std:.4f}'] for r in primary.itertuples()
    ])
    secondary = summary.loc[summary.regime.eq('passer_0_5pct')].set_index('candidate')
    strict_table = table(['Procedure', 'Defaults detected', 'False flags', 'Extra TP', 'Extra FP'], [
        [LABELS[name], int(r.tp), int(r.fp), int(r.risk_tp), int(r.risk_fp)] for name, r in secondary.iterrows()
    ])
    family_rows = []
    for r in primary.itertuples():
        if r.candidate in ('ebm_all', 'logistic_all', 'rule_alone'):
            continue
        control_name = 'logistic_all' if r.candidate.startswith('logistic') else 'ebm_all'
        control = primary.loc[primary.candidate.eq(control_name)].iloc[0]
        sr, sc = secondary.loc[r.candidate], secondary.loc[control_name]
        family_rows.append([r.candidate, control_name, int(r.tp-control.tp), int(r.fp-control.fp),
                            int(sr.tp-sc.tp), int(sr.fp-sc.fp)])
    family_table = table(['Procedure', 'Family control', 'Primary TP change', 'Primary FP change',
                          'Stricter TP change', 'Stricter FP change'], [
        [LABELS[name], LABELS[control], *values] for name, control, *values in family_rows
    ])
    pd.DataFrame(family_rows, columns=['candidate', 'control', 'primary_tp_delta', 'primary_fp_delta',
                                     'secondary_tp_delta', 'secondary_fp_delta']).to_csv(RESULTS/'family_comparison.csv', index=False)
    p = predictions.set_index(['candidate', ID_COL]); old = p.loc['ebm_all']
    changes = []
    flag = 'passer_1pct_combined_flag'
    for name in LABELS:
        if name == 'ebm_all':continue
        new = p.loc[name].loc[old.index]; y = old[TARGET]
        removed = int((old[flag].eq(1) & new[flag].eq(0) & y.eq(0)).sum())
        added = int((old[flag].eq(0) & new[flag].eq(1) & y.eq(0)).sum())
        gained = int((old[flag].eq(0) & new[flag].eq(1) & y.eq(1)).sum())
        lost = int((old[flag].eq(1) & new[flag].eq(0) & y.eq(1)).sum())
        changes.append([name, removed, added, gained, lost, removed+added+gained+lost])
    changes_table = table(['Procedure', 'Old FP removed', 'New FP', 'New detections', 'Old detections lost', 'Changed decisions'], [
        [LABELS[name], *values] for name, *values in changes
    ])
    pd.DataFrame(changes, columns=['candidate', 'false_flags_removed', 'false_flags_added',
                                  'detections_added', 'detections_lost', 'decisions_changed']).to_csv(RESULTS/'individual_changes.csv', index=False)
    group_rows = []
    for name in LABELS:
        block = groups.loc[groups.candidate.eq(name) & groups.regime.eq('passer_1pct')].set_index(['attribute', 'group'])
        group_rows.append([LABELS[name], *[f"{block.loc[(attribute, group), metric]:.2%}" for attribute, group, metric in [
            ('sex', 'Female', 'false_positive_rate'), ('sex', 'Male', 'false_positive_rate'),
            ('housing_status', 'Renting', 'false_positive_rate'), ('housing_status', 'Mortgage', 'false_positive_rate'),
            ('housing_status', 'Renting', 'false_negative_rate'), ('housing_status', 'Mortgage', 'false_negative_rate')]]])
    group_table = table(['Procedure', 'Female FPR', 'Male FPR', 'Renting FPR', 'Mortgage FPR', 'Renting FNR', 'Mortgage FNR'], group_rows)

    better = []
    robust = []
    for name, control, tp, fp, stp, sfp in family_rows:
        if tp >= 0 and fp < 0:
            better.append(f'{LABELS[name]} ({tp:+d} detections, {fp:+d} false flags versus {LABELS[control]})')
        if tp >= 0 and fp <= 0 and stp >= 0 and sfp <= 0 and (fp < 0 or sfp < 0):
            robust.append(LABELS[name])
    finding = ('No new candidate reduced primary false flags while retaining its own family control\'s detection total.' if not better else
               'Observed primary improvements against the corresponding family control: '+'; '.join(better)+'.')
    consistency = ('None of those comparisons retained a no-worse detection/false-flag trade-off against its own family control under both allowances.' if not robust else
                   'The following retained no-worse detection and false-flag totals versus their family controls at both allowances: '+', '.join(robust)+'. This remains descriptive reused-development evidence.')

    show = primary.loc[~primary.candidate.eq('ebm_all')].copy()
    show['dtp'], show['dfp'] = show.tp-baseline.tp, show.fp-baseline.fp
    fig, ax = plt.subplots(figsize=(11, 8), layout='constrained')
    ypos = np.arange(len(show))
    ax.barh(ypos-.17, show.dtp, .32, color='#136f63', label='Detected-default change: positive is better')
    ax.barh(ypos+.17, show.dfp, .32, color='#b05319', label='False-flag change: negative is better')
    for i, r in enumerate(show.itertuples()):
        for offset, value in [(-.17, r.dtp), (.17, r.dfp)]:
            ax.annotate(f'{value:+d}', (value, i+offset), xytext=(4 if value >= 0 else -4, 0),
                        textcoords='offset points', va='center', ha='left' if value >= 0 else 'right', fontsize=9)
    ax.axvline(0, color='#333333', linewidth=1)
    ax.set(yticks=ypos, yticklabels=[LABELS[name] for name in show.candidate],
           xlabel='Count difference from EBM control across 4,800 development records',
           title='Whole-pipeline development comparison\nFixed repayment rule; same outer folds and primary inner passer allowance')
    ax.invert_yaxis(); ax.grid(axis='x', alpha=.17)
    ax.set_xlim(min(show.dtp.min(), show.dfp.min(), 0)-5, max(show.dtp.max(), show.dfp.max(), 0)+5)
    fig.legend(*ax.get_legend_handles_labels(), loc='outside lower center', fontsize=9)
    fig.savefig(REPORTS/'figures/pipeline_comparison.png', dpi=180)
    plt.close(fig)

    text = f'''# Whole-pipeline development review

27 November 2026. The live app, saved predictor, cut-off and explanation references remain unchanged. The original reserved evaluation was not repeated. An offline training-output protection fix was implemented separately; it does not change predictions.

## Results and decision

{finding}

{consistency}

The most promising new EBM candidate gives passing applicants more fitting weight: **823 detected defaults / 705 false flags**, versus **822 / 711** for the EBM control. Passer AP rises from **0.3608 to 0.3727**, and passer Brier falls from **0.10165 to 0.10062**. At the stricter allowance it gives **807 / 692**, compared with **804 / 691**: three extra detections and one extra false flag. The primary gain is useful evidence, but not a consistent false-flag reduction at both operating points.

Those net primary improvements remove ten old false flags but introduce four others, and gain eight detections while losing seven earlier detections. The weighted logistic candidate gives 823/704, but its own unweighted control gives 829/706; two fewer false flags cost six detections. Counting false flags alone would hide that trade-off.

All results below are further development after prior model searches and the completed frozen-model reserved evaluation. They do not establish a new independently validated winner. The fixed repayment rule imposes **681 non-default declines** before any risk-stage contribution; none of these training changes can remove that floor while preserving the rule.

The full [pipeline audit](pipeline_audit.md) covers input validation, preprocessing, training, selection, explanations, customer notices and reproduction. The results here test the most useful remaining model hypotheses, rather than repeating the negative preprocessing trials.

## Why change the training objective?

The repayment rule already determines 1,460 of 4,800 development decisions. Of the remaining **3,340 passers**, 447 default and 2,893 do not: a **13.38%** recorded default rate, compared with 25.54% over all development records. The classifier can add decisions only among passers. Earlier studies selected cut-offs for that population, but fitted models on everyone.

This study tests focusing fitting on that population, changing only regularisation, and reducing overlapping raw/ratio inputs. It does not discard failed-rule records from the final outcome counts or alter their labels. Their decisions still count in every combined confusion matrix and group analysis.

## Fixed candidates and controls

- **EBM 2×2:** original 48-input model; lambda 5 alone; passer weights alone; both changes. All other settings and nine financial directions remain fixed.
- **Weights:** raw 4:1 for passing versus failing training inputs, normalised to mean 1 separately within each fitting subset. This keeps total weight fixed and avoids changing regularisation merely through a larger total. Preprocessing medians are unweighted and remain fitting-only. The estimator may use weights in its binning/fitting; this is a complete training treatment, not a causal claim about one internal mechanism. Four is an experimental probe, not an agreed lender cost.
- **Conditional EBM/logistic:** fit the entire pipeline only on passers in each inner/outer fitting partition. Medians and logistic scaling use those fitting passers only.
- **EBM financial ablation:** retain income, savings, term and all three ratios; remove raw existing debt, monthly expenses and loan amount from the predictor columns. The original 20 inputs still validate the record, derive ratios and operate the rule. There are 45 fitted terms and six retained constrained directions, compared with 48 and nine for other EBMs.
- **Logistic controls:** original 48-input C=1 pipeline, its weighted counterpart and its conditional counterpart. They remain additive, but their coefficients are not constrained to reproduce the EBM's nine directions.
- **Naive control:** the repayment rule alone, with a risk stage that always approves.

Every EBM retains no interactions and passes its stated retained-direction checks. No new model or explanation reference is saved as a deployment artifact.

## Validation and probability scope

Five stratified outer folds use seed 42; three inner folds use seed 42 + outer-fold number. Actual fitting populations and weights are chosen from fitting inputs only. Every preprocessor, model and threshold is fitted/selected without the corresponding outer validation row. There were **{meta['base_fits']} base fits in {meta['seconds']:.1f} seconds**. Fit warnings: **{int(fits.warnings.fillna('').ne('').sum())}**.

The primary threshold allows at most 1% additional inner non-default flags among passers; the secondary allowance is 0.5%. These are experimental selection scenarios, not guaranteed future FPRs or agreed lending costs. The rule-alone cutoff is infinity and generates no risk-stage declines.

For every procedure, this experiment requests a risk score **only after the rule passes**. Failed-rule records have `riskstage_scored=False` and a missing probability, not an invented zero. Thus AP, AUC and Brier below refer **only to rule passers**, while TP/FP/FN/TN describe all 4,800 combined decisions. A conditional expert has no validated risk estimate for rule failures. The narrower scope is an important limitation against the brief's all-applicant risk/explanation requirement; it is not an automatic replacement for the current application.

Passer AP must not be compared directly with the earlier whole-population AP of about 0.68–0.69: the populations and default rates differ. The earlier EBM and logistic control probabilities/decisions reproduce on the common scored domain to maximum absolute errors {meta['control_reproduction']['ebm_all']:.3g} and {meta['control_reproduction']['logistic_all']:.3g}. Their combined primary totals remain **822/711** and **829/706**. The current app's one saved pooled-development cut-off still gives **810/704**; that is a different threshold-selection scope.

## Primary outer results

{primary_table}

The rule contributes 779 detected defaults and 681 false flags. Extra TP/FP columns show only the additional classifier decisions among passers. A non-default label means no recorded default within 24 months; it does not prove full repayment or actual affordability.

![Pipeline changes](figures/pipeline_comparison.png)

Each outer fold has 960 held-out records. Fold means and sample SDs follow; these describe spread and are not confidence intervals.

{means}

## Stricter secondary allowance

{strict_table}

## Compare each change with its own family

{family_table}

{consistency}

The [summary CSV](../../experiments/pipeline_followup/results/summary.csv) additionally records paired fold differences from the EBM control. Because training partitions overlap, many related development candidates have been examined, and settings were informed by prior exploration, small differences are not evidence of a universally better model. Selecting a candidate after these results requires acknowledging selection uncertainty.

## Individual consequences

Compared with the EBM control at the primary allowance:

{changes_table}

Net improvements can move errors between applicants. More total detections do not mean every previously detected default remains detected. Removing a false flag changes a decision; no experiment establishes a future improvement without affecting any applicant.

## Group consequences

Selected primary rates follow. Female/Male FPR denominators are 1,700/1,874; Renting/Mortgage FPR denominators are 1,443/1,230. Renting/Mortgage FNR denominators are 826/182. All are complete-policy rates, including rule declines.

{group_table}

The [complete group CSV](../../experiments/pipeline_followup/results/group_metrics.csv) gives all five audit attributes, group sizes/default/decline rates, class denominators, FPR/FNR intervals and small-class warnings, plus conditional-stage metrics where defined. Improved pooled counts do not establish improved fairness. Conditioning on the gate may expose additional selection differences between groups. The rule's housing disparities remain, and synthetic labels and small groups limit conclusions. No new intersectional analysis or legal-compliance claim is made here.

## Behaviour checks

There are 2,100 procedure/fold/allowance outcomes for the same 21 fictional boundary and loan-sweep records. All failed-rule cases decline, including the £13,000 income/£1 million loan examples and exact equality. Failed-rule risk estimates are deliberately not requested by this experimental workflow. The £1 higher-income boundary case passes the rule but can still be declined by a classifier. These cases have no outcome labels and are not accuracy measurements.

## Software improvements and pending application work

The offline training utility now refuses existing model, seed and report outputs before fitting, supports fresh version paths, dates new runs in Europe/London and avoids regenerating claims that the original reserved sample is untouched. The existing frozen reports were not regenerated. Forty-five focused tests passed: 16 new experiment checks, 20 output-protection tests and nine existing final-model tests, including training a small invented development version into temporary paths. These are software checks, not predictive successes.

After integration into the actual project, **58 tests passed**, including the same 45 checks and 13 existing reserved-evaluation infrastructure tests using invented cohorts. The real reserved sample was not evaluated again. The [evidence index](evidence.md) distinguishes the focused, terminal and integrated logs and records the default-training refusal check.

The application audit identified separate improvements: make LIME run on request, display its surrogate intercept and full reconstruction, show unsupported-input limitations plainly to customers, and add a person-review request route while retaining binary outcomes. Those UI changes remain pending. The 26 November fresh-install report remains historical; the final selected release needs its own clean-install/startup/notice check.

## Conclusion

{finding}

{consistency}

Retain the current live artifacts while reviewing this evidence. Any replacement needs a declared risk domain, final operating objective, matching model/policy/explanation references, renewed group checks and a validation plan that does not reuse the already-seen reserved sample as a new untouched test. No model improvement should be claimed by deleting rule declines from the totals, weakening the repayment rule silently, or reporting the software-test pass rate as predictive accuracy.

## Evidence and reproduction

[Experiment README](../../experiments/pipeline_followup/README.md) · [Before-fit receipt](../../experiments/pipeline_followup/results/run_started.json) · [Metadata](../../experiments/pipeline_followup/results/metadata.json) · [Independent verification](../../experiments/pipeline_followup/results/verification.json) · [Software tests](../../experiments/pipeline_followup/results/software-tests.txt) · [Training log](../../experiments/pipeline_followup/results/training-log.txt).

Estimator interfaces were checked against the primary [InterpretML EBM API](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html) and [scikit-learn 1.7 LogisticRegression API](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html). The result tables and figures come from this development run, not those sources.
'''
    (REPORTS/'pipeline_review.md').write_text(text)
    print(primary[['candidate', 'tp', 'fp', 'risk_tp', 'risk_fp', 'risk_average_precision', 'risk_brier_score']].to_string(index=False))
    print('\n'+finding+'\n'+consistency)


if __name__ == '__main__':
    main()
