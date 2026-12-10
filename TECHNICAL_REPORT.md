# CreditSense technical report

Repository: <https://github.com/24005151/creditsense>

## Contents

- [1. Problem, data and preparation](#1-problem-data-and-preparation)
- [2. Model design and justification](#2-model-design-and-justification)
- [3. Evaluation, errors and decision policy](#3-evaluation-errors-and-decision-policy)
- [4. Explaining one decision](#4-explaining-one-decision)
- [5. Fairness, regulation and intended use](#5-fairness-regulation-and-intended-use)
- [6. Application, monitoring and next work](#6-application-monitoring-and-next-work)
- [References](#references)
- [Appendix: evidence screenshots](#appendix-evidence-screenshots)

## 1. Problem, data and preparation

CreditSense estimates 24-month default risk from 6,000 course-supplied synthetic applications. It is a decision-support prototype, not a live lending system. Machine learning is a reasonable tool here: the EBM outranked a rule-like shallow tree by 0.106 average precision and logistic regression in all five development folds, and every score can be explained exactly. The gain is modest and the data synthetic, so I would run it alongside Meridian’s 2011 rules on real outcomes rather than replace them.

I stratified the 80/20 split with seed 42. Five stratified folds gave out-of-fold scores, with preparation fitted inside training folds and tuning in inner folds; I reserved 1,200 rows (Table 1). [Data dictionary](data/raw/creditsense_data_dictionary.csv) · [EDA](notebooks/01_eda.ipynb) · [Pipeline](src/core/preprocessing.py)

**Table 1. Preparation choices and reasons**

| Decision | Reason |
| --- | --- |
| Exclude ID, target and five audit attributes | Avoid ID and label leakage. Sex is a protected characteristic and residency stands in for nationality, so deciding on them risks direct discrimination (*Equality Act 2010*, s. 13). Age is also protected, although a lender may use it in a credit risk assessment based on relevant, reliable information (Sch. 3, para. 20A); the data dictionary also marks marital status and housing as protected. Adding all five to the model’s score changed average precision by only −0.0012, so exclusion costs no measurable accuracy. I keep all five to audit errors and test proxies (Section 5), which showed exclusion alone does not remove housing’s influence. |
| Impute savings (4.3% missing) and address tenure (2.8% missing) with training medians, using account holders for savings | Preserve genuine zeros for non-holders’ savings and unemployed applicants’ job tenure. Applicants with a missing value defaulted at similar rates (24.2% and 26.1% against 25.6% and 25.5%; p ≥ 0.64), so missingness added little signal. |
| Encode yes/no as binary and categories using one-hot columns | Credit history and current-account status are ordinal. “No account” sits outside the account scale, with its lowest default rate (20.6%), and I also kept “no credits taken” apart from the history scale. Ordinal codes gave mixed results and would treat credit history’s unequal steps (+3.7 to +30.3 points) as equal, so I kept separate levels. |
| Scale logistic inputs and leave EBM numbers unscaled | Scaling supports regularisation. The EBM bins numeric inputs. |
| Keep debt/income and expenses/income ratios and add principal repayment/monthly income | The first two jointly raised mean logistic average precision by 0.0096. The third captures principal burden. All three use only figures entered on the application, so the lender knows them when deciding. |
| Retain original class weights | 25.6% of all applications defaulted. Balancing logistic regression at 50% caught 364 more defaults but added 675 false flags, lowered average precision (0.6526 to 0.6460) and worsened Brier score (0.1358 to 0.1711); the cut-off handles imbalance instead. |

## 2. Model design and justification

My constraint is intrinsic interpretability, because Meridian must explain each decline to the FCA. The Explainable Boosting Machine (EBM), an intelligible additive model (Caruana et al., 2015), sums an intercept and 48 single-input log-odds terms (Nori et al., 2019). The model passes my test only if it has zero interactions, nine monotone directions and exact reconstruction (Figure A6). Late payments, debt, expenses, loan amount and the three ratios have non-decreasing effects, income and savings non-increasing, holding other transformed inputs fixed. Loan amount direction changes fell from 32.2 per fold to zero. Figure 1 shows six learned terms and Figure A11 all 48, read without SHAP or LIME. [Constraint test](reports/14_final_model/final_model.md#the-model-and-the-constraint-it-must-pass) · [Figure code](src/studies/report_term_curves.py)

![Six learned EBM terms, each moving default risk in one direction only](reports/technical-report-assets/04-ebm-term-curves.png)

*Figure 1. Six of the saved model’s 48 terms; each moves risk in one direction only. I constrained only inputs whose direction follows from their meaning: more late payments, debt, spending or borrowing should never lower risk, and more income or savings should never raise it. Loan term, tenure and categories stay free.*

Table 2 compares average precision (AP) for the minority default class. Its first row is matched: on identical inputs, the additive EBM came within 0.0003 AP of a tuned neural network, inside its seed range, and beat forest and boosting. In the final fits, the selected EBM beat logistic regression on identical inputs in all five folds by 0.0273 AP (paired SD 0.0136). The neural ensemble then led in all five folds by 0.0107, but with two extra cash-flow features, so that gap mixes model and features; it also fails the single-input constraint, because each hidden unit combines all inputs. In the matched EBM comparison, monotonicity cost 0.0044 AP. At the 5% inner-fold target both caught 523 defaults (181 versus 176 false flags); I accepted that cost for traceable directions. [Matched comparisons](reports/02_model_comparison/model_comparison.md) · [Matched neural and EBM](experiments/neural_followup/results/cv_folds.csv) · [Paired comparisons](experiments/guidance_checks/results/report.md) · [Constraint comparison](experiments/affordability_monotone/results/report.md)

**Table 2. Mean development AP ± sample SD on five common folds: matched inputs without the repayment ratio (1 and 21 November studies; additive EBM before monotone terms; neural averaged over three tuned seeds) and final fits (neural three-seed ensemble); the dummy predicts fold prevalence; gaps in the text use unrounded means**

| Inputs | Dummy | Shallow tree | Logistic | EBM | Forest | Boosting | Neural |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identical for every model | 0.2554 ± 0.0005 | 0.5401 ± 0.0228 | 0.6526 ± 0.0246 | 0.6818 ± 0.0243 | 0.6611 ± 0.0164 | 0.6767 ± 0.0254 | 0.6821 ± 0.0163 |
| Final; tree, forest, boosting and neural add two cash-flow features | 0.2554 ± 0.0005 | 0.5759 ± 0.0130 | 0.6546 ± 0.0215 | 0.6820 ± 0.0223 | 0.6839 ± 0.0110 | 0.6868 ± 0.0319 | 0.6926 ± 0.0188 |

As in credit-scoring benchmarks, flexible ensembles edged ahead in the final fits (Lessmann et al., 2015), but forest and boosting led by only 0.0020 and 0.0048 AP, inside the fold standard deviation of about 0.02, so the guidance favours the simpler model. [Baseline folds](reports/01_baseline/baseline_cv_summary.csv) · [Learning-curve fits](experiments/learning_curves/results/report.md)

After the reserved evaluation, I tested income relative to the regional median as an extra monotone input on development data only, with medians learned inside training folds and five leakage tests. AP rose by 0.0017 on all six fold splits, but the female–male false-positive rate (FPR) gap widened from 2.95 to 3.18 points. I kept the frozen model: the gain is under a tenth of the fold SD, and adopting it would need a new cut-off with no untouched test data left. [Post-freeze checks](experiments/post_freeze_checks/README.md) · [Leakage tests](tests/test_post_freeze_checks.py)

## 3. Evaluation, errors and decision policy

I selected 54.9975% on reused development scores, capping false flags at 178 of 3,574 non-defaults. It caught 511 defaults (Table 3), 35 more than logistic at that budget. Against 50%, it spared 52 wrongful declines while the lender carries 68 more defaults. Assuming calibrated probabilities and equal profit and loss per loan, that cut-off is most profitable only if a default costs about 0.8 times a repaid loan’s profit; this does not show it maximises Meridian’s actual profit, so without its loss figures I prioritised credit access. Youden’s index, or a default costing three times a loan’s profit, would point to about 30%, catching 71% of defaults but declining 31% of renters who would repay. I froze the predictor, cut-off and comparators before scoring the reserved set once on 26 November (Table 4). Only reserved results measure the final model on unseen data; other results come from development data, and experiments after the freeze are exploratory and left the model and cut-off unchanged. [Selection](reports/14_final_model/final_model.md#the-cutoff) · [Cut-off trade-off](experiments/post_freeze_checks/results/exp6_renter_false_flags/report.md) · [Freeze and evaluation](reports/19_final_test/final_evaluation.md)

**Table 3. Where development errors fall by out-of-fold score: 232 of 715 missed defaults scored under 20%, so on these inputs they look like applicants who repay; 88 of 178 false flags scored within 10 points of the cut-off**

| Out-of-fold score | Recorded default | No recorded default | Default rate |
| --- | ---: | ---: | ---: |
| Under 20% (approved) | 232 | 2,509 | 8.46% |
| 20% to 40% (approved) | 266 | 678 | 28.18% |
| 40% to the cut-off (approved) | 217 | 209 | 50.94% |
| Cut-off and above (declined) | 511 | 178 | 74.17% |

**Table 4. Reserved confusion matrix for the frozen EBM; ROC AUC 0.8251 and Brier score 0.1352, against 0.8120 and 0.1425 for logistic regression**

| Recommendation | Recorded default | No recorded default |
| --- | ---: | ---: |
| Decline | 130 | 49 |
| Approve | 177 | 844 |

Recall was 42.35%, precision 72.63% and AP 0.6568, against 0.6150 for frozen logistic regression, which caught 116 defaults with 54 false flags at its cut-off. The EBM’s 5.49% FPR exceeded the development target. Its 95% Wilson interval (4.18–7.18%) includes 5% and omits fitting and selection uncertainty. Near the cut-off, predicted and observed default rates matched closely (55.6% against 56.9%, 58 records). [Calibration bands](reports/19_final_test/calibration.csv)

The guard declines if monthly principal reaches gross monthly income, or income or the loan falls outside the development range overall (£6,500–£171,520; £45,000) or for the applicant’s employment status. It catches the £1 million request on £13,000 income at all six loan terms (Figure A1). Replacing the broad rule (Table 6) avoids 526 development false flags at the cost of detecting 299 fewer defaults. It adds no development declines, since its ranges come from those rows, so its effect cannot be measured here; the reserved results cover the model alone. [Policy comparison](reports/26_repayment_guard/repayment_guard.md)

## 4. Explaining one decision

APP-005602 had no recorded default and scored 56.37% out of fold, a false flag. The saved fit includes it and scores 60.58%. Adding 48 effects (+1.906842) to mean fitted development log-odds (−1.477069) gives +0.429773 before logistic conversion. The request passes the guard (£131.25 monthly principal against £3,281.67 gross monthly income). Figures 2 and A2 show the decline and its calculation. [Failure case](experiments/income_loan_followup/results/current_bad_case.md)

![CreditSense notice for the synthetic £6,300 application, showing a decline and plain reasons](reports/technical-report-assets/01-model-false-flag-notice.png)

*Figure 2. The notice states the result was automatic, gives plain reasons, invites correction and mentions review in real use.*

SHAP reconstructs the score against 4,800 transformed development records (Lundberg and Lee, 2017); because each additive term averages zero there, SHAP values equal the EBM’s own terms (Figure A6). Repayment history adds +0.86 log-odds (Figure 3). The three leading reasons persist across five model seeds, with risks of 58.56–62.85% (Figure A7). Independent masking can disrupt ratio and category dependencies. LIME fits a local surrogate (Ribeiro, Singh and Guestrin, 2016). Here it gives 54.52%, below the cut-off despite held-out neighbourhood R² of 0.801 (Figure A8). The app’s what-if search changes one input the applicant controls, never recorded history: borrowing £4,500 instead of £6,300, or adding a guarantor, would each give an approval. All three describe the model, not causes of default. [Implementation](src/model/assess_final.py)

![Local SHAP bar chart with signed contributions for APP-005602](reports/technical-report-assets/02-model-false-flag-shap.png)

*Figure 3. All 20 grouped contributions to default log-odds, largest first.*

## 5. Fairness, regulation and intended use

CreditSense is intended to support a human lender’s decision on synthetic data; if it fails, wrongly declined applicants, most often renters, lose access to credit, and missed defaults cost Meridian. Table 5 and Figures A3 and A9 show priority groups from the five-attribute audit; FPR uses non-defaults and false-negative rate (FNR) defaults. False flags affected 88/714 female renters (12.3%) and 53/729 male renters (7.3%; Figure A10). FPR also fell with age: 5.59% at 25–34, 2.86% at 55–64. Housing remained inferable from retained inputs (AUC 0.876). Dropping address tenure barely narrowed the renting–mortgage FPR gap (8.31 to 8.16 points) and widened the sex gap. Separate cut-offs could equalise renters’ and other applicants’ FPRs (4.99% and 4.97%), but caught 41 fewer defaults at the same 178 false flags and would use housing, a protected attribute, directly in decisions. I retained one cut-off. The narrow guard reduced the broad rule’s 33.10-point gap to 8.31 (Table 6). Different base rates can put calibration and error parity in tension (Chouldechova, 2017). I prioritised the false-positive-rate gap (predictive equality, Corbett-Davies et al., 2017; the false-flag half of equalised odds, Hardt, Price and Srebro, 2016) over demographic parity, because a wrongful decline falls on someone who would have repaid. FNR runs the other way: 82.42% for mortgage holders against 46.49% for renters. In an exploratory test, controlling for housing in training (Pope and Sydnor, 2011) cut renters’ false flags on every fold split with similar mean detection (521 against 520), though one split caught 14 fewer, so I would validate it next; meanwhile I monitor the gap. [Group audit](reports/17_fairness_extensions/fairness_extensions.md) · [Mitigations](reports/16_proxy_fairness/proxy_fairness.md) · [Housing control](experiments/post_freeze_checks/results/exp6_renter_false_flags/report.md)

**Table 5. Priority groups at the current development operating point**

| Group | Size | Default | Decline | FPR | FNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Female | 2,335 | 27.19% | 16.36% | 111/1,700 (6.53%) | 364/635 (57.32%) |
| Male | 2,465 | 23.98% | 12.45% | 67/1,874 (3.58%) | 351/591 (59.39%) |
| Renting | 2,269 | 36.40% | 25.69% | 141/1,443 (9.77%) | 384/826 (46.49%) |
| Mortgage | 1,412 | 12.89% | 3.54% | 18/1,230 (1.46%) | 150/182 (82.42%) |
| Age under 25 (small group) | 47 | 40.43% | 27.66% | 4/28 (14.29%) | 10/19 (52.63%) |
| Age 25–34 | 1,250 | 31.28% | 16.08% | 48/859 (5.59%) | 238/391 (60.87%) |
| Age 55–64 | 422 | 17.06% | 7.82% | 10/350 (2.86%) | 49/72 (68.06%) |

Among development non-defaults, expenses relative to income accounted for 0.798 of the 0.906 log-odds mean score gap between renters and mortgage holders in the full fit, making verification of reported outgoings a priority for a pilot. [Score gap analysis](reports/16_proxy_fairness/proxy_fairness.md#where-the-score-gaps-come-from)

The reserved renting–mortgage FPR gap was similar at 8.25 points (95% interval 4.67–11.94). [Reserved group results](reports/19_final_test/final_evaluation.md#results-by-audit-group)

**Table 6. Development results for each application policy**

| Policy | Defaults caught | False flags | FPR | Renting–mortgage FPR gap |
| --- | ---: | ---: | ---: | ---: |
| Model only | 511 | 178 | 4.98% | 8.31 points |
| Model plus broad rule (27 November, replaced) | 810 | 704 | 19.70% | 33.10 points |
| Model plus narrow guard (current) | 511 | 178 | 4.98% | 8.31 points |

[Before-and-after audit](reports/26_repayment_guard/repayment_guard.md)

To answer the FCA, Meridian could give every declined applicant the plain notice and keep that decision’s technical record: baseline, 48 contributions, cut-off and any guard result. CONC 5.2A separates credit risk from affordability (Financial Conduct Authority, no date a, CONC 5.2A.10R). In Great Britain, a common lending rule can indirectly disadvantage people sharing a protected characteristic (*Equality Act 2010*, ss. 19 and 29). The synthetic gaps warrant investigation of disadvantage and proportionality. UK GDPR Article 22C requires safeguards for significant solely automated decisions on personal data, including human intervention and contest (*Data (Use and Access) Act 2025*, s. 80). The notice says the decision was automatic, but no review service operates. In EU scope, creditworthiness scoring of natural persons is listed as high risk, subject to the fraud exception (Regulation (EU) 2024/1689, Annex III, point 5(b)). Relevant Chapter III provisions apply from 2 December 2027 (Regulation (EU) 2026/1744, art. 1(40), amending art. 113). Against Articles 9 to 15, the prototype partly meets transparency (exact technical explanations and plain notices), data governance (documented preparation, a proxy check and group audits) and record keeping (a decision log and fingerprinted artefacts). It lacks a risk-management system, live decision logs and an operational human-oversight service. Real use would also need impact assessments. [Model card](reports/20_responsible_ai/model_card.md) · [Regulatory assessment](reports/20_responsible_ai/regulatory_assessment.md)

Table 7 sets out where the board should not trust CreditSense; Table 8 is its model card.

**Table 7. Where CreditSense should not be trusted**

| Situation | Why not | What the prototype does |
| --- | --- | --- |
| Applications outside the development data, or unusual for the applicant’s employment status | The model never saw them; its end bins plateau, so £1 million on £13,000 income could score as an approval | The guard declines them; a real lender would refer them to a person |
| Renters | Wrongly declined about 7 times as often as mortgage holders (9.77% against 1.46% of non-defaulters) | One cut-off for everyone; the gap is reported and monitored |
| Affordability | It predicts default, not whether repayments are sustainable; nothing checks tax, interest, fees or verified outgoings | The notice says affordability was not fully checked |
| Real applicants | Built and tested on 6,000 synthetic records from one source, with no later or external cohort | Run alongside the 2011 rules before any change |
| Outcomes after 24 months | The label covers only 24 months; a non-default does not show the loan was repaid | Audit mature outcomes after 24 months |
| Self-declared answers | Credit history, previous declines and current account status are taken on trust; dropping them lowered AP on every fold split in a post-freeze test ([report](experiments/post_freeze_checks/results/exp5_self_declared_fields/report.md)) | A real lender would take them from a credit reference agency and bank data |

**Table 8. Model card**

| Item | Summary |
| --- | --- |
| Model and version | Additive EBM with 48 single-input terms, zero interactions and nine monotone terms; one cut-off of 54.9975%; separate narrow repayment guard. Settings: learning rate 0.02, 8 outer bags, up to 5,000 rounds with early stopping after 50, seed 42; monotone directions applied after fitting by isotonic regression. Frozen on 26 November. The app loads the same saved pipeline (models/ebm_final.joblib) and shows no result if the model or its explanation reference does not match. |
| Intended use | Decision support for a human lender assessing UK consumer loan applications, demonstrated on synthetic data, run alongside the 2011 rules before any change. |
| Not intended for | Live lending without human review; affordability checks; applications outside the development ranges; people unlike those in the synthetic data. |
| Data | 6,000 course-supplied synthetic applications, about 26% defaults. Development: 4,800 rows with 1,226 defaults; reserved: 1,200 rows, scored once. Stratified 80/20 split with seed 42. Twenty inputs; ID, target and five audit attributes excluded (Table 1). |
| Measures used | Average precision as the primary ranking measure; false flags among non-defaults at the cut-off, at most 5% on development data; the interpretability test in Section 2. |
| Results | Reserved: AP 0.6568 against 0.6150 for logistic regression, recall 42.35%, precision 72.63%, FPR 5.49% (Table 4). Development: 511 defaults caught for 178 false flags. |
| Results by group | FPR 9.77% for renters against 1.46% for mortgage holders, and 6.53% for women against 3.58% for men; FNR runs the other way (Table 5). Reserved renting–mortgage gap 8.25 points. |
| Explanations | Exact additive breakdown, identical to SHAP; LIME as a check; a plain notice with no scores, probabilities or field names (Section 4). They describe the model, not causes of default. The declined and approved notices (Figures 2 and A12) score Flesch–Kincaid grade 8.4 and 8.6, a reading age of about 13 to 14; real use would test them with applicants. |
| Application | Local Gradio app with one interface, assess_applicant, which takes the 20 inputs and returns the decision, plain notice and technical record. Invalid entries and figures above the form’s limits are refused beside their field (Figure A4); applicants can download the notice. |
| Who is affected if it fails | Wrongly declined applicants, most often renters, lose access to credit and may turn to costlier lenders. Missed defaults cost Meridian money and can leave applicants with debt they cannot manage. |
| Limitations | Synthetic single-source data; outcomes only for 24 months; self-declared answers taken on trust; no check of tax, interest, fees or verified outgoings; no operating human review (Table 7). |
| Monitoring | Missingness; input drift by population stability index (investigate at 0.10, model-risk review at 0.20; monthly, at least 200 applications); a five-point decline-rate change over two windows of 200 requests; calibration and group errors once outcomes mature (Section 6). |

## 6. Application, monitoring and next work

The Gradio app validates inputs (Figure A4), explains binary decisions and offers notice downloads. All 649 tests passed, and 643 in a fresh installation on 8 December (Figure A5). In a pilot, the service owner would stop scoring on version mismatch or failed reconstruction. The model owner would investigate missingness, drift and a five-point decline-rate change from baseline across two consecutive windows of at least 200 requests. With mature outcomes, I would check calibration and group errors. Estimating population FPR requires outcomes for declined loans, which are unobserved. [Setup](README.md#setup-macos) · [Software evidence](reports/22_feedback/evidence-captures/2026-12-08/README.md) · [Monitoring plan](reports/20_responsible_ai/monitoring_plan.md)

Learning curves show diminishing gains: the last doubling of rows added 0.0100 pooled AP. My next evaluation would use a later cohort and verified outgoings to test transfer and revisit the cut-off. I would ask unfamiliar readers to explain the notice and correction route in their own words, testing it as the Consumer Duty expects (Financial Conduct Authority, no date b, PRIN 2A.5.10R). [Learning curves](experiments/learning_curves/results/report.md)

## References

Caruana, R. et al. (2015) ‘Intelligible models for healthcare: predicting pneumonia risk and hospital 30-day readmission’, *Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. New York: Association for Computing Machinery, pp. 1721–1730. Available at: <https://doi.org/10.1145/2783258.2788613> (Accessed: 11 November 2026).

Chouldechova, A. (2017) ‘Fair prediction with disparate impact: a study of bias in recidivism prediction instruments’, *Big Data*, 5(2), pp. 153–163. Available at: <https://doi.org/10.1089/big.2016.0047> (Accessed: 23 November 2026).

Corbett-Davies, S. et al. (2017) ‘Algorithmic decision making and the cost of fairness’, *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. New York: Association for Computing Machinery, pp. 797–806. Available at: <https://doi.org/10.1145/3097983.3098095> (Accessed: 9 December 2026).

*Data (Use and Access) Act 2025*, c. 18. Available at: <https://www.legislation.gov.uk/ukpga/2025/18/section/80> (Accessed: 19 November 2026).

*Equality Act 2010*, c. 15. Available at: <https://www.legislation.gov.uk/ukpga/2010/15/contents> (Accessed: 23 November 2026).

Financial Conduct Authority (no date a) *CONC 5.2A Creditworthiness assessment*, FCA Handbook. Available at: <https://handbook.fca.org.uk/handbook/conc5/conc5s6> (Accessed: 4 December 2026).

Financial Conduct Authority (no date b) *PRIN 2A The Consumer Duty*, FCA Handbook. Available at: <https://handbook.fca.org.uk/handbook/prin2a> (Accessed: 26 November 2026).

Hardt, M., Price, E. and Srebro, N. (2016) ‘Equality of opportunity in supervised learning’, in D. Lee et al. (eds) *Advances in Neural Information Processing Systems 29*. Red Hook, NY: Curran Associates, pp. 3315–3323. Available at: <https://proceedings.neurips.cc/paper_files/paper/2016/hash/6a9659feb1216f14f7384ba499518b38-Abstract.html> (Accessed: 13 November 2026).

Lessmann, S. et al. (2015) ‘Benchmarking state-of-the-art classification algorithms for credit scoring: an update of research’, *European Journal of Operational Research*, 247(1), pp. 124–136. Available at: <https://doi.org/10.1016/j.ejor.2015.05.030> (Accessed: 18 November 2026).

Lundberg, S.M. and Lee, S.-I. (2017) ‘A unified approach to interpreting model predictions’, in I. Guyon et al. (eds) *Advances in Neural Information Processing Systems 30*. Red Hook, NY: Curran Associates, pp. 4765–4774. Available at: <https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html> (Accessed: 4 December 2026).

Nori, H. et al. (2019) ‘InterpretML: a unified framework for machine learning interpretability’, arXiv [Preprint]. Available at: <https://arxiv.org/abs/1909.09223> (Accessed: 19 November 2026).

Pope, D.G. and Sydnor, J.R. (2011) ‘Implementing anti-discrimination policies in statistical profiling models’, *American Economic Journal: Economic Policy*, 3(3), pp. 206–231. Available at: <https://doi.org/10.1257/pol.3.3.206> (Accessed: 9 December 2026).

Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 laying down harmonised rules on artificial intelligence and amending Regulations (EC) No 300/2008, (EU) No 167/2013, (EU) No 168/2013, (EU) 2018/858, (EU) 2018/1139 and (EU) 2019/2144 and Directives 2014/90/EU, (EU) 2016/797 and (EU) 2020/1828 (Artificial Intelligence Act) (2024) *Official Journal of the European Union*, L, 2024/1689, 12 July 2024. Available at: <https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng> (Accessed: 29 November 2026).

Regulation (EU) 2026/1744 of the European Parliament and of the Council of 8 July 2026 amending Regulations (EU) 2024/1689, (EU) 2018/1139 and (EU) 2023/1230 as regards the simplification of the implementation of harmonised rules on artificial intelligence (Digital Omnibus on AI) (2026) *Official Journal of the European Union*, L, 2026/1744, 24 July 2026. Available at: <https://eur-lex.europa.eu/eli/reg/2026/1744/oj> (Accessed: 27 November 2026).

Ribeiro, M.T., Singh, S. and Guestrin, C. (2016) ‘“Why should I trust you?”: explaining the predictions of any classifier’, *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. New York: Association for Computing Machinery, pp. 1135–1144. Available at: <https://doi.org/10.1145/2939672.2939778> (Accessed: 7 December 2026).

## Appendix: evidence screenshots

Window captures of the app running locally and of the saved test logs, taken on 8 December 2026. [Capture record](reports/22_feedback/evidence-captures/2026-12-08/README.md)

![The application tab declining a £1 million request on £13,000 income, with the notice's monthly figures](reports/22_feedback/evidence-captures/2026-12-08/02-app-guard-decline.png)

*Figure A1. The guard declines £1 million over 48 months on £13,000 income; the notice states both monthly figures.*

![The technical tab for APP-005602, showing the baseline, the 48 contributions and the 60.58% result](reports/22_feedback/evidence-captures/2026-12-08/03-app-failure-case-calculation.png)

*Figure A2. APP-005602: baseline plus 48 contributions gives 60.58%, above the cut-off; the guard passes.*

![The fairness evidence tab, showing the measure prioritised, the gap before and after the change and the reserved results](reports/22_feedback/evidence-captures/2026-12-08/04-app-fairness-overview.png)

*Figure A3. The fairness tab states the measure prioritised, the gap before and after the guard, and reserved results.*

![The application tab rejecting a negative annual income with a message beside the field](reports/22_feedback/evidence-captures/2026-12-08/05-app-invalid-income.png)

*Figure A4. Input validation rejects a negative income and names the field.*

![The fresh-installation log: identical split files, 643 tests passed and the app answering](reports/22_feedback/evidence-captures/2026-12-08/06-fresh-install-vscode.png)

*Figure A5. A fresh installation on 8 December rebuilt identical split files, passed all 643 tests then present and served the app.*

![The model-design test log: 23 tests passed, including the interpretability test and SHAP reconstruction](reports/22_feedback/evidence-captures/2026-12-08/07-model-design-tests-vscode.png)

*Figure A6. The saved model and every seed refit pass the constraint test; audit attributes cannot change a prediction; SHAP reconstructs the native calculation.*

![Seed sensitivity for APP-005602: five saved versions between 58.56% and 62.85%, all above the cut-off](reports/22_feedback/evidence-captures/2026-12-08/09-app-failure-case-seeds.png)

*Figure A7. APP-005602 across five saved seeds: 58.56–62.85%, all declined; the leading reasons keep their signs.*

![LIME comparison for APP-005602: local approximation 54.52% against the model's 60.58%, fit R² 0.801](reports/22_feedback/evidence-captures/2026-12-08/10-app-failure-case-lime.png)

*Figure A8. LIME's local approximation (54.52%) falls below the cut-off although it fits its neighbourhood well (R² 0.801).*

![The fairness table's sex rows, with sizes, default and decline rates, and false flags over non-defaults](reports/22_feedback/evidence-captures/2026-12-08/12-app-fairness-sex.png)

![The fairness table's housing rows: renters 141 false flags among 1,443 non-defaults, mortgage holders 18 among 1,230](reports/22_feedback/evidence-captures/2026-12-08/13-app-fairness-housing.png)

*Figure A9. The five-attribute audit's sex and housing rows behind Table 5, with denominators and intervals.*

![The sex-by-housing table: female renters 88 false flags among 714, male renters 53 among 729](reports/22_feedback/evidence-captures/2026-12-08/14-app-fairness-intersections.png)

*Figure A10. Sex-by-housing results, with small groups marked inconclusive.*

![All 48 EBM terms: 14 numeric curves and one bar for each yes/no or category term, on one log-odds scale](reports/technical-report-assets/05-ebm-all-terms.png)

*Figure A11. All 48 terms of the saved model on one log-odds scale. Each bar is the change when the answer applies; a category is compared with its first level, which has no term.*

![The application tab approving £13,000 over 48 months on £32,000 income, with two plain reasons](reports/22_feedback/evidence-captures/2026-12-08/08-app-approved-notice.png)

*Figure A12. The approved example: the notice gives the decision, says it was automatic and lists the reasons that supported it.*

**Word count:** 1,649
