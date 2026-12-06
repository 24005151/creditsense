# SHAP and LIME comparison

Comparison recorded 19 November 2026; app selection updated 20 November 2026.

I compared both explanation methods on the same saved logistic model and the same 47 transformed inputs. I used the two fictional app examples and APP-004069, the already documented development illustration. These three deliberately chosen cases are not a representative evaluation sample. The app model's fit includes APP-004069; its score here is not the held-out fold score or an independent performance result. The reserved final test set was not read.

## What each method explains

| Method | Output explained | Values and starting point | Fit at this application |
| --- | --- | --- | --- |
| SHAP LinearExplainer | Default log-odds | Reference-centred values plus expected log-odds | Exact reconstruction for this linear model |
| LIME tabular classification | Default probability | Weighted local surrogate terms plus its fitted intercept | Approximation measured against the actual model probability |

I compare signs and the overlap of positive reason groups. I do not directly compare the numerical magnitudes of SHAP log-odds values with LIME probability-unit terms. Their different output scales and baselines mean that agreement is descriptive; SHAP is not a ground-truth ranking against which LIME is being scored. [SHAP documentation](https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html) · [LIME tabular documentation](https://lime-ml.readthedocs.io/en/latest/lime.html#module-lime.lime_tabular)

LIME's numeric terms multiply a fitted local weight by the application's scaled numeric coordinate. For each binary or one-hot column, its interpretable coordinate indicates whether a perturbed value matches this application's value. That coordinate is one at the explained application, including when its original indicator is zero. Grouping these match effects can therefore give a different ranking from the mean-centred SHAP grouping. It does not mean that an absent category was entered as present in the actual application.

## Settings

LIME uses 5,000 perturbed samples per explanation, all 47 features, no continuous-feature discretisation and the same development reference statistics for every run. I repeated it with seeds 42, 43, 44, 45, 46. The live view fixes seed 42 for repeatable results. A fixed seed does not establish stability across different sampled neighbourhoods.

I group the transformed terms using the same 19 reason groups in both methods. The top-three comparison uses only positive group sums. For each method's own units, an absolute value at or below 1e-08 is treated as zero. Sign agreement excludes groups negligible in both methods; a negligible group in only one method counts as disagreement. Ties are broken by reason name. Top-three Jaccard is the size of the shared set divided by the union; it is undefined when both sets are empty.

## Same-application fit and agreement

| Case | Model risk | LIME risk range across seeds | LIME absolute error range, pp | Training-neighbourhood R² range | Shared positive top-three groups | Group sign agreement range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flagged example | 58.4521% | 52.0078%–55.3975% | 3.055–6.444 | 0.8647–0.8709 | 0–1 / 3 | 78.9%–84.2% |
| Lower-score example | 43.2694% | 43.9814%–48.4733% | 0.712–5.204 | 0.8331–0.8436 | 1–2 / 3 | 78.9%–84.2% |
| Development illustration APP-004069 | 51.0170% | 49.5258%–51.1254% | 0.088–1.491 | 0.8754–0.8816 | 2–2 / 3 | 78.9%–89.5% |

The maximum SHAP reconstruction error across these cases is 1.11e-14 percentage points. LIME's local probability is the surrogate's approximation, not another credit-risk prediction or a replacement for the saved model's probability. I report its absolute difference from that model in percentage points. LIME's R² is the weighted fit on the neighbourhood used to train its surrogate. It is not held-out model accuracy, validation recall, or an independent measure of explanation fidelity on new perturbations.

At the app's provisional 55.75% cutoff, the saved model flags the fictional flagged example. LIME's approximate probability would give a different flag in 5 of its 5 seed runs if it were substituted for the real model score. The app therefore keeps its actual model probability and decision. The LIME estimate is displayed only as an explanation-quality check.

## Fidelity on fresh mathematical neighbours

For each fitted LIME surrogate, I generated 1,000 fresh neighbours with a separate random seed and compared the surrogate probability against the saved logistic model on those vectors. The checks use the same sampling distribution and kernel as the fitted neighbourhood but new random draws. They are independent of fitting the local surrogate, conditional on this procedure; they are not new real applicants or independent credit-risk outcome validation.

| Case | Fresh-neighbourhood weighted MAE range, pp | Fresh-neighbourhood weighted R² range |
| --- | ---: | ---: |
| Flagged example | 10.847–11.146 | 0.8550–0.8731 |
| Lower-score example | 11.415–11.896 | 0.8243–0.8413 |
| Development illustration APP-004069 | 10.526–10.989 | 0.8655–0.8853 |

A high neighbourhood R² can coexist with a material error at the application itself. I therefore report both measures. These checks quantify approximation of the saved model on generated vectors, not whether the model is correct about default outcomes.

## Repeatability and seed sensitivity

| Case | Pairwise top-three Jaccard across LIME seeds | Distinct positive top-three sets |
| --- | ---: | ---: |
| Flagged example | 50.0%–100.0% | 2 |
| Lower-score example | 50.0%–100.0% | 2 |
| Development illustration APP-004069 | 100.0%–100.0% | 1 |

The saved group-dispersion table records each LIME group's mean, sample standard deviation, minimum and maximum across seeds. These five seeds assess sensitivity to this sampling procedure only. They do not cover a different kernel width, neighbourhood design, reference population, feature representation or fitted model.

## Interpretation and choice

**20 November selection:** I selected SHAP for the live app and removed LIME from its scoring route and display. I retained this offline comparison, its code, reference and saved results as evidence for the choice. [Selection rationale](explanation_selection.md)

I use SHAP as the source of the applicant notice because its values exactly reconstruct this logistic model's log-odds relative to an explicit reference. LIME provides a separate local probability approximation in this offline comparison, with its fit error and neighbourhood R² recorded. Exact reconstruction alone does not establish that a reference or reason grouping is the best explanation for an applicant.

Both approaches explain transformed features. Their independent perturbation assumptions can break dependencies between income and its ratios and can produce impossible combinations of one-hot categories. LIME's neighbourhood therefore consists of mathematical model-input vectors, not necessarily valid loan applications. This comparison does not claim that the grouped terms are separately calculated Shapley values for the original 20 inputs, causal effects, actions an applicant should take, or evidence of fair treatment.

Neither explainer changes the model score, cutoff or false-flag rate. The existing [false-flag review](../06_false_flags/false_flag_review.md) keeps the 68 fewer false flags and 88 additional missed defaults under the higher candidate cutoff separate from explanation quality.

## Reproduce

```bash
python -m src.explain.explain_lime
python -m src.explain.compare_explanations
```

The first command prepares development-only LIME reference statistics. The second uses the saved model, saved explanation references and the three documented inputs. It writes this report and the following reproducible evidence:

- `explanation_comparison_runs.csv`: individual seed results and group agreement.
- `explanation_comparison_groups.csv`: every group's values for both methods, with units retained.
- `explanation_comparison_stability.csv`: all within-case seed-pair top-three comparisons.
- `explanation_comparison_dispersion.csv`: LIME group variation across seeds.
- `explanation_comparison_metadata.json`: model/reference hashes, settings and source provenance.
