# Assessment requirements and remaining work

Checked 27 November 2026 against the updated assessment brief, the six-page assessment guidance and the current local project. This is a technical and deliverable check. No application behaviour or GitHub content was changed by this review.

## Sources and dates

The controlling brief is `UPDATE COM300 Assignment Brief Applied Artificial Intelligence.docx`, in `Downloads/Canvas Course Files/Applied AI (COM300)/03 - Assessment Information`. Its four pages were inspected. The six pages of `COM300_CreditSense_Assessment_Guidance.pdf`, in `Documents`, were also inspected. The guidance says that the brief takes priority if the two differ. The earlier pasted scenario and older brief are not the authority for deployment.

| Deliverable | Verified requirement |
| --- | --- |
| Task 010: project, 50% of module | **2 pm, 11 December 2026** |
| Technical report | **1,500 words ±10%: 1,350–1,650 words** |
| Local application evidence | Recording **no longer than three minutes**, with repository running instructions; marked identically to a public hosted application |
| Repository | GitHub URL, reproducible code, requirements, README and no credentials in commit history |
| Task 011: presentation, 50% of module | **15 minutes including Q&A**, week commencing **14 December 2026**; the exact session time is not stated |

Screenshots are useful supporting evidence but do not replace the required hosted app or local recording. A local recording is an explicitly accepted route; Hugging Face is not required by the updated brief.

## What is already evidenced

| Area | Current evidence and qualification |
| --- | --- |
| Data and preprocessing | `src/core/config.py`, `src/core/preprocessing.py`, the executed `notebooks/01_eda.ipynb` and the decision log. Stratified 80/20 seed-42 split; ID and five audit attributes excluded from fitting; missing values, structural zeros, categories, scaling and ratios handled inside pipelines. |
| Model comparison | Studies 02–16, separate neural experiments and this [new controlled comparison](model_followup.md). Same outer folds and a naive baseline. The new study includes inner cut-off/configuration selection and retained negative results. |
| Chosen constraint | Study 14 and `src/model/final_model.py`: additive EBM with 48 single-input terms and stated directional constraints. The model is readable in transformed inputs. SHAP or LIME alone would not prove the intrinsic-interpretability constraint. |
| Frozen predictor evaluation | [Study 19](../19_final_test/final_evaluation.md): the 26 November frozen EBM was evaluated once on 1,200 reserved records, detecting 130 defaults with 49 false flags. This evidence belongs to that version. The reserved CSV was not read again for this follow-up. |
| Current application policy | `src/model/application_policy.py` and [study 22](../22_feedback/application_policy_development.md) explain the new binary rule and its separate development consequences: 810 detections and 704 false flags. The lower-bound rule fixes the reported impossible repayment case, but is not full affordability and materially increases default-label false flags. |
| Technical and customer explanations | `src/explain/explain_ebm_shap.py`, `explain_ebm_lime.py`, `global_ebm_shap.py` and `src/model/assess_final.py`. Exact SHAP baseline/scale/contributions, separate approximate LIME and global evidence; plain reasons for approval and decline. SHAP explains the predictor; the arithmetic veto has its own explanation. |
| Fairness | Studies 16, 17, 19 and 22. All five audit attributes, proxies, class denominators, group errors, small-class limits and intersections are covered in the respective scopes. This study adds all-five-attribute comparisons for each experimental procedure; it does not add new intersections. |
| Model card and proposed governance | [Model card](../20_responsible_ai/model_card.md), [regulatory assessment](../20_responsible_ai/regulatory_assessment.md) and [monitoring plan](../20_responsible_ai/monitoring_plan.md) exist. Their limitations must remain visible in the final report; documented proposals are not operational services or proof of compliance. |
| Reproduction and testing | [Study 21](../21_reproducibility/reproducibility.md) records the 26 November fresh-environment check, 399 tests and the repaired EDA run. The later 27 November full suite passed 481 tests. This isolated experiment adds 18 tests; those are software checks, not prediction accuracy. |
| Current failure illustration | [APP-005602](../../experiments/income_loan_followup/results/current_bad_case.md) passes the lower bound but is declined despite a non-default label. The input CSV and both score scopes are saved. The full-development app score is not an independent prediction for that training row. |

## Material work still to finish

1. **Bring the final technical report up to the actual project.** The report found in the assignment folder is `CreditSense Technical Report Draft 16 November 2026.docx`. Its extracted text is about 1,296 words, still discusses logistic regression at 0.5, and says later model selection/final evaluation are outstanding. It is not a current final submission. Word's final count and the institution's treatment of tables/references still need checking. Use current model, cut-off, SHAP/LIME evidence, group results, the completed frozen evaluation and the later rule's separate consequences. Include and cite only evidence needed to support decisions within the required word limit.

2. **Resolve and document the final version.** The fixed model-only EBM has reserved results, but the current combined application and any replacement from this study do not have a new independent final estimate. Do not present 130/49 as validation of the new rule. Do not reuse the original test set after further development and call it untouched. Explain this limitation and justify the validation evidence available for the selected release. No new model has been deployed by this experiment.

3. **Explain the rule and the error trade-off honestly.** The rule alone declines 681 development non-defaults, imposing a 19.05% FPR floor. Default within 24 months and affordability are different targets. The dataset lacks enough verified information for full affordability, and £1 million lies outside the observed loan range. State what is known, what is missing and the consequences for the lender and applicants. There is no evidence that the prototype beats Meridian's unavailable 2011 rules system.

4. **Check the applicant's challenge route.** The guidance, page 3, asks for a next step including correcting wrong data and asking a person to review the decision. The current notice offers correction/recalculation but does not state a person-review request route. A binary Approved/Declined result can remain binary while a separate challenge route is described. Adding that wording would not mean an operational review service exists. The live notice was left unchanged during this comparison; the channel and prototype limitation need resolving before the final recording.

5. **Make the final release consistent everywhere.** App, model/cut-off, SHAP and LIME reference hashes, screenshots, model card, fairness tables, README and report must describe the same release and clearly label historical evidence. A model change needs matching explanations and renewed tests, rather than loading an old explanation reference with a new predictor. Keep historical results as historical; do not use older staff-form screenshots as evidence of today's customer interface.

6. **Repeat the fresh-environment release check once the final version is fixed.** The 26 November check cannot establish the behaviour of every later modification. Record installed versions, startup, valid/invalid inputs, approval/model-decline/rule-decline notices, explanation reconstruction and the supported workflow for the actual submission. This study does not require new dependencies beyond the existing environment, and the existing `.venv` was preserved.

7. **Produce the submission recording and presentation.** No presentation deck or `.mp4`/`.mov` recording was found in the searched project and University assignment folders. This does not establish that none exists elsewhere. Record the final local app for no more than three minutes. Build a separate 15-minute presentation including Q&A, with a genuine current failure, who pays for each type of error, fairness consequences, why the chosen constraint matters, and what more time/data would change. Use the saved current failure and distinguish its outer-fold error evidence from its full-development app score.

8. **Finish repository and report checks for submission.** The latest changes remain local as requested. When the release is ready, the submitted GitHub URL must contain the corresponding runnable code, requirements and instructions. Credential history was not re-audited by this study; it must not be marked verified on the basis of this comparison. A separate reference-list document exists, but the final report still needs accurate in-text citations supporting its current claims and primary regulatory sources checked for the submission date.

## Suggested decision order

Review the model-versus-policy trade-off first, then settle the release and its stated validation scope. Update the report and customer next steps against that release. After the release check, capture the recording and final evidence, prepare the presentation, and synchronise the approved repository version. Further exploratory models are less urgent than a correct, consistent submission that can be explained in the Q&A.

This review identifies technical evidence and outstanding deliverables. It is not a guarantee of a grade or a statement that every submission requirement is complete.
