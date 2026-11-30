# Pipeline evidence

27 November 2026. The new experiments, software checks and generated figure are separate evidence types.

| Evidence | What it establishes |
| --- | --- |
| [Generated comparison figure](figures/pipeline_comparison.png) | Count differences from the matched EBM control across 4,800 development records. The rule-alone baseline remains visible. This is a scientific plot, not a screenshot. |
| [Training log](../../experiments/pipeline_followup/results/training-log.txt) | Completed five-outer/three-inner-fold comparison: 180 base fits, nine fixed candidates and rule-alone control. No live artifact replaced. |
| [Pre-integration tests](../../experiments/pipeline_followup/results/software-tests.txt) | 45 tests: 16 new experiment, 20 output-protection and nine existing final-model checks. Includes fitting a temporary small-sample version. |
| [VS Code terminal test log](../../experiments/pipeline_followup/results/terminal-software-tests.txt) | Separate focused 45-test run from the actual project terminal. This is a recorded text log; no new screenshot is claimed. |
| [Integrated tests](../../experiments/pipeline_followup/results/integrated-software-tests.txt) | 58 tests after copying into the actual project: the same 45 plus 13 reserved-evaluation infrastructure tests using invented cohorts. The real reserved evaluation was not repeated. |
| [Independent reconstruction](../../experiments/pipeline_followup/results/verification.json) | Actual fitting rows, conditional membership, input-only weights, medians, 100 inner cut-offs, saved outcomes/groups and 2,100 stress decisions. No fitting or reserved input. |
| [Default-training refusal](../../experiments/pipeline_followup/results/training_output_check.json) | Existing live outputs are refused before any CSV parsing or fitting; model/seed/policy/reference fingerprints remain unchanged. |
| [Preservation receipt](../../experiments/pipeline_followup/results/preservation-check.json) | Only the offline training utility and its README instructions changed among existing files. All other original files and Git HEAD are preserved. |

A native screenshot was attempted, but the capture continued to show an earlier terminal display rather than the completed current test run. No new screenshot was added or relabelled as evidence of these tests. The genuine terminal log, integrated test log and generated plot are retained.

Software pass counts, model fitting counts and predictive performance are reported separately. Earlier screenshots remain historical evidence for their own versions.
