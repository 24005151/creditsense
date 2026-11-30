# Current application failure example

This synthetic development record, **APP-005602**, has no recorded default within 24 months. Its out-of-fold default estimate is **56.3675%**, above the fixed **54.9975%** model cut-off. Its label therefore identifies a default-prediction false flag. A non-default label does not establish full repayment or prove real affordability.

The current saved model was trained on all development rows, including this one, and gives **60.5819%**. That is an illustration of current app behaviour, not an independent assessment of this applicant. Both versions decline. The two scores must be labelled separately in the demonstration.

This record passes the added repayment lower bound: gross monthly income £3,281.67 minus declared expenses £3,090.00 minus principal £131.25 leaves £60.42, before tax, interest, fees and missing commitments. The decline is therefore caused by the model, not by the repayment veto.

The 20 application inputs are in `current_bad_case_inputs.csv`; the ID and label are excluded. `current_bad_case.json` retains the current notice, technical explanation and scope. The stable model reason groups are Repayment history, Expenses compared with income, Debt compared with income. The unchanged app's SHAP baseline and contributions reconstruct its score, but explain the predictor rather than causes of default.

For the scenario discussion, the consequence is loss of access to the requested credit for someone labelled non-defaulting in the supplied observation window. The example supports a concrete discussion of error costs, explanation limits and the need for a way to challenge information or a decision. It does not demonstrate that any proposed human review would correct the error.

This record was selected after studying development errors; it is a deliberate failure illustration, not a representative sample or another reserved test.
