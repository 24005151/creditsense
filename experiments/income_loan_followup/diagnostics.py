"""Post-run exploratory diagnostics of the unchanged live EBM; no fitting or deployment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.core.config import ROOT,ID_COL,TARGET
from src.core.preprocessing import INPUT_COLUMNS,select_model_inputs
from src.model.final_model import load_final_model,load_final_policy
from src.model.assess_final import assess,technical_summary
from src.model.application_policy import cash_flow_lower_bound
from experiments.income_loan_followup.run import gate_flags,metrics

DIRECTORY=ROOT/'experiments/income_loan_followup/results'

def main():
    data=pd.read_csv(ROOT/'data/processed/train.csv',float_precision='round_trip')
    saved=pd.read_csv(ROOT/'reports/14_final_model/final_model_oof_predictions.csv',float_precision='round_trip')
    d=data.merge(saved[[ID_COL,'probability']].rename(columns={'probability':'oof_probability'}),on=ID_COL,validate='one_to_one')
    gate=gate_flags(d);p=d.oof_probability.to_numpy();y=d[TARGET].to_numpy();base=load_final_policy()['cutoff']
    original=metrics(y,p,(p>=base)|gate)
    rows=[]
    for cutoff in np.unique(np.r_[base,p[(~gate)&(p>=base)],np.nextafter(1.,2.)]):
        row=dict(cutoff=float(cutoff),**metrics(y,p,(p>=cutoff)|gate))
        row.update(defaults_lost=original['tp']-row['tp'],false_flags_removed=original['fp']-row['fp'])
        rows.append(row)
    pd.DataFrame(rows).to_csv(DIRECTORY/'current_ebm_cutoff_diagnostics.csv',index=False,float_format='%.17g')
    subset=d.loc[(~gate)&d[TARGET].eq(0)&d.oof_probability.ge(base)].copy()
    subset['live_probability']=load_final_model().predict_proba(select_model_inputs(subset))[:,1]
    show=subset.loc[subset.live_probability.ge(base)].sort_values('oof_probability').head(1)
    if not len(show):return
    row=show.iloc[0];record={name:row[name].item() if isinstance(row[name],np.generic) else row[name] for name in INPUT_COLUMNS}
    result=assess(record)
    # The broad 27 November rule this example was chosen under (replaced on 6 December, Entry 57).
    cash=cash_flow_lower_bound(record)
    assert result['application_status']=='Declined' and cash['passes_lower_bound']
    pd.DataFrame([record]).to_csv(DIRECTORY/'current_bad_case_inputs.csv',index=False)
    obj={'application_id':row[ID_COL],'recorded_default_within_24m':0,'oof_probability':float(row.oof_probability),
         'current_full_development_probability':result['probability'],'cutoff':base,'application_status':result['application_status'],
         'affordability':cash,'notice':result['notice'],'technical_explanation':technical_summary(result),
         'notice_reasons':result['notice_reasons'],'scope':'Development error; full-development illustration has trained on this row; OOF error evidence remains separate'}
    (DIRECTORY/'current_bad_case.json').write_text(json.dumps(obj,indent=2)+'\n')
    text=f'''# Current application failure example

This synthetic development record, **{row[ID_COL]}**, has no recorded default within 24 months. Its out-of-fold default estimate is **{row.oof_probability:.4%}**, above the fixed **{base:.4%}** model cut-off. Its label therefore identifies a default-prediction false flag. A non-default label does not establish full repayment or prove real affordability.

The current saved model was trained on all development rows, including this one, and gives **{result['probability']:.4%}**. That is an illustration of current app behaviour, not an independent assessment of this applicant. Both versions decline. The two scores must be labelled separately in the demonstration.

This record passes the added repayment lower bound: gross monthly income £{cash['gross_monthly_income']:,.2f} minus declared expenses £{cash['declared_monthly_expenses']:,.2f} minus principal £{cash['monthly_principal']:,.2f} leaves £{cash['remaining_before_tax_interest_and_other_costs']:,.2f}, before tax, interest, fees and missing commitments. The decline is therefore caused by the model, not by the repayment veto.

The 20 application inputs are in `current_bad_case_inputs.csv`; the ID and label are excluded. `current_bad_case.json` retains the current notice, technical explanation and scope. The stable model reason groups are {', '.join(result['notice_reasons'])}. The unchanged app's SHAP baseline and contributions reconstruct its score, but explain the predictor rather than causes of default.

For the scenario discussion, the consequence is loss of access to the requested credit for someone labelled non-defaulting in the supplied observation window. The example supports a concrete discussion of error costs, explanation limits and the need for a way to challenge information or a decision. It does not demonstrate that any proposed human review would correct the error.

This record was selected after studying development errors; it is a deliberate failure illustration, not a representative sample or another reserved test.
'''
    (DIRECTORY/'current_bad_case.md').write_text(text)
    (DIRECTORY/'diagnostic_scope.json').write_text(json.dumps({'date':'2026-11-27','scope':'post-run exploratory development diagnostics','predictor_fitted':False,'reserved_test_used':False,'live_app_changed':False,'current_gate_passing_oof_false_flags':len(subset),'also_declined_by_full_development_model':int(subset.live_probability.ge(base).sum())},indent=2)+'\n')

if __name__=='__main__':main()
