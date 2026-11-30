"""Development-only candidates with shared, application-time cashflow features."""
from copy import deepcopy
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from src.core.preprocessing import BINARY_COLUMNS, CATEGORIES, NUMERIC_COLUMNS, RATIO_COLUMNS, build_model_pipeline
from src.model.final_model import AFFORDABILITY, AffordabilityFeatures, EBM_PARAMETERS, INCREASING, DECREASING, input_names

CASH_FEATURES=('combined_outgoings_to_income','remaining_monthly_income')
BASE_SERIES=('logistic_current','logistic_cashflow','tree_cashflow','forest_cashflow',
             'hist_cashflow','hist_monotone_cashflow','hist_additive_monotone_cashflow',
             'ebm_current','ebm_cashflow','ebm_regularised_cashflow',
             'mlp_cashflow_42','mlp_cashflow_43','mlp_cashflow_44')
INCREASE=(*INCREASING,CASH_FEATURES[0])
DECREASE=(*DECREASING,CASH_FEATURES[1])

class CashflowFeatures(AffordabilityFeatures):
    def transform(self,X):
        frame=super().transform(X)
        monthly=frame['annual_income_gbp']/12
        principal=frame['loan_amount_gbp']/frame['loan_term_months']
        frame[CASH_FEATURES[0]]=(frame['monthly_expenses_gbp']+principal)/monthly
        frame[CASH_FEATURES[1]]=monthly-frame['monthly_expenses_gbp']-principal
        if not np.isfinite(frame[list(CASH_FEATURES)].to_numpy()).all():
            raise ValueError('Cashflow features must be finite.')
        return frame
    def get_feature_names_out(self,input_features=None):
        return np.asarray([*super().get_feature_names_out(input_features),*CASH_FEATURES],dtype=object)

def feature_names(cashflow):
    numeric=[*NUMERIC_COLUMNS,*RATIO_COLUMNS,AFFORDABILITY,* (CASH_FEATURES if cashflow else ())]
    return [*numeric,*BINARY_COLUMNS,*[f'{name}_{level}' for name,levels in CATEGORIES.items() for level in levels[1:]]]

def describe_series(series):
    if series not in BASE_SERIES:raise ValueError(f'Unknown experiment candidate: {series}')
    family=('EBM' if series.startswith('ebm') else 'MLP' if series.startswith('mlp') else
            'Logistic' if series.startswith('logistic') else 'Tree' if series.startswith('tree') else
            'Random forest' if series.startswith('forest') else 'Histogram boosting')
    additive=family in ['EBM','Logistic'] or series.startswith('hist_additive')
    return dict(family=family,cashflow_features=not series.endswith('_current'),
                additive=additive,monotone=family=='EBM' or 'monotone' in series,
                eligibility=('candidate requiring matching explanations and validation before deployment' if additive or family=='Tree'
                             else 'performance benchmark outside the current intrinsic-interpretability constraint'))

def make_pipeline(series):
    info=describe_series(series);cash=info['cashflow_features']
    if series.startswith('ebm'):
        from interpret.glassbox import ExplainableBoostingClassifier
        params=dict(EBM_PARAMETERS)
        if series=='ebm_regularised_cashflow':params.update(max_bins=64,min_samples_leaf=20,reg_lambda=5.0)
        estimator=ExplainableBoostingClassifier(**params)
    elif series.startswith('tree'):
        estimator=DecisionTreeClassifier(max_depth=3,min_samples_leaf=50,random_state=42)
    elif series.startswith('forest'):
        estimator=RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=20,
                                        max_features='sqrt',n_jobs=1,random_state=42)
    elif series.startswith('hist'):
        params=dict(max_iter=100,learning_rate=.1,max_leaf_nodes=15,min_samples_leaf=20,
                    l2_regularization=1.,categorical_features=None,early_stopping=False,random_state=42)
        if 'monotone' in series:
            params['monotonic_cst']=[1 if name in INCREASE else -1 if name in DECREASE else 0 for name in feature_names(cash)]
        if series.startswith('hist_additive'):params['interaction_cst']='no_interactions'
        estimator=HistGradientBoostingClassifier(**params)
    elif series.startswith('mlp'):
        estimator=MLPClassifier(hidden_layer_sizes=(4,),activation='tanh',alpha=10.,solver='lbfgs',
                                max_iter=5000,max_fun=100000,tol=1e-5,early_stopping=False,
                                random_state=int(series.rsplit('_',1)[1]))
    else:estimator=None
    pipeline=build_model_pipeline(estimator)
    pipeline.set_params(preprocessing__features=CashflowFeatures() if cash else AffordabilityFeatures())
    columns=pipeline.named_steps['preprocessing'].named_steps['columns']
    columns.transformers=[(group,transformer,[*selected,*([AFFORDABILITY,* (CASH_FEATURES if cash else ())] if group=='numeric' else [])])
                          for group,transformer,selected in columns.transformers]
    if info['family'] not in ['Logistic','MLP']:
        pipeline.set_params(preprocessing__columns__numeric__scaler='passthrough')
    return pipeline

def fit_candidate(series,X,y):
    pipeline=make_pipeline(series).fit(X,y)
    if series.startswith('ebm'):
        for index,name in enumerate(input_names(pipeline)):
            if name in INCREASE or name in DECREASE:
                pipeline.named_steps['model'].monotonize(index,increasing=name in INCREASE,passthrough=0.)
    return pipeline
