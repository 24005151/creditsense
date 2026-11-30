"""Fixed offline training objectives and feature ablations for the current pipeline."""
import numpy as np

from experiments.income_loan_followup.models import make_pipeline
from experiments.income_loan_followup.run import gate_flags
from src.model.final_model import build_final_pipeline, monotonize

CANDIDATES = ('ebm_all', 'ebm_lambda5', 'ebm_weight4', 'ebm_lambda5_weight4',
              'ebm_passers_only', 'ebm_ratios_instead_of_raw',
              'logistic_all', 'logistic_weight4', 'logistic_passers_only')
OMITTED_RAW = ('existing_debt_gbp', 'monthly_expenses_gbp', 'loan_amount_gbp')


def training_plan(name, X, y):
    """Choose fitting membership/weights from fitting inputs alone, never checking labels."""
    if name not in CANDIDATES:
        raise ValueError('Unknown pipeline experiment candidate.')
    passers = ~gate_flags(X)
    keep = passers if name.endswith('_passers_only') else np.ones(len(X), dtype=bool)
    fitting_X, fitting_y = X.loc[keep], y.loc[keep]
    if set(np.asarray(fitting_y, dtype=int)) != {0, 1}:
        raise ValueError('Each candidate fitting subset must contain both target classes.')
    weights = None
    if name.endswith('_weight4'):
        weights = np.where(passers, 4., 1.)
        # Keep the total fitting weight fixed so reg_lambda is not changed
        # merely by scaling all weights when comparing the 2x2 settings.
        weights = weights / weights.mean()
        assert np.isclose(weights.mean(), 1.)
    return fitting_X, fitting_y, weights


def make_candidate(name):
    if name not in CANDIDATES:
        raise ValueError('Unknown pipeline experiment candidate.')
    if name.startswith('logistic'):
        return make_pipeline('logistic_current')
    pipeline = build_final_pipeline()
    if 'lambda5' in name:
        pipeline.set_params(model__reg_lambda=5.)
    if name == 'ebm_ratios_instead_of_raw':
        columns = pipeline.named_steps['preprocessing'].named_steps['columns']
        columns.transformers = [(group, transformer, [value for value in selected if value not in OMITTED_RAW])
                                for group, transformer, selected in columns.transformers]
    return pipeline


def fit_candidate(name, X, y):
    fitting_X, fitting_y, weights = training_plan(name, X, y)
    pipeline = make_candidate(name)
    kwargs = {} if weights is None else {'model__sample_weight': weights}
    pipeline.fit(fitting_X, fitting_y, **kwargs)
    if name.startswith('ebm'):
        monotonize(pipeline)
    return pipeline, fitting_X, weights
