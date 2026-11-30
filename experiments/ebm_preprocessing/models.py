"""Offline EBM preprocessing alternatives; the saved application's pipeline is untouched."""
import numpy as np
from sklearn.preprocessing import OneHotEncoder

from src.core.preprocessing import CATEGORIES, _validate_inputs
from src.model.final_model import AffordabilityFeatures, build_final_pipeline, input_names, monotonize
from src.studies.compare_ordinal_encoding import ORDINAL_SCALES

VARIANTS = ('baseline', 'missing_flags', 'native_missing', 'native_categories',
            'native_categories_flags', 'ordinal_both')
FLAGS = ('savings_balance_missing', 'address_tenure_missing')


class PreprocessingFeatures(AffordabilityFeatures):
    """Capture missingness before imputation; retain validated structural zeros."""

    def __init__(self, variant='baseline'):
        self.variant = variant

    def transform(self, X):
        raw = _validate_inputs(X)
        frame = super().transform(X)
        if self.variant in ('missing_flags', 'native_categories_flags'):
            frame[FLAGS[0]] = raw.savings_balance_gbp.isna().astype(int)
            frame[FLAGS[1]] = raw.years_at_current_address.isna().astype(int)
        if self.variant == 'native_missing':
            # The parent learned a fitting-only savings median, but this variant
            # deliberately does not use it: EBM learns a separate missing bin.
            frame['savings_balance_gbp'] = raw.savings_balance_gbp
        if self.variant == 'ordinal_both':
            for column, spec in ORDINAL_SCALES.items():
                positions = {value: i for i, value in enumerate(spec['scale'])}
                outside = raw[column].eq(spec['off_scale'])
                frame[spec['score']] = raw[column].map(positions).where(~outside, 0).astype(float)
                frame[spec['flag']] = outside.astype(int)
        return frame

    def get_feature_names_out(self, input_features=None):
        names = list(super().get_feature_names_out(input_features))
        if self.variant in ('missing_flags', 'native_categories_flags'):
            names.extend(FLAGS)
        if self.variant == 'ordinal_both':
            names.extend(spec[key] for spec in ORDINAL_SCALES.values() for key in ('score', 'flag'))
        return np.asarray(names, dtype=object)


def make_variant(variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown EBM preprocessing variant.')
    pipeline = build_final_pipeline()
    if variant == 'baseline':
        return pipeline
    pipeline.set_params(preprocessing__features=PreprocessingFeatures(variant))
    columns = pipeline.named_steps['preprocessing'].named_steps['columns']
    changed = []
    for group, transformer, selected in columns.transformers:
        selected = list(selected)
        if group == 'binary' and variant in ('missing_flags', 'native_categories_flags'):
            selected.extend(FLAGS)
        if variant == 'ordinal_both':
            if group == 'numeric':
                selected.extend(spec['score'] for spec in ORDINAL_SCALES.values())
            elif group == 'binary':
                selected.extend(spec['flag'] for spec in ORDINAL_SCALES.values())
            elif group == 'categorical':
                selected = [name for name in selected if name not in ORDINAL_SCALES]
                transformer = OneHotEncoder(categories=[CATEGORIES[name] for name in selected],
                                            drop='first', handle_unknown='error', sparse_output=False)
        if group == 'categorical' and variant.startswith('native_categories'):
            transformer = 'passthrough'
        changed.append((group, transformer, selected))
    columns.transformers = changed
    if variant == 'native_missing':
        pipeline.set_params(preprocessing__columns__numeric__imputer='passthrough')
    if variant.startswith('native_categories'):
        # Names and types explicitly distinguish unordered categorical strings
        # from numerical quantities; every off-scale level remains distinct.
        names = [name for _, _, selected in changed for name in selected]
        types = ['nominal' if name in CATEGORIES else 'auto' for name in names]
        pipeline.set_params(model__feature_names=names, model__feature_types=types)
    return pipeline


def fit_variant(variant, X, y):
    pipeline = make_variant(variant).fit(X, y)
    monotonize(pipeline)
    model = pipeline.named_steps['model']
    assert len(model.term_features_) == len(input_names(pipeline))
    return pipeline
