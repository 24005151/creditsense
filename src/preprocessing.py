"""This is a compatibility alias: the saved models were pickled when this module lived here.

Pickle stores a class's import path, so models/logistic_baseline.joblib and
models/decision_tree_comparison.joblib look for src.preprocessing.ApplicationFeatures.
This alias lets both files load byte-for-byte unchanged, which keeps their SHA-256
fingerprints, the SHAP and LIME references and the app's cutoff policy valid.
New code imports src.core.preprocessing. The alias can be removed once the models
are retrained and saved again.
"""
import sys

from src.core import preprocessing as _preprocessing

# I point this name at the moved module itself, so every class and function resolves
# to the same object whichever path a saved model uses.
sys.modules[__name__] = _preprocessing
