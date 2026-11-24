"""I load the provisional app cutoffs without reading development records."""

from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from src.core.config import MODELS_DIR, ROOT


POLICY_PATH = ROOT / "reports" / "06_false_flags" / "false_flag_policy.json"
MODEL_PATH = MODELS_DIR / "logistic_baseline.joblib"


@lru_cache(maxsize=1)
def load_app_policy(policy_path=POLICY_PATH, model_path=MODEL_PATH):
    """I refuse a policy that is missing or belongs to a different saved model."""
    policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    if policy.get("status") != "provisional_development_candidate":
        raise ValueError("The app needs a documented provisional development policy.")
    if policy.get("model") != "unweighted_logistic_regression":
        raise ValueError("The app policy is not for the saved logistic model.")
    if policy.get("model_sha256") != sha256(Path(model_path).read_bytes()).hexdigest():
        raise ValueError("The cutoff policy does not match the saved model. Regenerate the false-flag review.")
    for name in ("cutoff", "reference_cutoff"):
        value = policy.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0 < value < 1:
            raise ValueError("The app policy contains an invalid risk cutoff.")
    if policy["cutoff"] <= policy["reference_cutoff"]:
        raise ValueError("The lower-false-flag candidate must have a higher cutoff than the reference.")
    return policy
