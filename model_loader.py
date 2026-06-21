from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

# To save and load ML models
import joblib

# Available classifier files
# Maps classifier names to model files
CLASSIFIER_FILES = {
    "MLP": "MLP.joblib",
    "PA": "PA.joblib",
    "GB": "GB.joblib",
    "LR": "classifier.joblib",
}

# If the user does not specify a model, LR will be used
DEFAULT_CLASSIFIER = "LR"

# Create a structured container
@dataclass
class ModelBundle:
    vectorizer: object
    model: object
    name: str

# Store already-loaded models in memory
# To avoid loading files repeatedly
_BUNDLES: dict[str, ModelBundle] = {}

# Helper function for building file paths
def _artifact_path(filename: str) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "models", filename)

# Load vectorizer and model
def load_bundle(classifier_key: str = DEFAULT_CLASSIFIER) -> ModelBundle:
    # Makes input uppercase (mlp > MLP)
    key = classifier_key.upper() if classifier_key else DEFAULT_CLASSIFIER
    if key not in CLASSIFIER_FILES:
        key = DEFAULT_CLASSIFIER

    if key in _BUNDLES:
        return _BUNDLES[key]

    vectorizer_path = _artifact_path("tfidf.joblib")
    model_filename = CLASSIFIER_FILES[key]
    model_path = _artifact_path(model_filename)

    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(
            f"Vectorizer not found at `{vectorizer_path}`. "
        )
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model `{model_filename}` was not found. "
        )

    vectorizer = joblib.load(vectorizer_path)
    model = joblib.load(model_path)

    bundle = ModelBundle(vectorizer=vectorizer, model=model, name=key)
    _BUNDLES[key] = bundle
    return bundle