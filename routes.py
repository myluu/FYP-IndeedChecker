from __future__ import annotations

import html
import re

from flask import request, render_template
from scipy.sparse import hstack

from features import extract_fraud_indicators, rule_based_fraud_flag
from model_loader import load_bundle, CLASSIFIER_FILES

# Map form values → internal keys used by model_loader
_CLASSIFIER_MAP = {
    "MLPClassifier": "MLP",
    "PassiveAggressiveClassifier": "PA",
    "GradientBoostingClassifier": "GB",
    "LogisticRegression": "LR",
}

_MAX_TEXT_LENGTH = 50_000   # characters
_MAX_URL_LENGTH = 2_048

def _sanitize_text(text: str) -> str:
    """Strip control characters and excessive whitespace. Does NOT HTML-escape — Jinja2 handles that."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text.strip()

def _resolve_classifier(form_value: str | None) -> str:
    if not form_value:
        return "LR"
    key = _CLASSIFIER_MAP.get(form_value.strip())
    return key if key else "LR"

def _run_prediction(text: str, classifier_key: str):
    """
    Vectorize *text*, run the selected classifier, apply rule override.
    Returns (result_label, fraud_reasons, classifier_name).
    """
    bundle = load_bundle(classifier_key)
    tfidf_vec = bundle.vectorizer.transform([text])
    indicator_vec, _, counts = extract_fraud_indicators(text)
    full_input = hstack([tfidf_vec, indicator_vec])

    pred = int(bundle.model.predict(full_input)[0])
    rule_flag, reasons = rule_based_fraud_flag(counts)
    result = "Fraudulent" if (pred == 1 or rule_flag) else "Legitimate"
    return result, reasons, bundle.name

def init_routes(app):

    @app.route("/")
    @app.route("/index")
    def index():
        return render_template("index.html")

    # Text Prediction Page
    @app.route("/textprediction")
    def textprediction():
        return render_template("textprediction.html")

    @app.route("/textpredict", methods=["POST"])
    def textpredict():
        raw_text = request.form.get("text", "")
        classifier_form = request.form.get("Model", "")

        # --- Input validation ---
        if not raw_text.strip():
            return render_template("error.html", message="Please paste a job description."), 400

        if len(raw_text) > _MAX_TEXT_LENGTH:
            return render_template(
                "error.html",
                message=f"Text is too long (max {_MAX_TEXT_LENGTH:,} characters).",
            ), 400

        text = _sanitize_text(raw_text)

        # --- Prediction ---
        try:
            classifier_key = _resolve_classifier(classifier_form)
            result, reasons, clf_name = _run_prediction(text, classifier_key)
        except FileNotFoundError as e:
            return render_template("error.html", message=str(e)), 503
        except Exception as e:
            return render_template("error.html", message=f"Prediction error: {e}"), 500

        return render_template(
            "liveresult.html",
            prediction_text=result,
            description=text,
            input_label="Job Description (Pasted)",
            fraud_reasons=reasons if result == "Fraudulent" else [],
            classifier_name=clf_name,
        )

    # Prediction Result Page
    @app.route("/liveresult")
    def liveresult():
        return render_template("liveresult.html")

    # Model Performance Page
    @app.route("/performance")
    def performance():
        return render_template("performance.html")

    # Exploratory Data Analysis Page
    @app.route("/chart")
    def chart():
        return render_template("chart.html")