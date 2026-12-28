"""Local and global explanation helpers for Fake Job Posting Detection.

Supports exact additive explanations for:
- Linear models (LogisticRegression, Calibrated LinearSVC averaging base linear coefs)
- LightGBM models (exact TreeSHAP via ``pred_contrib=True``)
"""

from __future__ import annotations

import html
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from src.features import (
    TOKEN_MAP_DISPLAY,
    EMSCAD_EMAIL_RE,
    EMSCAD_PHONE_RE,
    EMSCAD_URL_RE,
    REAL_EMAIL_RE,
    REAL_PHONE_RE,
    REAL_URL_RE,
    ensure_input_frame,
)

STRUCTURED_LABELS = {
    "telecommuting": "Remote / telecommuting flag",
    "has_company_logo": "Has company logo",
    "has_questions": "Has screening questions",
    "present_company_profile": "Company profile provided",
    "present_requirements": "Requirements provided",
    "present_benefits": "Benefits provided",
    "present_salary_range": "Salary range provided",
    "present_department": "Department provided",
    "present_location": "Location provided",
    "present_employment_type": "Employment type provided",
    "present_required_experience": "Experience level provided",
    "present_required_education": "Education level provided",
    "present_industry": "Industry provided",
    "present_function": "Job function provided",
    "missing_metadata_count": "Number of blank metadata fields",
    "log_title_len": "Title length",
    "log_company_profile_len": "Company profile length",
    "log_description_len": "Description length",
    "log_requirements_len": "Requirements length",
    "log_benefits_len": "Benefits length",
    "log_total_words": "Total word count",
    "log_exclamation_count": "Exclamation mark count",
    "upper_word_ratio": "ALL-CAPS word ratio",
    "log_money_mentions": "Salary/money mentions in text",
    "log_email_mentions": "Email mentions in text",
    "log_phone_mentions": "Phone mentions in text",
    "log_url_mentions": "URL/link mentions in text",
}

CAT_PREFIX_LABELS = {
    "employment_type": "Employment type",
    "required_experience": "Experience",
    "required_education": "Education",
    "industry": "Industry",
    "function": "Function",
    "country": "Country",
}


def humanize_feature_name(raw_name: str) -> tuple[str, str]:
    """Return ``(category, display_label)`` for a transformed feature name."""
    if raw_name.startswith("body_tfidf__"):
        term = raw_name[len("body_tfidf__") :]
        term = " ".join(TOKEN_MAP_DISPLAY.get(t, t) for t in term.split())
        return "Text phrase", f'"{term}"'
    if raw_name.startswith("title_tfidf__"):
        term = raw_name[len("title_tfidf__") :]
        term = " ".join(TOKEN_MAP_DISPLAY.get(t, t) for t in term.split())
        return "Title phrase", f'"{term}" (in title)'
    if raw_name.startswith("structured__"):
        key = raw_name[len("structured__") :]
        return "Metadata / style", STRUCTURED_LABELS.get(key, key.replace("_", " ").title())
    if raw_name.startswith("cat__"):
        rest = raw_name[len("cat__") :]
        for prefix, label in CAT_PREFIX_LABELS.items():
            tag = f"{prefix}_"
            if rest.startswith(tag):
                val = rest[len(tag) :]
                return "Category", f"{label}: {val}"
        return "Category", rest
    return "Other", raw_name


def _get_linear_weights(estimator: Any) -> tuple[np.ndarray, float] | None:
    """Extract (coef, intercept) from LogisticRegression, LinearSVC, or CalibratedClassifierCV."""
    if hasattr(estimator, "coef_") and hasattr(estimator, "intercept_"):
        return np.asarray(estimator.coef_[0], dtype=np.float64), float(estimator.intercept_[0])
    if hasattr(estimator, "calibrated_classifiers_"):
        coefs = []
        intercepts = []
        for cc in estimator.calibrated_classifiers_:
            base = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if base is not None and hasattr(base, "coef_") and hasattr(base, "intercept_"):
                coefs.append(np.asarray(base.coef_[0], dtype=np.float64))
                intercepts.append(float(base.intercept_[0]))
        if coefs:
            return np.mean(coefs, axis=0), float(np.mean(intercepts))
    return None


def compute_local_contributions(
    pipeline: Any,
    feature_names: list[str],
    posting_df: pd.DataFrame,
    top_k: int = 12,
) -> dict[str, Any]:
    """Compute exact per-feature contributions pushing a posting toward fraud (+) or real (-)."""
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    X_df = ensure_input_frame(posting_df)
    X_vec = pre.transform(X_df)

    # Exact TreeSHAP for LightGBM (returns csr_matrix when given sparse input)
    if clf.__class__.__name__ == "LGBMClassifier":
        shap_vals = clf.predict(X_vec, pred_contrib=True)
        shap_dense = shap_vals.toarray() if sparse.issparse(shap_vals) else np.asarray(shap_vals)
        row_contrib = np.asarray(shap_dense[0, :-1], dtype=np.float64)
        base_value = float(shap_dense[0, -1])
        method = "TreeSHAP (LightGBM exact log-odds)"
    else:
        weights = _get_linear_weights(clf)
        if weights is None:
            return {
                "method": "Unavailable for this estimator",
                "base_value": 0.0,
                "risk_signals": [],
                "trust_signals": [],
                "phrase_scores": {},
            }
        coef, intercept = weights
        if sparse.issparse(X_vec):
            row = X_vec.tocsr()[0]
            row_contrib = np.zeros(len(feature_names), dtype=np.float64)
            row_contrib[row.indices] = row.data * coef[row.indices]
        else:
            row_contrib = np.asarray(X_vec[0], dtype=np.float64) * coef
        base_value = intercept
        method = "Exact additive log-odds (weight * feature)"

    # Rank active non-zero contributions
    nonzero_idx = np.flatnonzero(np.abs(row_contrib) > 1e-6)
    pos_idx = nonzero_idx[row_contrib[nonzero_idx] > 0]
    neg_idx = nonzero_idx[row_contrib[nonzero_idx] < 0]

    pos_sorted = pos_idx[np.argsort(row_contrib[pos_idx])[::-1]][:top_k]
    neg_sorted = neg_idx[np.argsort(row_contrib[neg_idx])][:top_k]

    def _pack(indices: np.ndarray) -> list[dict[str, Any]]:
        items = []
        for idx in indices:
            raw = feature_names[idx]
            group, label = humanize_feature_name(raw)
            items.append(
                {
                    "feature": raw,
                    "group": group,
                    "label": label,
                    "contribution": float(row_contrib[idx]),
                }
            )
        return items

    # Aggregate TF-IDF phrase scores for inline HTML highlighting
    phrase_scores: dict[str, float] = {}
    for idx in nonzero_idx:
        raw = feature_names[idx]
        score = float(row_contrib[idx])
        if raw.startswith("body_tfidf__"):
            term = raw[len("body_tfidf__") :]
            phrase_scores[term] = phrase_scores.get(term, 0.0) + score
        elif raw.startswith("title_tfidf__"):
            term = raw[len("title_tfidf__") :]
            phrase_scores[term] = phrase_scores.get(term, 0.0) + score

    return {
        "method": method,
        "base_value": base_value,
        "risk_signals": _pack(pos_sorted),
        "trust_signals": _pack(neg_sorted),
        "phrase_scores": phrase_scores,
    }


def compute_global_top_features(
    pipeline: Any,
    feature_names: list[str],
    top_n: int = 20,
) -> dict[str, list[dict[str, Any]]]:
    """Extract global top risk-driving and trust-driving features from the fitted model."""
    clf = pipeline.named_steps["classifier"]
    weights = _get_linear_weights(clf)
    if weights is not None:
        coef, _ = weights
        pos_idx = np.argsort(coef)[::-1][:top_n]
        neg_idx = np.argsort(coef)[:top_n]
        return {
            "kind": "Linear log-odds coefficients",
            "top_risk": [
                {
                    "feature": feature_names[i],
                    "group": humanize_feature_name(feature_names[i])[0],
                    "label": humanize_feature_name(feature_names[i])[1],
                    "weight": float(coef[i]),
                }
                for i in pos_idx
                if coef[i] > 0
            ],
            "top_trust": [
                {
                    "feature": feature_names[i],
                    "group": humanize_feature_name(feature_names[i])[0],
                    "label": humanize_feature_name(feature_names[i])[1],
                    "weight": float(coef[i]),
                }
                for i in neg_idx
                if coef[i] < 0
            ],
        }

    # Fallback for tree models (unsigned importance)
    if hasattr(clf, "feature_importances_"):
        imp = np.asarray(clf.feature_importances_, dtype=np.float64)
        top_idx = np.argsort(imp)[::-1][:top_n]
        return {
            "kind": "Feature importance (split/gain)",
            "top_risk": [
                {
                    "feature": feature_names[i],
                    "group": humanize_feature_name(feature_names[i])[0],
                    "label": humanize_feature_name(feature_names[i])[1],
                    "weight": float(imp[i]),
                }
                for i in top_idx
                if imp[i] > 0
            ],
            "top_trust": [],
        }

    return {"kind": "Unavailable", "top_risk": [], "top_trust": []}


def highlight_text_html(
    raw_text: str,
    phrase_scores: dict[str, float],
    max_phrases: int = 35,
) -> str:
    """Render HTML with red (fraud signal) and green (trust signal) phrase highlights.

    Properly escapes all input text first so user-supplied HTML cannot execute.
    """
    if not raw_text or not raw_text.strip():
        return "<em style='color:#94a3b8;'>Not provided</em>"

    # Keep strongest positive and negative phrases, excluding canonical tokens from direct raw match
    # unless mapped back to contact regexes.
    ranked = sorted(
        (
            (term, score)
            for term, score in phrase_scores.items()
            if abs(score) >= 0.04 and term not in TOKEN_MAP_DISPLAY
        ),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:max_phrases]

    # Prefer longer bigrams over unigrams when matching spans
    ranked.sort(key=lambda kv: len(kv[0]), reverse=True)

    # Escape entire text safely first
    text = html.escape(raw_text)
    if not ranked:
        return text.replace("\n", "<br>")

    max_abs = max(abs(score) for _, score in ranked) or 1.0

    # Collect non-overlapping character spans on the escaped text
    term_score_map = {term.lower(): score for term, score in ranked}
    pattern_parts = [re.escape(term) for term, _ in ranked if len(term) >= 2]
    if not pattern_parts:
        return text.replace("\n", "<br>")

    combined_re = re.compile(r"(?<!\w)(?:" + "|".join(pattern_parts) + r")(?!\w)", re.IGNORECASE)

    # Optionally tag contact placeholders (email/phone/url) if their canonical tokens scored meaningfully
    special_scores = {
        "email": phrase_scores.get("emailtoken", 0.0),
        "phone": phrase_scores.get("phonetoken", 0.0),
        "url": phrase_scores.get("urltoken", 0.0),
    }

    def _style_span(matched: str, score: float, extra_note: str = "") -> str:
        intensity = min(1.0, max(0.22, abs(score) / max_abs))
        alpha = 0.16 + 0.34 * intensity
        if score > 0:
            bg = f"rgba(239, 68, 68, {alpha:.2f})"
            border = "rgba(239, 68, 68, 0.70)"
            color = "#7f1d1d"
            direction = "risk"
        else:
            bg = f"rgba(16, 185, 129, {alpha:.2f})"
            border = "rgba(16, 185, 129, 0.70)"
            color = "#064e3b"
            direction = "trust"
        title = html.escape(f"{extra_note}{score:+.3f} log-odds ({direction} signal)")
        return (
            f'<mark title="{title}" style="background:{bg}; border-bottom:2px solid {border}; '
            f'color:{color}; padding:1px 4px; border-radius:4px; font-weight:500;">{matched}</mark>'
        )

    # Single-pass replacement avoids corrupting injected HTML attributes
    special_parts = []
    if abs(special_scores["email"]) >= 0.04:
        special_parts.append(f"(?P<__EMAIL__>{EMSCAD_EMAIL_RE.pattern}|{REAL_EMAIL_RE.pattern})")
    if abs(special_scores["phone"]) >= 0.04:
        special_parts.append(f"(?P<__PHONE__>{EMSCAD_PHONE_RE.pattern}|{REAL_PHONE_RE.pattern})")
    if abs(special_scores["url"]) >= 0.04:
        special_parts.append(f"(?P<__URL__>{EMSCAD_URL_RE.pattern}|{REAL_URL_RE.pattern})")

    full_pattern = "|".join(special_parts + [f"(?P<__TERM__>{combined_re.pattern})"])
    master_re = re.compile(full_pattern, re.IGNORECASE)

    def _replace(match: re.Match[str]) -> str:
        text_val = match.group(0)
        if match.lastgroup == "__EMAIL__":
            return _style_span(text_val, special_scores["email"], "[Email contact] ")
        if match.lastgroup == "__PHONE__":
            return _style_span(text_val, special_scores["phone"], "[Phone number] ")
        if match.lastgroup == "__URL__":
            return _style_span(text_val, special_scores["url"], "[URL link] ")
        score = term_score_map.get(text_val.lower(), 0.0)
        if score == 0.0:
            return text_val
        return _style_span(text_val, score)

    highlighted = master_re.sub(_replace, text)
    return highlighted.replace("\n", "<br>")
