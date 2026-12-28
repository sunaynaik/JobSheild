"""Shared feature engineering and preprocessing utilities for Fake Job Posting Detection.

All custom transformers inherit from scikit-learn's BaseEstimator/TransformerMixin and
implement ``get_feature_names_out`` so pipelines serialize cleanly with joblib and
support exact local feature attribution.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]
BINARY_COLUMNS = ["telecommuting", "has_company_logo", "has_questions"]
CATEGORICAL_COLUMNS = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "country",
]
OPTIONAL_PRESENCE_COLUMNS = [
    "company_profile",
    "requirements",
    "benefits",
    "salary_range",
    "department",
    "location",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]

# Regex patterns that match both EMSCAD anonymized placeholders and real-world postings.
EMSCAD_EMAIL_RE = re.compile(r"#EMAIL_[a-f0-9]+#", re.IGNORECASE)
EMSCAD_PHONE_RE = re.compile(r"#PHONE_[a-f0-9]+#", re.IGNORECASE)
EMSCAD_URL_RE = re.compile(r"#URL_[a-f0-9]+#", re.IGNORECASE)

REAL_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
REAL_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
REAL_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)
HTML_TAG_RE = re.compile(r"<[^>]+>")
MONEY_RE = re.compile(
    r"(?:[$£€]\s?\d|\b\d[\d,]*(?:\.\d+)?\s*(?:usd|eur|gbp|per\s+(?:hour|hr|week|wk|day|month)|/hr|/wk)\b)",
    re.IGNORECASE,
)
CAPS_WORD_RE = re.compile(r"\b[A-Z]{3,}\b")
ALPHA_WORD_RE = re.compile(r"\b[A-Za-z]{3,}\b")
WHITESPACE_RE = re.compile(r"\s+")

# Canonical tokens used inside TF-IDF so real-world contact details match EMSCAD placeholders.
TOKEN_MAP_DISPLAY = {
    "emailtoken": "[Email contact]",
    "phonetoken": "[Phone number]",
    "urltoken": "[URL link]",
}


def extract_country(location_series: pd.Series) -> pd.Series:
    """Extract the 2-letter country prefix from EMSCAD location strings ('US, NY, New York')."""
    values = location_series.fillna("").astype(str).str.strip()
    country = values.str.split(",", n=1).str[0].str.strip().str.upper()
    country = country.where(country.str.len() > 0, "UNKNOWN")
    return country


def _safe_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return df[col].fillna("").astype(str)
    return pd.Series("", index=df.index, dtype=str)


def normalize_text(text: str) -> str:
    """Clean HTML, unify EMSCAD placeholders and real contact info into canonical tokens."""
    if not isinstance(text, str):
        return ""
    cleaned = HTML_TAG_RE.sub(" ", text)
    cleaned = EMSCAD_EMAIL_RE.sub(" emailtoken ", cleaned)
    cleaned = REAL_EMAIL_RE.sub(" emailtoken ", cleaned)
    cleaned = EMSCAD_URL_RE.sub(" urltoken ", cleaned)
    cleaned = REAL_URL_RE.sub(" urltoken ", cleaned)
    cleaned = EMSCAD_PHONE_RE.sub(" phonetoken ", cleaned)
    cleaned = REAL_PHONE_RE.sub(" phonetoken ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def build_group_keys(df: pd.DataFrame) -> pd.Series:
    """Return normalized (title + description) keys for leak-free group splitting."""
    title = _safe_series(df, "title").str.lower().str.strip()
    desc = _safe_series(df, "description").str.lower().str.strip()
    title = title.str.replace(WHITESPACE_RE, " ", regex=True)
    desc = desc.str.replace(WHITESPACE_RE, " ", regex=True)
    return title + "||" + desc


def ensure_input_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all expected raw columns exist with clean types."""
    out = df.copy()
    for col in TEXT_COLUMNS + ["salary_range", "department", "location"] + [
        c for c in CATEGORICAL_COLUMNS if c != "country"
    ]:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str).str.strip()

    for col in BINARY_COLUMNS:
        if col not in out.columns:
            out[col] = 0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).clip(0, 1).astype(int)

    if "country" not in out.columns:
        out["country"] = extract_country(out["location"])
    else:
        country_raw = out["country"].fillna("").astype(str).str.strip().str.upper()
        fallback = extract_country(out["location"])
        out["country"] = country_raw.where(country_raw.str.len() > 0, fallback)

    return out


class TextCombiner(BaseEstimator, TransformerMixin):
    """Combine normalized text fields into a single document per posting."""

    def __init__(self, columns: Iterable[str] | None = None, weight_title: int = 2):
        self.columns = tuple(columns) if columns is not None else tuple(TEXT_COLUMNS)
        self.weight_title = weight_title

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = ensure_input_frame(X)
        parts: list[pd.Series] = []
        for col in self.columns:
            series = _safe_series(df, col).map(normalize_text)
            if col == "title" and self.weight_title > 1:
                series = (" " + series).str.repeat(self.weight_title).str.strip()
            parts.append(series)

        combined = parts[0]
        for part in parts[1:]:
            combined = combined + " " + part
        return combined.str.replace(WHITESPACE_RE, " ", regex=True).str.strip().to_numpy()


class SingleTextNormalizer(BaseEstimator, TransformerMixin):
    """Normalize a single text column for field-specific TF-IDF vectorization."""

    def __init__(self, column: str):
        self.column = column

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = ensure_input_frame(X)
        return _safe_series(df, self.column).map(normalize_text).to_numpy()


class StructuredFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract binary flags, missingness indicators, and text-style signals."""

    FEATURE_NAMES: list[str] = [
        "telecommuting",
        "has_company_logo",
        "has_questions",
        *[f"present_{col}" for col in OPTIONAL_PRESENCE_COLUMNS],
        "missing_metadata_count",
        "log_title_len",
        "log_company_profile_len",
        "log_description_len",
        "log_requirements_len",
        "log_benefits_len",
        "log_total_words",
        "log_exclamation_count",
        "upper_word_ratio",
        "log_money_mentions",
        "log_email_mentions",
        "log_phone_mentions",
        "log_url_mentions",
    ]

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.FEATURE_NAMES, dtype=object)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = ensure_input_frame(X)
        n = len(df)
        cols: list[np.ndarray] = []

        for col in BINARY_COLUMNS:
            cols.append(df[col].to_numpy(dtype=np.float64))

        presence_arrays: list[np.ndarray] = []
        for col in OPTIONAL_PRESENCE_COLUMNS:
            present = (_safe_series(df, col).str.strip().str.len() > 0).to_numpy(dtype=np.float64)
            presence_arrays.append(present)
            cols.append(present)

        missing_count = np.sum([1.0 - arr for arr in presence_arrays], axis=0)
        cols.append(missing_count)

        raw_title = _safe_series(df, "title")
        raw_profile = _safe_series(df, "company_profile")
        raw_desc = _safe_series(df, "description")
        raw_req = _safe_series(df, "requirements")
        raw_ben = _safe_series(df, "benefits")

        for s in (raw_title, raw_profile, raw_desc, raw_req, raw_ben):
            cols.append(np.log1p(s.str.len().to_numpy(dtype=np.float64)))

        raw_all = raw_title + " " + raw_profile + " " + raw_desc + " " + raw_req + " " + raw_ben

        word_counts = np.zeros(n, dtype=np.float64)
        excl_counts = np.zeros(n, dtype=np.float64)
        upper_ratios = np.zeros(n, dtype=np.float64)
        money_counts = np.zeros(n, dtype=np.float64)
        email_counts = np.zeros(n, dtype=np.float64)
        phone_counts = np.zeros(n, dtype=np.float64)
        url_counts = np.zeros(n, dtype=np.float64)

        for i, txt in enumerate(raw_all):
            word_counts[i] = len(txt.split())
            excl_counts[i] = txt.count("!")
            alpha_words = ALPHA_WORD_RE.findall(txt)
            if alpha_words:
                caps = CAPS_WORD_RE.findall(txt)
                upper_ratios[i] = len(caps) / len(alpha_words)
            money_counts[i] = len(MONEY_RE.findall(txt))
            email_counts[i] = len(EMSCAD_EMAIL_RE.findall(txt)) + len(REAL_EMAIL_RE.findall(txt))
            phone_counts[i] = len(EMSCAD_PHONE_RE.findall(txt)) + len(REAL_PHONE_RE.findall(txt))
            url_counts[i] = len(EMSCAD_URL_RE.findall(txt)) + len(REAL_URL_RE.findall(txt))

        cols.extend(
            [
                np.log1p(word_counts),
                np.log1p(excl_counts),
                upper_ratios,
                np.log1p(money_counts),
                np.log1p(email_counts),
                np.log1p(phone_counts),
                np.log1p(url_counts),
            ]
        )

        return np.column_stack(cols)


class CategoricalSelector(BaseEstimator, TransformerMixin):
    """Select and fill categorical columns consistently for OneHotEncoder."""

    def __init__(self, columns: Iterable[str] | None = None):
        self.columns = tuple(columns) if columns is not None else tuple(CATEGORICAL_COLUMNS)

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = ensure_input_frame(X)
        out = pd.DataFrame(index=df.index)
        for col in self.columns:
            vals = df[col].fillna("").astype(str).str.strip()
            out[col] = vals.where(vals.str.len() > 0, "MISSING")
        return out


def build_preprocessor(
    max_body_features: int = 15000,
    max_title_features: int = 3000,
) -> ColumnTransformer:
    """Create the multimodal FeatureUnion preprocessor."""
    from sklearn.pipeline import FeatureUnion

    body_text_pipe = Pipeline(
        [
            (
                "combine",
                TextCombiner(
                    columns=("company_profile", "description", "requirements", "benefits"),
                    weight_title=1,
                ),
            ),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.95,
                    max_features=max_body_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
        ]
    )

    title_text_pipe = Pipeline(
        [
            ("title", SingleTextNormalizer(column="title")),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.95,
                    max_features=max_title_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
        ]
    )

    structured_pipe = Pipeline(
        [
            ("extract", StructuredFeatureExtractor()),
            ("scale", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        [
            ("select", CategoricalSelector(columns=CATEGORICAL_COLUMNS)),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=10,
                    sparse_output=True,
                ),
            ),
        ]
    )

    return FeatureUnion(
        [
            ("body_tfidf", body_text_pipe),
            ("title_tfidf", title_text_pipe),
            ("structured", structured_pipe),
            ("cat", categorical_pipe),
        ]
    )


def extract_feature_names(preprocessor) -> list[str]:
    """Extract readable prefixed feature names from the fitted FeatureUnion."""
    names: list[str] = []
    for branch_name, pipe in preprocessor.transformer_list:
        if branch_name == "body_tfidf":
            feats = pipe.named_steps["tfidf"].get_feature_names_out()
            names.extend([f"body_tfidf__{f}" for f in feats])
        elif branch_name == "title_tfidf":
            feats = pipe.named_steps["tfidf"].get_feature_names_out()
            names.extend([f"title_tfidf__{f}" for f in feats])
        elif branch_name == "structured":
            feats = pipe.named_steps["extract"].get_feature_names_out()
            names.extend([f"structured__{f}" for f in feats])
        elif branch_name == "cat":
            feats = pipe.named_steps["onehot"].get_feature_names_out()
            names.extend([f"cat__{f}" for f in feats])
    return names


# Real-world rule-based safety advisories (shown separately from the ML score!).
SAFETY_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "Upfront payment / fee request",
        re.compile(
            r"\b(upfront\s+fee|registration\s+fee|wire\s+transfer|western\s+union|moneygram|gift\s+card|processing\s+fee|security\s+deposit|pay\s+for\s+training|purchase\s+equipment|crypto(?:currency)?\s+payment|bitcoin)\b",
            re.IGNORECASE,
        ),
        "Legitimate employers do not ask candidates to pay fees, wire money, or buy gift cards.",
    ),
    (
        "Messaging-app-only interview",
        re.compile(
            r"\b(whatsapp|telegram|signal\s+app|text\s+only\s+interview|chat\s+interview|google\s+hangouts?)\b",
            re.IGNORECASE,
        ),
        "Scammers frequently move interviews off email/ATS platforms onto chat apps.",
    ),
    (
        "Personal email domain",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|live|aol|protonmail|yandex)\.(?:com|net|org|in|co\.uk)\b",
            re.IGNORECASE,
        ),
        "Uses a free personal email address instead of a verified company domain.",
    ),
    (
        "Sensitive financial / ID details early",
        re.compile(
            r"\b(bank\s+account\s+number|routing\s+number|social\s+security|ssn|credit\s+card\s+detail|aadhaar|pan\s+card|passport\s+scan)\b",
            re.IGNORECASE,
        ),
        "Requests sensitive identity or banking details inside a job listing.",
    ),
    (
        "Check-cashing / reshipping indicator",
        re.compile(
            r"\b(cash\s+(?:a|the)\s+check|deposit\s+(?:a|the)\s+check|reship(?:ping)?|package\s+forwarding|mystery\s+shopper)\b",
            re.IGNORECASE,
        ),
        "Commonly associated with fake-check or reshipping scams.",
    ),
    (
        "Unrealistic guaranteed earnings",
        re.compile(
            r"\b(earn\s+\$?\d{3,}\s*(?:a|per)\s*(?:day|week)|guaranteed\s+income|no\s+experience\s+needed.*\$?\d{3,}|easy\s+money|get\s+paid\s+daily)\b",
            re.IGNORECASE,
        ),
        "Promises unusually high or guaranteed pay with minimal requirements.",
    ),
]


def run_safety_checks(posting: dict) -> list[dict]:
    """Run transparent rule-based checks for modern scam patterns absent in EMSCAD."""
    combined = " ".join(str(posting.get(c, "") or "") for c in TEXT_COLUMNS)
    hits: list[dict] = []
    for label, pattern, advice in SAFETY_RULES:
        matches = sorted({m.group(0) for m in pattern.finditer(combined)})
        if matches:
            hits.append({"rule": label, "matches": matches[:5], "advice": advice})
    return hits
