"""Feature engineering, multimodal and text-only preprocessors, and modern safety rules."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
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
    r"(?:[$£€]\s?\d|\b\d[\d,]*(?:\.\d+)?\s*(?:usd|cad|eur|gbp|inr|aud|per\s+(?:hour|hr|week|wk|day|month)|/hr|/wk|/day)\b)",
    re.IGNORECASE,
)
CAPS_WORD_RE = re.compile(r"\b[A-Z]{3,}\b")
ALPHA_WORD_RE = re.compile(r"\b[A-Za-z]{3,}\b")
REPLY_APPLY_RE = re.compile(
    r"\b(?:reply\s+[\"']?(?:yes|interested|info|hi|hello)|text\s+[\"']?(?:yes|interested)|dm\s+(?:me|us)\s+(?:for|now)|comment\s+interested)\b",
    re.IGNORECASE,
)
SHORT_HOURS_RE = re.compile(
    r"\b(?:\d+\s*[-–to]+\s*\d+\s*(?:hours?|hrs?)\s*(?:per\s*day|a\s*day|daily)|30\s*min(?:ute)?s?\s*(?:a|per)\s*day|time\s+freedom|(?:can\s+be\s+)?done\s+at\s+home\s+anytime|work\s+anytime\s+anywhere)\b",
    re.IGNORECASE,
)
DAILY_PAY_RE = re.compile(
    r"\b(?:[$£€]?\s?\d{2,4}\s*[-–to]+\s*[$£€]?\s?\d{2,4}\s*(?:usd|cad|eur|gbp|inr|aud)?\s*(?:extra\s+)?(?:per\s*day|a\s*day|/day|daily)|earn\s+[$£€]?\s?\d{2,4}\s*(?:extra\s+)?(?:per\s*day|a\s*day|daily))\b",
    re.IGNORECASE,
)
WHITESPACE_RE = re.compile(r"\s+")

TOKEN_MAP_DISPLAY = {
    "emailtoken": "[Email contact]",
    "phonetoken": "[Phone number]",
    "urltoken": "[URL link]",
}


def extract_country(location_series: pd.Series) -> pd.Series:
    values = location_series.fillna("").astype(str).str.strip()
    country = values.str.split(",", n=1).str[0].str.strip().str.upper()
    country = country.where(country.str.len() > 0, "UNKNOWN")
    return country


def _safe_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return df[col].fillna("").astype(str)
    return pd.Series("", index=df.index, dtype=str)


def normalize_text(text: str) -> str:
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
    title = _safe_series(df, "title").str.lower().str.strip()
    desc = _safe_series(df, "description").str.lower().str.strip()
    title = title.str.replace(WHITESPACE_RE, " ", regex=True)
    desc = desc.str.replace(WHITESPACE_RE, " ", regex=True)
    return title + "||" + desc


def ensure_input_frame(df: pd.DataFrame) -> pd.DataFrame:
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
    def __init__(self, columns: Iterable[str] | None = None, weight_title: int = 1):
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
    def __init__(self, column: str):
        self.column = column

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = ensure_input_frame(X)
        return _safe_series(df, self.column).map(normalize_text).to_numpy()


class TextStyleExtractor(BaseEstimator, TransformerMixin):
    """Pure text-style features independent of web-portal metadata fields."""

    FEATURE_NAMES: list[str] = [
        "log_exclamation_count",
        "upper_word_ratio",
        "digit_ratio",
        "punct_ratio",
        "lexical_diversity",
        "avg_word_len",
        "log_money_mentions",
        "log_email_mentions",
        "log_phone_mentions",
        "log_url_mentions",
        "has_reply_apply_cue",
        "has_short_hours_cue",
        "has_daily_pay_cue",
    ]

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.FEATURE_NAMES, dtype=object)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = ensure_input_frame(X)
        n = len(df)
        raw_all = (
            _safe_series(df, "title")
            + " "
            + _safe_series(df, "company_profile")
            + " "
            + _safe_series(df, "description")
            + " "
            + _safe_series(df, "requirements")
            + " "
            + _safe_series(df, "benefits")
        )

        excl = np.zeros(n, dtype=np.float64)
        upper_ratio = np.zeros(n, dtype=np.float64)
        digit_ratio = np.zeros(n, dtype=np.float64)
        punct_ratio = np.zeros(n, dtype=np.float64)
        lex_div = np.zeros(n, dtype=np.float64)
        avg_wlen = np.zeros(n, dtype=np.float64)
        money = np.zeros(n, dtype=np.float64)
        email = np.zeros(n, dtype=np.float64)
        phone = np.zeros(n, dtype=np.float64)
        url = np.zeros(n, dtype=np.float64)
        reply_cue = np.zeros(n, dtype=np.float64)
        short_hrs = np.zeros(n, dtype=np.float64)
        daily_pay = np.zeros(n, dtype=np.float64)

        for i, txt in enumerate(raw_all):
            total_len = max(1, len(txt))
            excl[i] = txt.count("!")
            digits = sum(ch.isdigit() for ch in txt)
            punct = sum(ch in "!?*$/@#%&" for ch in txt)
            digit_ratio[i] = digits / total_len
            punct_ratio[i] = punct / total_len

            words = txt.split()
            if words:
                lex_div[i] = len({w.lower() for w in words}) / len(words)
                avg_wlen[i] = sum(len(w) for w in words) / len(words)

            alpha_words = ALPHA_WORD_RE.findall(txt)
            if alpha_words:
                upper_ratio[i] = len(CAPS_WORD_RE.findall(txt)) / len(alpha_words)

            money[i] = len(MONEY_RE.findall(txt))
            email[i] = len(EMSCAD_EMAIL_RE.findall(txt)) + len(REAL_EMAIL_RE.findall(txt))
            phone[i] = len(EMSCAD_PHONE_RE.findall(txt)) + len(REAL_PHONE_RE.findall(txt))
            url[i] = len(EMSCAD_URL_RE.findall(txt)) + len(REAL_URL_RE.findall(txt))
            reply_cue[i] = 1.0 if REPLY_APPLY_RE.search(txt) else 0.0
            short_hrs[i] = 1.0 if SHORT_HOURS_RE.search(txt) else 0.0
            daily_pay[i] = 1.0 if DAILY_PAY_RE.search(txt) else 0.0

        return np.column_stack(
            [
                np.log1p(excl),
                upper_ratio,
                digit_ratio,
                punct_ratio,
                lex_div,
                avg_wlen,
                np.log1p(money),
                np.log1p(email),
                np.log1p(phone),
                np.log1p(url),
                reply_cue,
                short_hrs,
                daily_pay,
            ]
        )


class StructuredFeatureExtractor(BaseEstimator, TransformerMixin):
    """Full metadata + field presence + length + style features for web-portal listings."""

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
        *TextStyleExtractor.FEATURE_NAMES,
    ]

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.FEATURE_NAMES, dtype=object)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = ensure_input_frame(X)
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
        word_counts = np.array([len(txt.split()) for txt in raw_all], dtype=np.float64)
        cols.append(np.log1p(word_counts))

        style_mat = TextStyleExtractor().transform(df)
        return np.column_stack([*cols, style_mat])


class CategoricalSelector(BaseEstimator, TransformerMixin):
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


def _make_text_branches(
    max_body_words: int = 16000,
    max_body_chars: int = 8000,
    max_title_words: int = 3500,
    max_title_chars: int = 2500,
) -> list[tuple[str, Pipeline]]:
    return [
        (
            "body_tfidf",
            Pipeline(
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
                            max_features=max_body_words,
                            sublinear_tf=True,
                            strip_accents="unicode",
                        ),
                    ),
                ]
            ),
        ),
        (
            "body_char",
            Pipeline(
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
                            analyzer="char_wb",
                            ngram_range=(3, 4),
                            min_df=10,
                            max_df=0.95,
                            max_features=max_body_chars,
                            sublinear_tf=True,
                            strip_accents="unicode",
                        ),
                    ),
                ]
            ),
        ),
        (
            "title_tfidf",
            Pipeline(
                [
                    ("title", SingleTextNormalizer(column="title")),
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            min_df=3,
                            max_df=0.95,
                            max_features=max_title_words,
                            sublinear_tf=True,
                            strip_accents="unicode",
                        ),
                    ),
                ]
            ),
        ),
        (
            "title_char",
            Pipeline(
                [
                    ("title", SingleTextNormalizer(column="title")),
                    (
                        "tfidf",
                        TfidfVectorizer(
                            analyzer="char_wb",
                            ngram_range=(3, 4),
                            min_df=6,
                            max_df=0.95,
                            max_features=max_title_chars,
                            sublinear_tf=True,
                            strip_accents="unicode",
                        ),
                    ),
                ]
            ),
        ),
    ]


def build_preprocessor() -> FeatureUnion:
    """Full multimodal FeatureUnion (word TF-IDF + char TF-IDF + metadata/style + categories)."""
    branches = _make_text_branches()
    branches.extend(
        [
            (
                "structured",
                Pipeline(
                    [
                        ("extract", StructuredFeatureExtractor()),
                        ("scale", StandardScaler()),
                    ]
                ),
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("select", CategoricalSelector(columns=CATEGORICAL_COLUMNS)),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=8,
                                sparse_output=True,
                            ),
                        ),
                    ]
                ),
            ),
        ]
    )
    return FeatureUnion(branches)


def build_text_only_preprocessor() -> FeatureUnion:
    """Portal-independent preprocessor for short posters, flyers, and cropped screenshots."""
    branches = _make_text_branches()
    branches.append(
        (
            "style",
            Pipeline(
                [
                    ("extract", TextStyleExtractor()),
                    ("scale", StandardScaler()),
                ]
            ),
        )
    )
    return FeatureUnion(branches)


def extract_feature_names(preprocessor) -> list[str]:
    names: list[str] = []
    for branch_name, pipe in preprocessor.transformer_list:
        if branch_name in ("body_tfidf", "body_char", "title_tfidf", "title_char"):
            feats = pipe.named_steps["tfidf"].get_feature_names_out()
            names.extend([f"{branch_name}__{f}" for f in feats])
        elif branch_name in ("structured", "style"):
            feats = pipe.named_steps["extract"].get_feature_names_out()
            names.extend([f"{branch_name}__{f}" for f in feats])
        elif branch_name == "cat":
            feats = pipe.named_steps["onehot"].get_feature_names_out()
            names.extend([f"cat__{f}" for f in feats])
    return names


# General modern scam safety rules (separate from the ML probability score).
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
        "Messaging-app or cold-SMS hiring",
        re.compile(
            r"\b(whatsapp|telegram|signal\s+app|text\s+only\s+interview|chat\s+interview|google\s+hangouts?|reply\s+[\"']?(?:yes|interested|info)\b|text\s+[\"']?(?:yes|interested)\b|unknown\s+sender|report\s+spam)\b",
            re.IGNORECASE,
        ),
        "Scammers commonly recruit via unsolicited SMS or move interviews to chat apps.",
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
        "Unrealistic daily pay / ultra-short hours",
        re.compile(
            r"\b(earn\s+[$£€]?\s?\d{2,4}\s*(?:a|per)\s*(?:day|week)|[$£€]?\s?\d{2,4}\s*[-–to]+\s*[$£€]?\s?\d{2,4}\s*(?:usd|cad|eur|gbp|inr|aud)?\s*(?:extra\s+)?(?:per\s*day|a\s*day|/day|daily)|\d+\s*[-–to]+\s*\d+\s*(?:hours?|hrs?)\s*(?:per\s*day|a\s*day|daily)|30\s*min(?:ute)?s?\s*(?:a|per)\s*day|guaranteed\s+income|time\s+freedom|done\s+at\s+home\s+anytime|easy\s+money|get\s+paid\s+daily|simple\s+daily\s+tasks?|rate\s+apps\s+for\s+cash)\b",
            re.IGNORECASE,
        ),
        "Promises high daily pay for very short remote hours — a common task-scam signature.",
    ),
]

INFO_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "QR code application link",
        re.compile(r"\bqr\s*code\b", re.IGNORECASE),
        "Legitimate retail posters often use QR codes. Confirm the destination URL belongs to the official company domain before entering personal details.",
    ),
]


def run_safety_checks(posting: dict) -> list[dict]:
    combined = " ".join(str(posting.get(c, "") or "") for c in TEXT_COLUMNS)
    hits: list[dict] = []
    for label, pattern, advice in SAFETY_RULES:
        matches = sorted({m.group(0) for m in pattern.finditer(combined)})
        if matches:
            hits.append({"rule": label, "matches": matches[:5], "advice": advice})
    return hits


def run_info_notes(posting: dict) -> list[dict]:
    combined = " ".join(str(posting.get(c, "") or "") for c in TEXT_COLUMNS)
    notes: list[dict] = []
    for label, pattern, advice in INFO_RULES:
        if pattern.search(combined):
            notes.append({"rule": label, "advice": advice})
    return notes
