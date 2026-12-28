"""Leak-free training, evaluation, ablation, and artifact export pipeline.

Usage:
    python -m src.train
"""

from __future__ import annotations

import json
import pathlib
import time
import warnings
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from src.explain import compute_global_top_features
from src.features import (
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    EMSCAD_EMAIL_RE,
    EMSCAD_PHONE_RE,
    EMSCAD_URL_RE,
    OPTIONAL_PRESENCE_COLUMNS,
    TEXT_COLUMNS,
    CategoricalSelector,
    SingleTextNormalizer,
    StructuredFeatureExtractor,
    TextCombiner,
    build_group_keys,
    build_preprocessor,
    ensure_input_frame,
    extract_country,
    extract_feature_names,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "fake_job_postings.csv"
MODELS_DIR = PROJECT_ROOT / "models"


def find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Find the probability threshold maximizing F1 on out-of-fold validation scores."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    # precision_recall_curve returns one extra point at recall=0 with no threshold
    f1s = 2 * precisions[:-1] * recalls[:-1] / np.clip(precisions[:-1] + recalls[:-1], 1e-12, None)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def compute_curve_points(y_true: np.ndarray, probs: np.ndarray, max_points: int = 220) -> dict[str, list[float]]:
    """Downsample ROC and PR curves cleanly for fast JSON serialization and plotting."""
    fpr, tpr, _ = roc_curve(y_true, probs)
    prec, rec, _ = precision_recall_curve(y_true, probs)

    def _downsample(a: np.ndarray, b: np.ndarray) -> tuple[list[float], list[float]]:
        if len(a) <= max_points:
            return [round(float(x), 5) for x in a], [round(float(y), 5) for y in b]
        idx = np.linspace(0, len(a) - 1, max_points, dtype=int)
        return [round(float(a[i]), 5) for i in idx], [round(float(b[i]), 5) for i in idx]

    fpr_s, tpr_s = _downsample(fpr, tpr)
    rec_s, prec_s = _downsample(rec, prec)
    return {"fpr": fpr_s, "tpr": tpr_s, "recall": rec_s, "precision": prec_s}


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute binary classification metrics at a specified decision threshold."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "accuracy": round(float((tp + tn) / len(y_true)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def make_classifiers(pos_weight: float) -> dict[str, Any]:
    """Instantiate diverse ML model families for comparison."""
    return {
        "Logistic Regression": LogisticRegression(
            C=2.0,
            class_weight="balanced",
            max_iter=1500,
            random_state=42,
        ),
        "Calibrated Linear SVM": CalibratedClassifierCV(
            estimator=LinearSVC(
                C=0.45,
                class_weight="balanced",
                random_state=42,
                max_iter=2000,
            ),
            cv=3,
            method="sigmoid",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=220,
            max_depth=24,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=4,
            random_state=42,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=280,
            learning_rate=0.05,
            num_leaves=31,
            max_bin=63,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=0.2,
            reg_lambda=1.0,
            scale_pos_weight=pos_weight,
            n_jobs=4,
            random_state=42,
            verbose=-1,
        ),
    }


def run_ablation(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> list[dict[str, Any]]:
    """Compare Metadata-only vs Text-only vs Multimodal pipelines using Logistic Regression."""
    metadata_pre = FeatureUnion(
        [
            (
                "structured",
                Pipeline([("extract", StructuredFeatureExtractor()), ("scale", StandardScaler())]),
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("select", CategoricalSelector(columns=CATEGORICAL_COLUMNS)),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
                    ]
                ),
            ),
        ]
    )

    # Also keep ablation aligned with build_preprocessor defaults
    text_pre = FeatureUnion(
        [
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
                                max_features=15000,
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
                                max_features=3000,
                                sublinear_tf=True,
                                strip_accents="unicode",
                            ),
                        ),
                    ]
                ),
            ),
        ]
    )

    multimodal_pre = build_preprocessor()

    results = []
    for name, pre in [
        ("Metadata + style only", metadata_pre),
        ("Text TF-IDF only", text_pre),
        ("Multimodal (Text + Metadata)", multimodal_pre),
    ]:
        pipe = Pipeline(
            [
                ("preprocessor", pre),
                (
                    "classifier",
                    LogisticRegression(C=2.0, class_weight="balanced", max_iter=1500, random_state=42),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        m = evaluate_predictions(y_test, probs, threshold=0.5)
        results.append(
            {
                "feature_set": name,
                "pr_auc": m["pr_auc"],
                "roc_auc": m["roc_auc"],
                "f1_at_050": m["f1"],
                "precision_at_050": m["precision"],
                "recall_at_050": m["recall"],
            }
        )
    return results


def compute_eda_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Precompute dataset EDA summaries for fast dashboard rendering."""
    y = df["fraudulent"].astype(int)
    n_total = len(df)
    n_fraud = int(y.sum())
    n_real = n_total - n_fraud

    # Missingness rates
    missingness = []
    for col in OPTIONAL_PRESENCE_COLUMNS:
        present = df[col].fillna("").astype(str).str.strip().str.len() > 0
        miss_rate_real = float((~present[y == 0]).mean())
        miss_rate_fraud = float((~present[y == 1]).mean())
        fraud_rate_when_missing = float(y[~present].mean()) if (~present).any() else 0.0
        fraud_rate_when_present = float(y[present].mean()) if present.any() else 0.0
        missingness.append(
            {
                "field": col,
                "missing_real_pct": round(miss_rate_real * 100, 1),
                "missing_fraud_pct": round(miss_rate_fraud * 100, 1),
                "fraud_rate_when_missing_pct": round(fraud_rate_when_missing * 100, 2),
                "fraud_rate_when_present_pct": round(fraud_rate_when_present * 100, 2),
            }
        )

    # Binary flags
    binary_rates = []
    for col in BINARY_COLUMNS:
        flag = df[col].astype(int) == 1
        binary_rates.append(
            {
                "flag": col,
                "real_pct": round(float(flag[y == 0].mean() * 100), 1),
                "fraud_pct": round(float(flag[y == 1].mean() * 100), 1),
                "fraud_rate_if_1_pct": round(float(y[flag].mean() * 100), 2) if flag.any() else 0.0,
                "fraud_rate_if_0_pct": round(float(y[~flag].mean() * 100), 2) if (~flag).any() else 0.0,
            }
        )

    # Top industries by fraud count (min 40 postings)
    ind_df = pd.DataFrame(
        {
            "industry": df["industry"].replace("", "MISSING"),
            "fraudulent": y,
        }
    )
    ind_stats = (
        ind_df.groupby("industry")["fraudulent"]
        .agg(["count", "sum", "mean"])
        .reset_index()
        .query("count >= 40")
        .sort_values("mean", ascending=False)
        .head(12)
    )
    top_industries = [
        {
            "industry": row["industry"],
            "count": int(row["count"]),
            "fraud_count": int(row["sum"]),
            "fraud_rate_pct": round(float(row["mean"] * 100), 2),
        }
        for _, row in ind_stats.iterrows()
    ]

    # Top countries (min 40 postings)
    c_df = pd.DataFrame({"country": df["country"].replace("", "UNKNOWN"), "fraudulent": y})
    c_stats = (
        c_df.groupby("country")["fraudulent"]
        .agg(["count", "sum", "mean"])
        .reset_index()
        .query("count >= 40")
        .sort_values("count", ascending=False)
        .head(12)
    )
    top_countries = [
        {
            "country": row["country"],
            "count": int(row["count"]),
            "fraud_count": int(row["sum"]),
            "fraud_rate_pct": round(float(row["mean"] * 100), 2),
        }
        for _, row in c_stats.iterrows()
    ]

    # Contact placeholder occurrence rates (% of postings containing >= 1)
    combined_txt = df[TEXT_COLUMNS].fillna("").agg(" ".join, axis=1)
    has_email = combined_txt.str.contains(EMSCAD_EMAIL_RE, regex=True)
    has_phone = combined_txt.str.contains(EMSCAD_PHONE_RE, regex=True)
    has_url = combined_txt.str.contains(EMSCAD_URL_RE, regex=True)
    contact_rates = []
    for label, mask in [("Contains email", has_email), ("Contains phone", has_phone), ("Contains URL", has_url)]:
        contact_rates.append(
            {
                "signal": label,
                "real_pct": round(float(mask[y == 0].mean() * 100), 1),
                "fraud_pct": round(float(mask[y == 1].mean() * 100), 1),
            }
        )

    # Profile & description median lengths
    desc_len = df["description"].fillna("").str.len()
    prof_len = df["company_profile"].fillna("").str.len()

    return {
        "total_rows": n_total,
        "fraud_count": n_fraud,
        "real_count": n_real,
        "fraud_rate_pct": round(n_fraud / n_total * 100, 2),
        "missingness": missingness,
        "binary_flags": binary_rates,
        "top_industries": top_industries,
        "top_countries": top_countries,
        "contact_rates": contact_rates,
        "median_desc_len_real": int(desc_len[y == 0].median()),
        "median_desc_len_fraud": int(desc_len[y == 1].median()),
        "median_profile_len_real": int(prof_len[y == 0].median()),
        "median_profile_len_fraud": int(prof_len[y == 1].median()),
    }


def extract_dropdown_options(df: pd.DataFrame) -> dict[str, list[str]]:
    """Collect clean categorical dropdown options from the training set."""
    opts: dict[str, list[str]] = {}
    for col in CATEGORICAL_COLUMNS:
        vc = df[col].fillna("").astype(str).str.strip()
        vc = vc[vc.str.len() > 0].value_counts()
        limit = 35 if col in ("industry", "function", "country") else 20
        opts[col] = sorted(vc.head(limit).index.tolist())
    return opts


def curate_sample_postings(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    probs_test: np.ndarray,
) -> list[dict[str, Any]]:
    """Pick representative held-out test postings + 1 modern synthetic scam preset."""
    keep_cols = TEXT_COLUMNS + ["location", "department", "salary_range"] + BINARY_COLUMNS + [
        c for c in CATEGORICAL_COLUMNS if c != "country"
    ]
    tmp = X_test[keep_cols].copy()
    tmp["_y"] = y_test
    tmp["_p"] = probs_test
    tmp["_desc_len"] = tmp["description"].str.len()

    def _pack(row: pd.Series, name: str, tag: str, note: str) -> dict[str, Any]:
        payload = {c: (int(row[c]) if c in BINARY_COLUMNS else str(row[c])) for c in keep_cols}
        payload["label_name"] = name
        payload["tag"] = tag
        payload["ground_truth"] = int(row["_y"]) if "_y" in row else None
        payload["note"] = note
        return payload

    samples: list[dict[str, Any]] = []

    # 3 clear held-out frauds with readable descriptions (250..1800 chars)
    fraud_df = tmp[(tmp["_y"] == 1) & (tmp["_desc_len"].between(250, 1800))].sort_values("_p", ascending=False)
    # Diverse industries if possible
    picked_titles: set[str] = set()
    for _, row in fraud_df.iterrows():
        t_key = str(row["title"]).strip().lower()
        if t_key in picked_titles:
            continue
        picked_titles.add(t_key)
        samples.append(
            _pack(
                row,
                name=f"Scam Sample #{len(samples) + 1}: {row['title'][:45].strip()}",
                tag="Held-out Fraud",
                note="Real fraudulent listing from the held-out test split (never seen in training).",
            )
        )
        if len(samples) >= 3:
            break

    # 1 tricky / borderline fraud (harder example)
    border_fraud = tmp[(tmp["_y"] == 1) & (tmp["_desc_len"] >= 200) & (tmp["_p"].between(0.25, 0.75))].sort_values("_p")
    if not border_fraud.empty:
        row = border_fraud.iloc[0]
        samples.append(
            _pack(
                row,
                name=f"Subtle Fraud: {row['title'][:45].strip()}",
                tag="Held-out Fraud (Subtle)",
                note="Harder fraudulent listing with more polished wording from the held-out test split.",
            )
        )

    # 3 clear held-out legitimate postings
    real_df = tmp[(tmp["_y"] == 0) & (tmp["_desc_len"].between(300, 1800))].sort_values("_p", ascending=True)
    real_added = 0
    for _, row in real_df.iterrows():
        t_key = str(row["title"]).strip().lower()
        if t_key in picked_titles:
            continue
        picked_titles.add(t_key)
        real_added += 1
        samples.append(
            _pack(
                row,
                name=f"Legit Sample #{real_added}: {row['title'][:45].strip()}",
                tag="Held-out Legitimate",
                note="Real legitimate job posting from the held-out test split.",
            )
        )
        if real_added >= 3:
            break

    # 1 modern synthetic scam preset to showcase rule-based safety advisories alongside ML
    samples.append(
        {
            "label_name": "Modern Scam Demo (Synthetic): Remote Data Entry Clerk",
            "tag": "Synthetic Demo",
            "ground_truth": None,
            "note": "Synthetic modern scam example demonstrating both ML scoring and real-world safety rules (personal email, Telegram, upfront fee).",
            "title": "URGENT Remote Data Entry Clerk - Earn $800 per week!!",
            "location": "US, , ",
            "department": "",
            "salary_range": "45000-60000",
            "company_profile": "",
            "description": (
                "No experience needed! Start immediately working from home 2 hours a day. "
                "Earn $800 per week guaranteed income doing simple copy-paste data entry tasks. "
                "To schedule a fast text only interview, message our hiring manager on Telegram or WhatsApp "
                "or send your full name and phone number to hr.fastpayjobs2026@gmail.com. "
                "New hires receive a check to purchase equipment and must pay a small refundable registration fee "
                "via wire transfer before onboarding."
            ),
            "requirements": "Must have a smartphone or laptop and bank account number ready for daily payout. No resume required!",
            "benefits": "Get paid daily! Flexible hours! Easy money from home!",
            "telecommuting": 1,
            "has_company_logo": 0,
            "has_questions": 0,
            "employment_type": "Part-time",
            "required_experience": "Entry level",
            "required_education": "Unspecified",
            "industry": "",
            "function": "Administrative",
        }
    )

    return samples


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run `python -m src.download_data` first."
        )

    raw_df = pd.read_csv(DATA_PATH)
    raw_rows = len(raw_df)
    raw_fraud = int(raw_df["fraudulent"].sum())

    # Deduplicate exact duplicates (ignoring job_id)
    dedup_cols = [c for c in raw_df.columns if c != "job_id"]
    df = raw_df.drop_duplicates(subset=dedup_cols).reset_index(drop=True)
    exact_dups_removed = raw_rows - len(df)

    df = ensure_input_frame(df)
    y = df["fraudulent"].astype(int).to_numpy()
    groups = build_group_keys(df).to_numpy()
    n_unique_groups = len(np.unique(groups))

    print(
        f"Loaded {raw_rows:,} rows ({raw_fraud:,} fraud). "
        f"Removed {exact_dups_removed:,} exact duplicates -> {len(df):,} rows across {n_unique_groups:,} unique title+description groups."
    )

    # Outer leak-free split (80% train / 20% test grouped by normalized title+description)
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(outer_cv.split(df, y, groups))

    X_train = df.iloc[train_idx].reset_index(drop=True)
    y_train = y[train_idx]
    groups_train = groups[train_idx]

    X_test = df.iloc[test_idx].reset_index(drop=True)
    y_test = y[test_idx]

    # Assert zero text-group overlap between train and test
    overlap = set(groups[train_idx]) & set(groups[test_idx])
    assert len(overlap) == 0, f"Leakage detected: {len(overlap)} overlapping groups!"

    print(
        f"Split (leak-free StratifiedGroupKFold): "
        f"train={len(X_train):,} ({int(y_train.sum()):,} fraud), "
        f"test={len(X_test):,} ({int(y_test.sum()):,} fraud), group_overlap=0"
    )

    # Compute inner CV (3-fold StratifiedGroupKFold) OOF predictions for model selection & threshold tuning
    inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    inner_splits = list(inner_cv.split(X_train, y_train, groups_train))

    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    model_names = list(make_classifiers(pos_weight).keys())
    oof_preds: dict[str, np.ndarray] = {name: np.zeros(len(X_train), dtype=np.float64) for name in model_names}
    fold_pr_aucs: dict[str, list[float]] = {name: [] for name in model_names}
    fold_roc_aucs: dict[str, list[float]] = {name: [] for name in model_names}

    print("\nRunning 3-fold StratifiedGroupKFold CV on training split...", flush=True)
    for fold_num, (tr_i, va_i) in enumerate(inner_splits, start=1):
        tf = time.time()
        X_tr, y_tr = X_train.iloc[tr_i], y_train[tr_i]
        X_va, y_va = X_train.iloc[va_i], y_train[va_i]

        # Fit preprocessor once per fold so all models see the exact same matrix
        pre = build_preprocessor()
        X_tr_mat = pre.fit_transform(X_tr)
        X_va_mat = pre.transform(X_va)
        print(f"  Fold {fold_num}/3 preprocessed ({X_tr_mat.shape}) in {time.time() - tf:.1f}s", flush=True)

        fold_pw = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
        clfs = make_classifiers(fold_pw)
        for name, clf in clfs.items():
            tm = time.time()
            clf.fit(X_tr_mat, y_tr)
            probs = clf.predict_proba(X_va_mat)[:, 1]
            oof_preds[name][va_i] = probs
            fold_pr_aucs[name].append(float(average_precision_score(y_va, probs)))
            fold_roc_aucs[name].append(float(roc_auc_score(y_va, probs)))
            print(f"    - {name}: {time.time() - tm:.1f}s (PR-AUC={fold_pr_aucs[name][-1]:.4f})", flush=True)
        print(f"  Fold {fold_num}/3 complete in {time.time() - tf:.1f}s.", flush=True)

    # Fit full preprocessor once on X_train, evaluate all models on held-out test set
    print("\nFitting final models on full training split and evaluating on held-out test set...")
    final_pre = build_preprocessor()
    X_train_mat = final_pre.fit_transform(X_train)
    X_test_mat = final_pre.transform(X_test)
    feature_names = extract_feature_names(final_pre)
    print(f"Total transformed features: {len(feature_names):,}")

    final_clfs = make_classifiers(pos_weight)
    comparison: list[dict[str, Any]] = []
    curves: dict[str, dict[str, list[float]]] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, clf in final_clfs.items():
        t_model = time.time()
        clf.fit(X_train_mat, y_train)
        train_secs = time.time() - t_model

        probs_test = clf.predict_proba(X_test_mat)[:, 1]
        test_probs_by_model[name] = probs_test

        oof_pr = float(average_precision_score(y_train, oof_preds[name]))
        oof_roc = float(roc_auc_score(y_train, oof_preds[name]))
        opt_thr, oof_f1 = find_best_f1_threshold(y_train, oof_preds[name])

        m_default = evaluate_predictions(y_test, probs_test, threshold=0.5)
        m_tuned = evaluate_predictions(y_test, probs_test, threshold=opt_thr)

        curves[name] = compute_curve_points(y_test, probs_test)
        fitted_pipelines[name] = Pipeline([("preprocessor", final_pre), ("classifier", clf)])

        row = {
            "model": name,
            "cv_pr_auc_mean": round(float(np.mean(fold_pr_aucs[name])), 4),
            "cv_pr_auc_std": round(float(np.std(fold_pr_aucs[name])), 4),
            "cv_roc_auc_mean": round(float(np.mean(fold_roc_aucs[name])), 4),
            "oof_pr_auc": round(oof_pr, 4),
            "oof_roc_auc": round(oof_roc, 4),
            "oof_best_threshold": round(opt_thr, 4),
            "oof_best_f1": round(oof_f1, 4),
            "test_pr_auc": m_tuned["pr_auc"],
            "test_roc_auc": m_tuned["roc_auc"],
            "test_brier": m_tuned["brier"],
            "test_default_050": m_default,
            "test_tuned": m_tuned,
            "train_seconds": round(train_secs, 2),
        }
        comparison.append(row)
        print(
            f"  {name:22s} | CV PR-AUC={row['cv_pr_auc_mean']:.4f} +/- {row['cv_pr_auc_std']:.4f} "
            f"| Test PR-AUC={row['test_pr_auc']:.4f} | ROC-AUC={row['test_roc_auc']:.4f} "
            f"| F1@thr({opt_thr:.2f})={m_tuned['f1']:.4f} (P={m_tuned['precision']:.3f}, R={m_tuned['recall']:.3f}) "
            f"| Brier={row['test_brier']:.4f} | {train_secs:.1f}s"
        )

    # Sort models by CV OOF PR-AUC (zero test-set selection bias)
    comparison.sort(key=lambda r: r["oof_pr_auc"], reverse=True)
    best_entry = comparison[0]
    best_name = best_entry["model"]
    print(f"\nSelected best model (by OOF PR-AUC): {best_name}")

    # Ablation study (Metadata vs Text vs Multimodal)
    print("\nRunning feature-group ablation study...")
    ablation = run_ablation(X_train, y_train, X_test, y_test)
    for item in ablation:
        print(
            f"  {item['feature_set']:30s} | PR-AUC={item['pr_auc']:.4f} "
            f"| ROC-AUC={item['roc_auc']:.4f} | F1@0.50={item['f1_at_050']:.4f}"
        )

    # Save best model pipeline (and Logistic Regression separately for linear global/local reference if needed)
    best_pipeline = fitted_pipelines[best_name]
    joblib.dump(best_pipeline, MODELS_DIR / "best_model.joblib", compress=3)

    # Also save Logistic Regression pipeline for instant toggle / interpretable linear weights
    joblib.dump(fitted_pipelines["Logistic Regression"], MODELS_DIR / "logreg_model.joblib", compress=3)

    # Global top features from the linear Logistic Regression model (signed log-odds) AND best model if different
    global_linear = compute_global_top_features(fitted_pipelines["Logistic Regression"], feature_names, top_n=18)
    global_best = compute_global_top_features(best_pipeline, feature_names, top_n=18)

    # Save feature names
    with (MODELS_DIR / "feature_names.json").open("w", encoding="utf-8") as f:
        json.dump(feature_names, f)

    # Save compact test probabilities for interactive threshold tuning slider in Streamlit
    threshold_eval_data = {
        "y_test": [int(v) for v in y_test],
        "probs": {
            name: [round(float(p), 5) for p in probs]
            for name, probs in test_probs_by_model.items()
        },
    }

    metrics_payload = {
        "dataset": {
            "source": "EMSCAD (Employment Scam Aegean Dataset / University of the Aegean)",
            "mirror": "victor/real-or-fake-fake-jobposting-prediction (Hugging Face)",
            "raw_rows": raw_rows,
            "raw_fraud_count": raw_fraud,
            "exact_duplicates_removed": exact_dups_removed,
            "dedup_rows": len(df),
            "unique_text_groups": n_unique_groups,
            "train_rows": len(X_train),
            "train_fraud_count": int(y_train.sum()),
            "test_rows": len(X_test),
            "test_fraud_count": int(y_test.sum()),
            "split_strategy": "5-fold StratifiedGroupKFold (grouped by normalized title + description; 0 text overlap)",
            "feature_count": len(feature_names),
        },
        "best_model": best_name,
        "best_threshold": best_entry["oof_best_threshold"],
        "models": comparison,
        "curves": curves,
        "ablation": ablation,
        "global_features_best": global_best,
        "global_features_linear": global_linear,
        "test_predictions": threshold_eval_data,
        "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_seconds": round(time.time() - t0, 1),
    }

    with (MODELS_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    eda_stats = compute_eda_stats(df)
    with (MODELS_DIR / "eda_stats.json").open("w", encoding="utf-8") as f:
        json.dump(eda_stats, f, indent=2)

    dropdown_opts = extract_dropdown_options(X_train)
    with (MODELS_DIR / "dropdown_options.json").open("w", encoding="utf-8") as f:
        json.dump(dropdown_opts, f, indent=2)

    sample_postings = curate_sample_postings(X_test, y_test, test_probs_by_model[best_name])
    with (MODELS_DIR / "sample_postings.json").open("w", encoding="utf-8") as f:
        json.dump(sample_postings, f, indent=2)

    # Sanity print top linear risk & trust features
    print("\nTop 8 Global Risk Signals (Logistic Regression log-odds):")
    for item in global_linear["top_risk"][:8]:
        print(f"  + {item['weight']:+.3f}  {item['label']} ({item['group']})")
    print("Top 8 Global Trust Signals (Logistic Regression log-odds):")
    for item in global_linear["top_trust"][:8]:
        print(f"  - {item['weight']:+.3f}  {item['label']} ({item['group']})")

    print(f"\nAll artifacts saved to {MODELS_DIR} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
