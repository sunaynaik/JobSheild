"""Leak-free training, comparison, ensemble blending, and text-only companion export.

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
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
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
from sklearn.svm import LinearSVC

from src.ensemble import MaskedClassifier, WeightedBlendClassifier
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
    StructuredFeatureExtractor,
    TextStyleExtractor,
    build_group_keys,
    build_preprocessor,
    build_text_only_preprocessor,
    ensure_input_frame,
    extract_feature_names,
    _make_text_branches,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "fake_job_postings.csv"
MODELS_DIR = PROJECT_ROOT / "models"


def find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    f1s = 2 * precisions[:-1] * recalls[:-1] / np.clip(precisions[:-1] + recalls[:-1], 1e-12, None)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def optimize_blend_weights(y_true: np.ndarray, oof_list: list[np.ndarray], seed: int = 42) -> list[float]:
    """Find non-negative simplex weights maximizing out-of-fold PR-AUC (zero test peeking)."""
    rng = np.random.default_rng(seed)
    n_models = len(oof_list)
    mat = np.column_stack(oof_list)

    best_w = np.ones(n_models, dtype=np.float64) / n_models
    best_score = float(average_precision_score(y_true, mat @ best_w))

    # Deterministic corners + equal + Dirichlet exploration + fine local refinement
    candidates = [best_w]
    for i in range(n_models):
        e = np.zeros(n_models, dtype=np.float64)
        e[i] = 1.0
        candidates.append(e)
    for alpha in (0.6, 1.5, 3.0):
        candidates.extend(rng.dirichlet(np.full(n_models, alpha), size=250))

    for w in candidates:
        score = float(average_precision_score(y_true, mat @ w))
        if score > best_score:
            best_score = score
            best_w = w

    # Coordinate refinement around best weights
    for step in (0.08, 0.04, 0.02):
        improved = True
        while improved:
            improved = False
            for i in range(n_models):
                for delta in (-step, step):
                    cand = best_w.copy()
                    cand[i] = max(0.0, cand[i] + delta)
                    if cand.sum() <= 0:
                        continue
                    cand /= cand.sum()
                    score = float(average_precision_score(y_true, mat @ cand))
                    if score > best_score + 1e-6:
                        best_score = score
                        best_w = cand
                        improved = True

    return [round(float(x), 4) for x in best_w / best_w.sum()]


def compute_curve_points(y_true: np.ndarray, probs: np.ndarray, max_points: int = 220) -> dict[str, list[float]]:
    fpr, tpr, _ = roc_curve(y_true, probs)
    prec, rec, _ = precision_recall_curve(y_true, probs)

    def _ds(a: np.ndarray, b: np.ndarray) -> tuple[list[float], list[float]]:
        if len(a) <= max_points:
            return [round(float(x), 5) for x in a], [round(float(y), 5) for y in b]
        idx = np.linspace(0, len(a) - 1, max_points, dtype=int)
        return [round(float(a[i]), 5) for i in idx], [round(float(b[i]), 5) for i in idx]

    fpr_s, tpr_s = _ds(fpr, tpr)
    rec_s, prec_s = _ds(rec, prec)
    return {"fpr": fpr_s, "tpr": tpr_s, "recall": rec_s, "precision": prec_s}


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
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


def make_classifiers(pos_weight: float, tree_indices: np.ndarray | None = None) -> dict[str, Any]:
    """Build linear models on full word+char features and tree models on crisp word+metadata slices."""
    lgb_base = lgb.LGBMClassifier(
        n_estimators=360,
        learning_rate=0.05,
        num_leaves=31,
        max_bin=63,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.65,
        reg_alpha=0.2,
        reg_lambda=1.2,
        scale_pos_weight=pos_weight,
        n_jobs=4,
        random_state=42,
        verbose=-1,
    )
    xgb_base = xgb.XGBClassifier(
        n_estimators=320,
        learning_rate=0.055,
        max_depth=6,
        min_child_weight=2,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=0.2,
        reg_lambda=1.2,
        scale_pos_weight=pos_weight,
        tree_method="hist",
        max_bin=64,
        eval_metric="aucpr",
        n_jobs=4,
        random_state=42,
    )
    rf_base = RandomForestClassifier(
        n_estimators=240,
        max_depth=26,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=4,
        random_state=42,
    )

    if tree_indices is not None:
        lgb_clf = MaskedClassifier(lgb_base, tree_indices)
        xgb_clf = MaskedClassifier(xgb_base, tree_indices)
        rf_clf = MaskedClassifier(rf_base, tree_indices)
    else:
        lgb_clf, xgb_clf, rf_clf = lgb_base, xgb_base, rf_base

    return {
        "Logistic Regression": LogisticRegression(
            C=2.5,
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
        "Random Forest": rf_clf,
        "LightGBM": lgb_clf,
        "XGBoost": xgb_clf,
    }


def get_tree_feature_indices(feature_names: list[str]) -> np.ndarray:
    """Exclude dense char_wb columns for tree models (faster and sharper splits)."""
    return np.array(
        [i for i, n in enumerate(feature_names) if not (n.startswith("body_char__") or n.startswith("title_char__"))],
        dtype=np.int32,
    )


def run_ablation(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> list[dict[str, Any]]:
    metadata_pre = FeatureUnion(
        [
            ("structured", Pipeline([("extract", StructuredFeatureExtractor()), ("scale", StandardScaler())])),
            (
                "cat",
                Pipeline(
                    [
                        ("select", CategoricalSelector(columns=CATEGORICAL_COLUMNS)),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=8)),
                    ]
                ),
            ),
        ]
    )
    text_word_pre = FeatureUnion([b for b in _make_text_branches() if b[0] in ("body_tfidf", "title_tfidf")])
    text_wc_pre = build_text_only_preprocessor()
    multimodal_pre = build_preprocessor()

    results = []
    for name, pre in [
        ("Metadata + style only", metadata_pre),
        ("Word TF-IDF only", text_word_pre),
        ("Word + char TF-IDF + style", text_wc_pre),
        ("Multimodal (All features)", multimodal_pre),
    ]:
        pipe = Pipeline(
            [
                ("preprocessor", pre),
                ("classifier", LogisticRegression(C=2.5, class_weight="balanced", max_iter=1500, random_state=42)),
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
    y = df["fraudulent"].astype(int)
    n_total = len(df)
    n_fraud = int(y.sum())
    n_real = n_total - n_fraud

    missingness = []
    for col in OPTIONAL_PRESENCE_COLUMNS:
        present = df[col].fillna("").astype(str).str.strip().str.len() > 0
        missingness.append(
            {
                "field": col,
                "missing_real_pct": round(float((~present[y == 0]).mean() * 100), 1),
                "missing_fraud_pct": round(float((~present[y == 1]).mean() * 100), 1),
                "fraud_rate_when_missing_pct": round(float(y[~present].mean() * 100), 2) if (~present).any() else 0.0,
                "fraud_rate_when_present_pct": round(float(y[present].mean() * 100), 2) if present.any() else 0.0,
            }
        )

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

    ind_stats = (
        pd.DataFrame({"industry": df["industry"].replace("", "MISSING"), "fraudulent": y})
        .groupby("industry")["fraudulent"]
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

    c_stats = (
        pd.DataFrame({"country": df["country"].replace("", "UNKNOWN"), "fraudulent": y})
        .groupby("country")["fraudulent"]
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

    combined_txt = df[TEXT_COLUMNS].fillna("").agg(" ".join, axis=1)
    contact_rates = []
    for label, mask in [
        ("Contains email", combined_txt.str.contains(EMSCAD_EMAIL_RE, regex=True)),
        ("Contains phone", combined_txt.str.contains(EMSCAD_PHONE_RE, regex=True)),
        ("Contains URL", combined_txt.str.contains(EMSCAD_URL_RE, regex=True)),
    ]:
        contact_rates.append(
            {
                "signal": label,
                "real_pct": round(float(mask[y == 0].mean() * 100), 1),
                "fraud_pct": round(float(mask[y == 1].mean() * 100), 1),
            }
        )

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
        payload["ground_truth"] = int(row["_y"])
        payload["note"] = note
        return payload

    samples: list[dict[str, Any]] = []
    picked_titles: set[str] = set()

    for _, row in tmp[(tmp["_y"] == 1) & (tmp["_desc_len"].between(250, 1800))].sort_values("_p", ascending=False).iterrows():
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

    real_added = 0
    for _, row in tmp[(tmp["_y"] == 0) & (tmp["_desc_len"].between(300, 1800))].sort_values("_p", ascending=True).iterrows():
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

    samples.append(
        {
            "label_name": "Modern Scam Demo (Synthetic): Remote Data Entry Clerk",
            "tag": "Synthetic Demo",
            "ground_truth": None,
            "note": "Synthetic modern scam example demonstrating both ML scoring and real-world safety rules.",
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


def train_text_only_companion(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[Pipeline, list[str], dict[str, Any]]:
    """Train a portal-metadata-free ensemble for flyers, posters, and raw screenshots."""
    print("\nTraining dedicated Text-Only Ensemble (for posters/flyers/screenshots)...", flush=True)
    inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    base_names = ["Logistic Regression", "LightGBM", "XGBoost"]
    oof_txt = {n: np.zeros(len(X_train), dtype=np.float64) for n in base_names}

    for fold_num, (tr_i, va_i) in enumerate(inner_cv.split(X_train, y_train, groups_train), start=1):
        pre = build_text_only_preprocessor()
        X_tr_m = pre.fit_transform(X_train.iloc[tr_i])
        X_va_m = pre.transform(X_train.iloc[va_i])
        fold_fnames = extract_feature_names(pre)
        fold_tree_idx = get_tree_feature_indices(fold_fnames)
        y_tr = y_train[tr_i]
        pw = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
        all_clfs = make_classifiers(pw, tree_indices=fold_tree_idx)
        for n in base_names:
            clf = all_clfs[n]
            clf.fit(X_tr_m, y_tr)
            oof_txt[n][va_i] = clf.predict_proba(X_va_m)[:, 1]
        print(f"  Text-only CV fold {fold_num}/3 complete.", flush=True)

    txt_weights = optimize_blend_weights(y_train, [oof_txt[n] for n in base_names])
    oof_blend = sum(w * oof_txt[n] for w, n in zip(txt_weights, base_names))
    opt_thr, oof_f1 = find_best_f1_threshold(y_train, oof_blend)

    final_pre = build_text_only_preprocessor()
    X_tr_full = final_pre.fit_transform(X_train)
    X_te_full = final_pre.transform(X_test)
    txt_fnames = extract_feature_names(final_pre)
    txt_tree_idx = get_tree_feature_indices(txt_fnames)

    pw_full = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    all_final = make_classifiers(pw_full, tree_indices=txt_tree_idx)
    fitted_ests = []
    for n in base_names:
        clf = all_final[n]
        clf.fit(X_tr_full, y_train)
        fitted_ests.append((n, clf))

    blend = WeightedBlendClassifier(fitted_ests, txt_weights)
    probs_test = blend.predict_proba(X_te_full)[:, 1]
    m_test = evaluate_predictions(y_test, probs_test, threshold=opt_thr)
    print(
        f"  Text-Only Ensemble weights={dict(zip(base_names, txt_weights))} "
        f"| Test PR-AUC={m_test['pr_auc']:.4f} | ROC-AUC={m_test['roc_auc']:.4f} "
        f"| F1@thr({opt_thr:.2f})={m_test['f1']:.4f} (P={m_test['precision']:.3f}, R={m_test['recall']:.3f})",
        flush=True,
    )

    pipe = Pipeline([("preprocessor", final_pre), ("classifier", blend)])
    summary = {
        "name": "Text-Only Ensemble",
        "members": dict(zip(base_names, txt_weights)),
        "feature_count": len(txt_fnames),
        "oof_pr_auc": round(float(average_precision_score(y_train, oof_blend)), 4),
        "oof_best_threshold": round(opt_thr, 4),
        "oof_best_f1": round(oof_f1, 4),
        "test_metrics": m_test,
    }
    return pipe, txt_fnames, summary


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run `python -m src.download_data` first.")

    raw_df = pd.read_csv(DATA_PATH)
    raw_rows = len(raw_df)
    raw_fraud = int(raw_df["fraudulent"].sum())

    dedup_cols = [c for c in raw_df.columns if c != "job_id"]
    df = raw_df.drop_duplicates(subset=dedup_cols).reset_index(drop=True)
    exact_dups_removed = raw_rows - len(df)

    df = ensure_input_frame(df)
    y = df["fraudulent"].astype(int).to_numpy()
    groups = build_group_keys(df).to_numpy()
    n_unique_groups = len(np.unique(groups))

    print(
        f"Loaded {raw_rows:,} rows ({raw_fraud:,} fraud). Removed {exact_dups_removed:,} exact dups -> "
        f"{len(df):,} rows across {n_unique_groups:,} unique text groups.",
        flush=True,
    )

    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(outer_cv.split(df, y, groups))
    X_train = df.iloc[train_idx].reset_index(drop=True)
    y_train = y[train_idx]
    groups_train = groups[train_idx]
    X_test = df.iloc[test_idx].reset_index(drop=True)
    y_test = y[test_idx]

    assert len(set(groups[train_idx]) & set(groups[test_idx])) == 0, "Text-group leakage detected!"
    print(
        f"Outer split: train={len(X_train):,} ({int(y_train.sum()):,} fraud), "
        f"test={len(X_test):,} ({int(y_test.sum()):,} fraud), overlap=0",
        flush=True,
    )

    # Inner 3-fold CV for all 5 multimodal models
    inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    inner_splits = list(inner_cv.split(X_train, y_train, groups_train))

    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    model_names = list(make_classifiers(pos_weight).keys())
    oof_preds = {name: np.zeros(len(X_train), dtype=np.float64) for name in model_names}
    fold_pr_aucs = {name: [] for name in model_names}
    fold_roc_aucs = {name: [] for name in model_names}

    print("\nRunning 3-fold StratifiedGroupKFold CV (multimodal word+char TF-IDF + metadata)...", flush=True)
    for fold_num, (tr_i, va_i) in enumerate(inner_splits, start=1):
        tf = time.time()
        pre = build_preprocessor()
        X_tr_mat = pre.fit_transform(X_train.iloc[tr_i])
        X_va_mat = pre.transform(X_train.iloc[va_i])
        fold_fnames = extract_feature_names(pre)
        fold_tree_idx = get_tree_feature_indices(fold_fnames)
        y_tr, y_va = y_train[tr_i], y_train[va_i]
        print(
            f"  Fold {fold_num}/3 preprocessed (full={X_tr_mat.shape[1]:,}, tree={len(fold_tree_idx):,}) "
            f"in {time.time() - tf:.1f}s",
            flush=True,
        )

        fold_pw = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
        for name, clf in make_classifiers(fold_pw, tree_indices=fold_tree_idx).items():
            tm = time.time()
            clf.fit(X_tr_mat, y_tr)
            probs = clf.predict_proba(X_va_mat)[:, 1]
            oof_preds[name][va_i] = probs
            fold_pr_aucs[name].append(float(average_precision_score(y_va, probs)))
            fold_roc_aucs[name].append(float(roc_auc_score(y_va, probs)))
            print(f"    - {name}: {time.time() - tm:.1f}s (PR-AUC={fold_pr_aucs[name][-1]:.4f})", flush=True)

    # Fit full multimodal preprocessor and base models
    print("\nFitting final multimodal models on full training split...", flush=True)
    final_pre = build_preprocessor()
    X_train_mat = final_pre.fit_transform(X_train)
    X_test_mat = final_pre.transform(X_test)
    feature_names = extract_feature_names(final_pre)
    tree_idx = get_tree_feature_indices(feature_names)
    print(f"Total multimodal features: {len(feature_names):,} (tree view: {len(tree_idx):,})", flush=True)

    final_clfs = make_classifiers(pos_weight, tree_indices=tree_idx)
    comparison: list[dict[str, Any]] = []
    curves: dict[str, dict[str, list[float]]] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}
    fitted_clfs: dict[str, Any] = {}
    train_times: dict[str, float] = {}

    for name, clf in final_clfs.items():
        tm = time.time()
        clf.fit(X_train_mat, y_train)
        elapsed = time.time() - tm
        train_times[name] = elapsed
        fitted_clfs[name] = clf

        probs_test = clf.predict_proba(X_test_mat)[:, 1]
        test_probs_by_model[name] = probs_test
        opt_thr, oof_f1 = find_best_f1_threshold(y_train, oof_preds[name])
        m_def = evaluate_predictions(y_test, probs_test, threshold=0.5)
        m_tuned = evaluate_predictions(y_test, probs_test, threshold=opt_thr)
        curves[name] = compute_curve_points(y_test, probs_test)

        row = {
            "model": name,
            "cv_pr_auc_mean": round(float(np.mean(fold_pr_aucs[name])), 4),
            "cv_pr_auc_std": round(float(np.std(fold_pr_aucs[name])), 4),
            "cv_roc_auc_mean": round(float(np.mean(fold_roc_aucs[name])), 4),
            "oof_pr_auc": round(float(average_precision_score(y_train, oof_preds[name])), 4),
            "oof_roc_auc": round(float(roc_auc_score(y_train, oof_preds[name])), 4),
            "oof_best_threshold": round(opt_thr, 4),
            "oof_best_f1": round(oof_f1, 4),
            "test_pr_auc": m_tuned["pr_auc"],
            "test_roc_auc": m_tuned["roc_auc"],
            "test_brier": m_tuned["brier"],
            "test_default_050": m_def,
            "test_tuned": m_tuned,
            "train_seconds": round(elapsed, 2),
        }
        comparison.append(row)
        print(
            f"  {name:22s} | CV PR-AUC={row['cv_pr_auc_mean']:.4f} +/- {row['cv_pr_auc_std']:.4f} "
            f"| Test PR-AUC={row['test_pr_auc']:.4f} | ROC-AUC={row['test_roc_auc']:.4f} "
            f"| F1@thr({opt_thr:.2f})={m_tuned['f1']:.4f} (P={m_tuned['precision']:.3f}, R={m_tuned['recall']:.3f}) "
            f"| Brier={row['test_brier']:.4f} | {elapsed:.1f}s",
            flush=True,
        )

    # Optimize weighted ensemble over top diverse model families strictly on OOF predictions
    ens_members = ["LightGBM", "XGBoost", "Calibrated Linear SVM", "Logistic Regression"]
    ens_weights = optimize_blend_weights(y_train, [oof_preds[m] for m in ens_members])
    ens_oof = sum(w * oof_preds[m] for w, m in zip(ens_weights, ens_members))
    ens_fold_pr = [float(average_precision_score(y_train[va_i], ens_oof[va_i])) for _, va_i in inner_splits]
    ens_fold_roc = [float(roc_auc_score(y_train[va_i], ens_oof[va_i])) for _, va_i in inner_splits]

    ens_clf = WeightedBlendClassifier([(m, fitted_clfs[m]) for m in ens_members], ens_weights)
    ens_test_probs = ens_clf.predict_proba(X_test_mat)[:, 1]
    ens_name = "Weighted Ensemble"
    test_probs_by_model[ens_name] = ens_test_probs
    ens_thr, ens_oof_f1 = find_best_f1_threshold(y_train, ens_oof)
    ens_def = evaluate_predictions(y_test, ens_test_probs, threshold=0.5)
    ens_tuned = evaluate_predictions(y_test, ens_test_probs, threshold=ens_thr)
    curves[ens_name] = compute_curve_points(y_test, ens_test_probs)

    ens_row = {
        "model": ens_name,
        "weights": dict(zip(ens_members, ens_weights)),
        "cv_pr_auc_mean": round(float(np.mean(ens_fold_pr)), 4),
        "cv_pr_auc_std": round(float(np.std(ens_fold_pr)), 4),
        "cv_roc_auc_mean": round(float(np.mean(ens_fold_roc)), 4),
        "oof_pr_auc": round(float(average_precision_score(y_train, ens_oof)), 4),
        "oof_roc_auc": round(float(roc_auc_score(y_train, ens_oof)), 4),
        "oof_best_threshold": round(ens_thr, 4),
        "oof_best_f1": round(ens_oof_f1, 4),
        "test_pr_auc": ens_tuned["pr_auc"],
        "test_roc_auc": ens_tuned["roc_auc"],
        "test_brier": ens_tuned["brier"],
        "test_default_050": ens_def,
        "test_tuned": ens_tuned,
        "train_seconds": round(sum(train_times[m] for m in ens_members), 2),
    }
    comparison.append(ens_row)
    print(
        f"\n  {ens_name:22s} | weights={ens_row['weights']}\n"
        f"    CV PR-AUC={ens_row['cv_pr_auc_mean']:.4f} +/- {ens_row['cv_pr_auc_std']:.4f} "
        f"| Test PR-AUC={ens_row['test_pr_auc']:.4f} | ROC-AUC={ens_row['test_roc_auc']:.4f} "
        f"| F1@thr({ens_thr:.2f})={ens_tuned['f1']:.4f} (P={ens_tuned['precision']:.3f}, R={ens_tuned['recall']:.3f}) "
        f"| Brier={ens_row['test_brier']:.4f}",
        flush=True,
    )

    comparison.sort(key=lambda r: r["oof_pr_auc"], reverse=True)
    best_entry = comparison[0]
    best_name = best_entry["model"]
    print(f"\nSelected best multimodal model (by OOF PR-AUC): {best_name}", flush=True)

    fitted_clfs[ens_name] = ens_clf
    best_pipeline = Pipeline([("preprocessor", final_pre), ("classifier", fitted_clfs[best_name])])
    logreg_pipeline = Pipeline([("preprocessor", final_pre), ("classifier", fitted_clfs["Logistic Regression"])])

    # Dedicated Text-Only companion ensemble for flyers / posters / screenshots
    text_only_pipe, text_only_fnames, text_only_summary = train_text_only_companion(
        X_train, y_train, groups_train, X_test, y_test
    )

    # Feature-group ablation study
    print("\nRunning feature-group ablation study...", flush=True)
    ablation = run_ablation(X_train, y_train, X_test, y_test)
    for item in ablation:
        print(
            f"  {item['feature_set']:30s} | PR-AUC={item['pr_auc']:.4f} "
            f"| ROC-AUC={item['roc_auc']:.4f} | F1@0.50={item['f1_at_050']:.4f}",
            flush=True,
        )

    # Save artifacts
    joblib.dump(best_pipeline, MODELS_DIR / "best_model.joblib", compress=3)
    joblib.dump(logreg_pipeline, MODELS_DIR / "logreg_model.joblib", compress=3)
    joblib.dump(text_only_pipe, MODELS_DIR / "text_only_model.joblib", compress=3)

    with (MODELS_DIR / "feature_names.json").open("w", encoding="utf-8") as f:
        json.dump(feature_names, f)
    with (MODELS_DIR / "text_only_feature_names.json").open("w", encoding="utf-8") as f:
        json.dump(text_only_fnames, f)

    global_linear = compute_global_top_features(logreg_pipeline, feature_names, top_n=18)
    global_best = compute_global_top_features(best_pipeline, feature_names, top_n=18)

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
        "text_only_model": text_only_summary,
        "models": comparison,
        "curves": curves,
        "ablation": ablation,
        "global_features_best": global_best,
        "global_features_linear": global_linear,
        "test_predictions": {
            "y_test": [int(v) for v in y_test],
            "probs": {name: [round(float(p), 5) for p in probs] for name, probs in test_probs_by_model.items()},
        },
        "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runtime_seconds": round(time.time() - t0, 1),
    }

    with (MODELS_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    with (MODELS_DIR / "eda_stats.json").open("w", encoding="utf-8") as f:
        json.dump(compute_eda_stats(df), f, indent=2)
    with (MODELS_DIR / "dropdown_options.json").open("w", encoding="utf-8") as f:
        json.dump(extract_dropdown_options(X_train), f, indent=2)
    with (MODELS_DIR / "sample_postings.json").open("w", encoding="utf-8") as f:
        json.dump(curate_sample_postings(X_test, y_test, test_probs_by_model[best_name]), f, indent=2)

    print(f"\nAll upgraded artifacts saved to {MODELS_DIR} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
