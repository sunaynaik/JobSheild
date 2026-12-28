"""Interactive Streamlit web application for Fake Job Posting Detection.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import pathlib
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explain import compute_local_contributions, highlight_text_html
from src.features import TEXT_COLUMNS, ensure_input_frame, run_info_notes, run_safety_checks
from src.parser import extract_text_from_upload, has_portal_metadata, ocr_available, parse_raw_job_posting

MODELS_DIR = PROJECT_ROOT / "models"

st.set_page_config(
    page_title="Fake Job Posting Detector",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            padding: 0.9rem 1rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            color: #64748b;
            margin-bottom: 0.2rem;
        }
        .kpi-value {
            font-size: 1.4rem;
            font-weight: 700;
            color: #0f172a;
        }
        .kpi-note {
            font-size: 0.78rem;
            color: #64748b;
            margin-top: 0.15rem;
        }
        .verdict-card {
            border-radius: 8px;
            padding: 0.95rem 1.2rem;
            margin-bottom: 0.8rem;
            border: 1px solid transparent;
        }
        .verdict-fraud {
            background: #fef2f2;
            border-color: #fca5a5;
            color: #991b1b;
        }
        .verdict-review {
            background: #fffbeb;
            border-color: #fcd34d;
            color: #92400e;
        }
        .verdict-legit {
            background: #ecfdf5;
            border-color: #6ee7b7;
            color: #065f46;
        }
        .highlight-panel {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            padding: 0.8rem 1rem;
            line-height: 1.6;
            font-size: 0.93rem;
            margin-bottom: 0.7rem;
        }
        .section-tag {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            color: #475569;
            margin-bottom: 0.25rem;
        }
        .rule-alert {
            background: #fff7ed;
            border-left: 3px solid #ea580c;
            border-radius: 4px;
            padding: 0.6rem 0.85rem;
            margin-bottom: 0.5rem;
            font-size: 0.89rem;
            color: #7c2d12;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
        .stTabs [data-baseweb="tab"] {
            font-weight: 600;
            padding: 0.5rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_artifacts() -> dict[str, Any]:
    """Load trained models and precomputed metadata once per session."""
    required = [
        MODELS_DIR / "best_model.joblib",
        MODELS_DIR / "logreg_model.joblib",
        MODELS_DIR / "metrics.json",
        MODELS_DIR / "eda_stats.json",
        MODELS_DIR / "dropdown_options.json",
        MODELS_DIR / "sample_postings.json",
        MODELS_DIR / "feature_names.json",
    ]
    required = [
        MODELS_DIR / "best_model.joblib",
        MODELS_DIR / "logreg_model.joblib",
        MODELS_DIR / "text_only_model.joblib",
        MODELS_DIR / "metrics.json",
        MODELS_DIR / "eda_stats.json",
        MODELS_DIR / "dropdown_options.json",
        MODELS_DIR / "sample_postings.json",
        MODELS_DIR / "feature_names.json",
        MODELS_DIR / "text_only_feature_names.json",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifacts: {missing}. Run `python -m src.train` first."
        )

    best_model = joblib.load(MODELS_DIR / "best_model.joblib")
    logreg_model = joblib.load(MODELS_DIR / "logreg_model.joblib")
    text_only_model = joblib.load(MODELS_DIR / "text_only_model.joblib")
    with (MODELS_DIR / "metrics.json").open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    with (MODELS_DIR / "eda_stats.json").open("r", encoding="utf-8") as f:
        eda = json.load(f)
    with (MODELS_DIR / "dropdown_options.json").open("r", encoding="utf-8") as f:
        options = json.load(f)
    with (MODELS_DIR / "sample_postings.json").open("r", encoding="utf-8") as f:
        samples = json.load(f)
    with (MODELS_DIR / "feature_names.json").open("r", encoding="utf-8") as f:
        feature_names = json.load(f)
    with (MODELS_DIR / "text_only_feature_names.json").open("r", encoding="utf-8") as f:
        text_only_feature_names = json.load(f)

    return {
        "best_model": best_model,
        "logreg_model": logreg_model,
        "text_only_model": text_only_model,
        "metrics": metrics,
        "eda": eda,
        "options": options,
        "samples": samples,
        "feature_names": feature_names,
        "text_only_feature_names": text_only_feature_names,
    }


def make_gauge(prob: float, threshold: float) -> go.Figure:
    """Create a crisp Plotly risk gauge with the active decision threshold marker."""
    pct = prob * 100
    thr_pct = threshold * 100
    bar_color = "#dc2626" if prob >= threshold else ("#d97706" if prob >= threshold * 0.65 else "#059669")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 38, "color": "#0f172a"}},
            title={"text": "Estimated Scam Probability", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#f1f5f9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, max(5, thr_pct * 0.65)], "color": "#d1fae5"},
                    {"range": [max(5, thr_pct * 0.65), thr_pct], "color": "#fef3c7"},
                    {"range": [thr_pct, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 3},
                    "thickness": 0.85,
                    "value": thr_pct,
                },
            },
        )
    )
    fig.update_layout(height=245, margin=dict(l=20, r=20, t=42, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def make_contribution_chart(risk_signals: list[dict], trust_signals: list[dict]) -> go.Figure:
    """Diverging horizontal bar chart of top local risk (+) and trust (-) features."""
    combined = list(trust_signals[:7]) + list(risk_signals[:7])
    if not combined:
        return go.Figure()
    combined.sort(key=lambda d: d["contribution"])
    labels = [d["label"] for d in combined]
    vals = [d["contribution"] for d in combined]
    groups = [d["group"] for d in combined]
    colors = ["#dc2626" if v > 0 else "#059669" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            customdata=groups,
            hovertemplate="<b>%{y}</b><br>Group: %{customdata}<br>Contribution: %{x:+.3f} log-odds<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.5, line_color="#334155")
    fig.update_layout(
        height=max(290, 26 * len(combined) + 60),
        margin=dict(l=10, r=20, t=32, b=36),
        xaxis_title="Contribution (log-odds: Legitimate <- 0 -> Fraudulent)",
        yaxis_title="",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        xaxis=dict(gridcolor="#e2e8f0", zeroline=False),
        title=dict(text="Top Factors Driving This Prediction", font=dict(size=14, color="#0f172a")),
    )
    return fig


def make_kpi_card(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{note_html}</div>"
    )


def apply_preset_to_state(sample: dict[str, Any]) -> None:
    """Populate Streamlit widget keys from a selected preset posting."""
    st.session_state["inp_title"] = sample.get("title", "")
    st.session_state["inp_location"] = sample.get("location", "")
    st.session_state["inp_department"] = sample.get("department", "")
    st.session_state["inp_salary_range"] = sample.get("salary_range", "")
    st.session_state["inp_company_profile"] = sample.get("company_profile", "")
    st.session_state["inp_description"] = sample.get("description", "")
    st.session_state["inp_requirements"] = sample.get("requirements", "")
    st.session_state["inp_benefits"] = sample.get("benefits", "")
    st.session_state["inp_telecommuting"] = bool(int(sample.get("telecommuting", 0)))
    st.session_state["inp_has_company_logo"] = bool(int(sample.get("has_company_logo", 0)))
    st.session_state["inp_has_questions"] = bool(int(sample.get("has_questions", 0)))
    for col in ("employment_type", "required_experience", "required_education", "industry", "function"):
        st.session_state[f"inp_{col}"] = sample.get(col, "")
    st.session_state["active_preset_meta"] = {
        "label_name": sample.get("label_name", ""),
        "tag": sample.get("tag", ""),
        "ground_truth": sample.get("ground_truth", None),
        "note": sample.get("note", ""),
        "orig_title": sample.get("title", ""),
    }


def _select_with_fallback(label: str, opts: list[str], key: str) -> str:
    full_opts = [""] + list(opts)
    current = st.session_state.get(key, "")
    if current and current not in full_opts:
        full_opts.append(current)
    return st.selectbox(
        label,
        options=full_opts,
        format_func=lambda v: "Unspecified / blank" if v == "" else v,
        key=key,
    )


def format_sample_as_raw_text(sample: dict[str, Any]) -> str:
    """Format a structured sample posting into a natural raw job ad string for Quick Paste."""
    lines = [str(sample.get("title", "")).strip()]
    if sample.get("location"):
        lines.append(f"Location: {sample['location']}")
    if sample.get("salary_range"):
        lines.append(f"Salary: {sample['salary_range']}")
    if sample.get("employment_type"):
        lines.append(f"Employment Type: {sample['employment_type']}")
    if sample.get("required_experience"):
        lines.append(f"Experience: {sample['required_experience']}")
    if sample.get("required_education"):
        lines.append(f"Education: {sample['required_education']}")
    if sample.get("industry"):
        lines.append(f"Industry: {sample['industry']}")
    if sample.get("company_profile"):
        lines.append("\nAbout Us:\n" + str(sample["company_profile"]).strip())
    if sample.get("description"):
        lines.append("\nJob Description:\n" + str(sample["description"]).strip())
    if sample.get("requirements"):
        lines.append("\nRequirements:\n" + str(sample["requirements"]).strip())
    if sample.get("benefits"):
        lines.append("\nBenefits:\n" + str(sample["benefits"]).strip())
    return "\n".join(lines).strip()


def render_prediction_panel(
    posting: dict[str, Any],
    active_model,
    active_model_name: str,
    threshold: float,
    feature_names: list[str],
    meta: dict[str, Any] | None = None,
    routing_note: str = "",
) -> None:
    """Render combined verdict (ML + safety rules), gauge, local attributions, and highlights."""
    st.subheader("Prediction & Explanation")
    has_content = any(str(posting.get(c, "")).strip() for c in TEXT_COLUMNS)
    if not has_content:
        st.info("Upload a screenshot / PDF / DOCX / TXT, paste a job ad, or click a demo button to analyze.")
        return

    if routing_note:
        st.info(routing_note)

    posting_df = ensure_input_frame(pd.DataFrame([posting]))
    prob = float(active_model.predict_proba(posting_df)[0, 1])
    safety_hits = run_safety_checks(posting)
    info_notes = run_info_notes(posting)
    ml_fraud = prob >= threshold
    ml_borderline = (not ml_fraud) and (prob >= threshold * 0.65)
    n_rules = len(safety_hits)

    # Honest hybrid decision: keep raw ML probability untouched on the gauge,
    # while surfacing modern scam safety-rule hits in the overall verdict banner.
    if ml_fraud:
        verdict_cls = "verdict-fraud"
        verdict_title = "High Scam Risk - Likely Fraudulent"
        extra = f" Also triggered {n_rules} safety rule(s)." if n_rules else ""
        verdict_desc = f"ML score ({prob*100:.1f}%) exceeds threshold ({threshold*100:.1f}%).{extra}"
    elif n_rules >= 2:
        verdict_cls = "verdict-fraud"
        verdict_title = "High Scam Risk - Flagged by Modern Scam Rules"
        verdict_desc = (
            f"ML score is {prob*100:.1f}% (below {threshold*100:.1f}%), "
            f"but {n_rules} independent modern scam rules fired below."
        )
    elif ml_borderline or n_rules == 1:
        verdict_cls = "verdict-review"
        verdict_title = "Borderline - Review Manually"
        reason = "ML score is close to threshold" if ml_borderline else "1 safety rule triggered"
        verdict_desc = f"ML score: {prob*100:.1f}% ({reason}). Verify the employer independently."
    else:
        verdict_cls = "verdict-legit"
        verdict_title = "Low Scam Risk - Likely Legitimate"
        verdict_desc = f"ML score ({prob*100:.1f}%) is below threshold ({threshold*100:.1f}%) with 0 scam rule alerts."

    st.markdown(
        f'<div class="verdict-card {verdict_cls}">'
        f"<div style='font-size:1.08rem;font-weight:700;'>{verdict_title}</div>"
        f"<div style='font-size:0.88rem;margin-top:0.2rem;'>{verdict_desc}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if meta:
        gt = meta.get("ground_truth", None)
        if gt is not None and str(posting.get("title", "")).strip() == str(meta.get("orig_title", "")).strip():
            gt_text = "Fraudulent" if gt == 1 else "Legitimate"
            matched = int(ml_fraud) == gt
            icon = "Matches ground truth" if matched else "Disagrees with ground truth"
            st.caption(f"**Held-out test ground truth:** `{gt_text}` - {icon}")

    st.plotly_chart(make_gauge(prob, threshold), width="stretch")

    if safety_hits:
        st.markdown("##### Rule-Based Modern Safety Advisories *(separate from ML score)*")
        for hit in safety_hits:
            matches_txt = ", ".join(
                f'<code style="background:#ffedd5;padding:1px 4px;border-radius:3px;">{html.escape(m)}</code>'
                for m in hit["matches"]
            )
            st.markdown(
                f'<div class="rule-alert"><strong>{html.escape(hit["rule"])}</strong> - {html.escape(hit["advice"])}'
                f"<br><span style='font-size:0.82rem;color:#9a3412;'>Matched: {matches_txt}</span></div>",
                unsafe_allow_html=True,
            )

    for note in info_notes:
        st.caption(f"**Note ({note['rule']}):** {note['advice']}")

    exp = compute_local_contributions(active_model, feature_names, posting_df, top_k=10)
    contrib_fig = make_contribution_chart(exp["risk_signals"], exp["trust_signals"])
    if contrib_fig.data:
        st.plotly_chart(contrib_fig, width="stretch")
        st.caption(f"Model: **{active_model_name}** | Explanation: `{exp['method']}`")

    st.markdown("##### Highlighted Phrases in This Posting")
    st.caption(
        "Red underlines push the score **toward Fraudulent**; green underlines push **toward Legitimate**. "
        "Hover any highlighted phrase for its exact log-odds contribution."
    )
    ps = exp["phrase_scores"]
    for field_key, field_label in [
        ("title", "Title"),
        ("company_profile", "Company Profile"),
        ("description", "Description"),
        ("requirements", "Requirements"),
        ("benefits", "Benefits"),
    ]:
        raw_val = str(posting.get(field_key, "") or "")
        if not raw_val.strip():
            continue
        rendered = highlight_text_html(raw_val, ps)
        st.markdown(
            f'<div class="highlight-panel">'
            f'<div class="section-tag">{field_label}</div>'
            f"{rendered}</div>",
            unsafe_allow_html=True,
        )


def render_scanner_tab(
    artifacts: dict[str, Any],
    selected_model_mode: str,
    threshold_override: float | None,
) -> None:
    samples = artifacts["samples"]
    options = artifacts["options"]
    metrics = artifacts["metrics"]
    best_name = metrics["best_model"]
    txt_meta = metrics["text_only_model"]
    lr_thr = float(next(m["oof_best_threshold"] for m in metrics["models"] if m["model"] == "Logistic Regression"))

    def _resolve_model(posting: dict[str, Any], raw_text: str = "", force_multimodal: bool = False):
        if selected_model_mode == "Logistic Regression":
            return artifacts["logreg_model"], "Logistic Regression", artifacts["feature_names"], float(threshold_override or lr_thr), ""
        if selected_model_mode == "Text-Only Ensemble":
            return (
                artifacts["text_only_model"],
                "Text-Only Ensemble",
                artifacts["text_only_feature_names"],
                float(threshold_override or txt_meta["oof_best_threshold"]),
                "Using portal-independent **Text-Only Ensemble** (ignores missing logo/company form fields).",
            )
        if selected_model_mode == best_name or force_multimodal:
            return (
                artifacts["best_model"],
                best_name,
                artifacts["feature_names"],
                float(threshold_override or metrics["best_threshold"]),
                "",
            )
        # Auto mode: route posters/flyers/short screenshots without portal metadata to Text-Only Ensemble
        if has_portal_metadata(posting, raw_text):
            return (
                artifacts["best_model"],
                best_name,
                artifacts["feature_names"],
                float(threshold_override or metrics["best_threshold"]),
                f"Auto-selected **{best_name}** (full text + portal metadata detected).",
            )
        return (
            artifacts["text_only_model"],
            "Text-Only Ensemble",
            artifacts["text_only_feature_names"],
            float(txt_meta["oof_best_threshold"]),
            "Auto-selected **Text-Only Ensemble** (short poster/flyer or screenshot without web-portal metadata, so blank form fields are not penalized).",
        )

    mode = st.radio(
        "How would you like to provide the job posting?",
        options=["Upload or paste whole job ad (Quick)", "Detailed form & sample presets"],
        horizontal=True,
        key="scanner_mode",
    )

    if mode == "Upload or paste whole job ad (Quick)":
        left, right = st.columns([1.05, 1.0], gap="large")
        with left:
            st.subheader("Upload or Paste Job Posting")
            ocr_note = "PNG/JPG screenshot (OCR enabled)" if ocr_available() else "TXT, PDF, DOCX"
            uploaded = st.file_uploader(
                f"Drop a job posting file ({ocr_note}, PDF, DOCX, TXT)",
                type=["png", "jpg", "jpeg", "webp", "pdf", "docx", "txt", "md"],
                key="quick_file_uploader",
            )

            if uploaded is not None:
                sig = (uploaded.name, uploaded.size)
                if st.session_state.get("last_uploaded_sig") != sig:
                    try:
                        with st.spinner("Extracting text from uploaded file..."):
                            extracted, method = extract_text_from_upload(uploaded.getvalue(), uploaded.name)
                        parsed_preview, _ = parse_raw_job_posting(extracted)
                        st.session_state["quick_raw_text"] = extracted
                        st.session_state["quick_extract_info"] = f"Extracted from **{uploaded.name}** via `{method}`"
                        st.session_state["quick_extract_error"] = ""
                        st.session_state["last_uploaded_sig"] = sig
                        st.session_state["quick_flag_logo"] = False
                        st.session_state["quick_flag_questions"] = False
                        st.session_state["quick_flag_remote_override"] = bool(parsed_preview["telecommuting"])
                        st.session_state["quick_meta"] = {}
                        st.session_state["quick_is_image"] = uploaded.name.lower().endswith(
                            (".png", ".jpg", ".jpeg", ".webp", ".bmp")
                        )
                    except Exception as exc:
                        st.session_state["quick_extract_error"] = str(exc)
                        st.session_state["quick_extract_info"] = ""
                        st.session_state["last_uploaded_sig"] = sig

                if st.session_state.get("quick_extract_error"):
                    st.error(st.session_state["quick_extract_error"])
                elif st.session_state.get("quick_extract_info"):
                    st.success(st.session_state["quick_extract_info"])
                if st.session_state.get("quick_is_image") and uploaded.name.lower().endswith(
                    (".png", ".jpg", ".jpeg", ".webp", ".bmp")
                ):
                    with st.expander("Preview uploaded screenshot", expanded=False):
                        st.image(uploaded.getvalue(), caption=uploaded.name, width="stretch")

            if "quick_raw_text" not in st.session_state:
                st.session_state["quick_raw_text"] = ""

            raw_text = st.text_area(
                "Or paste the entire job ad in one box",
                key="quick_raw_text",
                height=260,
                placeholder=(
                    "Paste a job listing from LinkedIn, Indeed, email, or chat. "
                    "The parser will split title, description, and requirements automatically."
                ),
            )

            # One-click quick demo buttons using on_click callbacks (runs before widget instantiation)
            synth_sample = next((s for s in samples if s["tag"] == "Synthetic Demo"), None)
            legit_sample = next(
                (s for s in samples if "Digital Project Manager" in s.get("title", "")),
                next((s for s in samples if s["tag"] == "Held-out Legitimate"), None),
            )

            def _load_quick_sample(sample: dict[str, Any] | None, info: str, is_legit: bool = False) -> None:
                if sample is None:
                    return
                st.session_state["quick_raw_text"] = format_sample_as_raw_text(sample)
                st.session_state["quick_flag_logo"] = bool(int(sample.get("has_company_logo", 0)))
                st.session_state["quick_flag_questions"] = bool(int(sample.get("has_questions", 0)))
                st.session_state["quick_flag_remote_override"] = bool(int(sample.get("telecommuting", 0)))
                st.session_state["quick_extract_info"] = info
                st.session_state["quick_extract_error"] = ""
                st.session_state["quick_meta"] = (
                    {"ground_truth": sample.get("ground_truth"), "orig_title": sample.get("title", "")}
                    if is_legit
                    else {}
                )

            def _clear_quick() -> None:
                st.session_state["quick_raw_text"] = ""
                st.session_state["quick_extract_info"] = ""
                st.session_state["quick_extract_error"] = ""
                st.session_state["quick_flag_logo"] = False
                st.session_state["quick_flag_questions"] = False
                st.session_state["quick_flag_remote_override"] = False
                st.session_state["quick_meta"] = {}
                st.session_state["last_uploaded_sig"] = None

            b1, b2, b3 = st.columns(3)
            with b1:
                st.button(
                    "Try fake job ad",
                    width="stretch",
                    on_click=_load_quick_sample,
                    args=(synth_sample, "Loaded synthetic modern scam example.", False),
                )
            with b2:
                st.button(
                    "Try real job ad",
                    width="stretch",
                    on_click=_load_quick_sample,
                    args=(legit_sample, "Loaded held-out legitimate posting (ground truth: real).", True),
                )
            with b3:
                st.button("Clear", width="stretch", on_click=_clear_quick)

            posting, parse_notes = parse_raw_job_posting(raw_text)

            st.markdown("###### Portal Flags *(optional - not usually visible in plain text)*")
            qf1, qf2, qf3 = st.columns(3)
            with qf1:
                logo_flag = st.checkbox("Verified company logo", key="quick_flag_logo")
            with qf2:
                q_flag = st.checkbox("Screening questions", key="quick_flag_questions")
            with qf3:
                remote_flag = st.checkbox("Remote / WFH", key="quick_flag_remote_override")
            posting["has_company_logo"] = int(logo_flag)
            posting["has_questions"] = int(q_flag)
            posting["telecommuting"] = int(remote_flag)

            if parse_notes:
                st.caption(" | ".join(parse_notes))

            with st.expander("Inspect auto-parsed fields (optional)", expanded=False):
                st.json(
                    {
                        k: (v[:240] + "..." if isinstance(v, str) and len(v) > 240 else v)
                        for k, v in posting.items()
                        if v not in ("", 0)
                    }
                )

        with right:
            m_obj, m_name, m_fnames, m_thr, r_note = _resolve_model(posting, raw_text=raw_text)
            render_prediction_panel(
                posting,
                m_obj,
                m_name,
                m_thr,
                m_fnames,
                meta=st.session_state.get("quick_meta"),
                routing_note=r_note,
            )
        return

    # --- Mode 2: Full detailed form & held-out dataset presets ---
    if "inp_title" not in st.session_state and samples:
        apply_preset_to_state(samples[0])

    preset_labels = ["Custom / blank posting"] + [f"[{s['tag']}] {s['label_name']}" for s in samples]
    col_pre, col_btn = st.columns([4, 1])
    with col_pre:
        chosen_idx = st.selectbox(
            "Load a sample job posting (held-out test set or synthetic demo)",
            options=list(range(len(preset_labels))),
            index=1 if samples else 0,
            format_func=lambda i: preset_labels[i],
            key="preset_picker",
        )
    with col_btn:
        st.write("")
        st.write("")
        if st.button("Load sample", width="stretch"):
            if chosen_idx == 0:
                apply_preset_to_state({})
            else:
                apply_preset_to_state(samples[chosen_idx - 1])
            st.rerun()

    meta = st.session_state.get("active_preset_meta") or {}
    if meta.get("note"):
        st.caption(f"**Active sample:** {meta.get('label_name', '')} - {meta['note']}")

    left, right = st.columns([1.05, 1.0], gap="large")

    with left:
        st.subheader("Job Posting Details")
        title = st.text_input("Job Title", key="inp_title", placeholder="e.g., Senior Data Analyst")
        c_loc, c_sal = st.columns(2)
        with c_loc:
            location = st.text_input("Location (COUNTRY, STATE, CITY)", key="inp_location", placeholder="US, CA, San Francisco")
        with c_sal:
            salary_range = st.text_input("Salary Range (optional)", key="inp_salary_range", placeholder="e.g., 70000-95000")

        description = st.text_area("Job Description", key="inp_description", height=150)
        company_profile = st.text_area(
            "Company Profile (leaving this blank is a strong dataset signal)",
            key="inp_company_profile",
            height=95,
        )
        c_req, c_ben = st.columns(2)
        with c_req:
            requirements = st.text_area("Requirements", key="inp_requirements", height=105)
        with c_ben:
            benefits = st.text_area("Benefits", key="inp_benefits", height=105)

        with st.expander("Structured Metadata & Listing Flags", expanded=True):
            f1, f2, f3 = st.columns(3)
            with f1:
                has_company_logo = st.checkbox("Has company logo", key="inp_has_company_logo")
            with f2:
                has_questions = st.checkbox("Has screening questions", key="inp_has_questions")
            with f3:
                telecommuting = st.checkbox("Remote / telecommuting", key="inp_telecommuting")

            m1, m2 = st.columns(2)
            with m1:
                employment_type = _select_with_fallback("Employment Type", options["employment_type"], "inp_employment_type")
                required_experience = _select_with_fallback("Experience Level", options["required_experience"], "inp_required_experience")
                department = st.text_input("Department (optional)", key="inp_department")
            with m2:
                required_education = _select_with_fallback("Education Level", options["required_education"], "inp_required_education")
                industry = _select_with_fallback("Industry", options["industry"], "inp_industry")
                function = _select_with_fallback("Job Function", options["function"], "inp_function")

    posting = {
        "title": title,
        "location": location,
        "department": department,
        "salary_range": salary_range,
        "company_profile": company_profile,
        "description": description,
        "requirements": requirements,
        "benefits": benefits,
        "telecommuting": int(telecommuting),
        "has_company_logo": int(has_company_logo),
        "has_questions": int(has_questions),
        "employment_type": employment_type,
        "required_experience": required_experience,
        "required_education": required_education,
        "industry": industry,
        "function": function,
    }

    with right:
        m_obj, m_name, m_fnames, m_thr, r_note = _resolve_model(posting, force_multimodal=(selected_model_mode == "Auto"))
        render_prediction_panel(posting, m_obj, m_name, m_thr, m_fnames, meta=meta, routing_note=r_note)


def render_batch_tab(artifacts: dict[str, Any], active_model, threshold: float) -> None:
    st.subheader("Batch CSV Job Posting Scanner")
    st.write(
        "Upload a CSV file containing job postings (supports standard EMSCAD columns such as "
        "`title`, `description`, `company_profile`, `requirements`, `benefits`, `has_company_logo`, etc.), "
        "or score the built-in sample batch."
    )

    c1, c2 = st.columns([2.5, 1])
    with c1:
        uploaded = st.file_uploader("Upload job postings CSV", type=["csv"])
    with c2:
        st.write("")
        st.write("")
        use_sample = st.button("Score built-in sample batch", width="stretch")

    batch_df: pd.DataFrame | None = None
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not parse uploaded CSV: {exc}")
            return
        if batch_df.empty:
            st.warning("Uploaded CSV is empty.")
            return
        if len(batch_df) > 2000:
            st.warning(f"Showing first 2,000 of {len(batch_df):,} rows for fast interactive scoring.")
            batch_df = batch_df.head(2000)
    elif use_sample:
        batch_df = pd.DataFrame(artifacts["samples"])

    if batch_df is None:
        return

    norm_df = ensure_input_frame(batch_df)
    probs = active_model.predict_proba(norm_df)[:, 1]
    preds = (probs >= threshold).astype(int)

    out = batch_df.copy()
    out["scam_probability"] = np.round(probs, 4)
    out["prediction"] = np.where(preds == 1, "Fraudulent", "Legitimate")
    out["safety_flags"] = [
        len(run_safety_checks(row.to_dict())) for _, row in norm_df.iterrows()
    ]
    out_sorted = out.sort_values("scam_probability", ascending=False).reset_index(drop=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(make_kpi_card("Rows Scored", f"{len(out):,}"), unsafe_allow_html=True)
    k2.markdown(make_kpi_card("Flagged Fraudulent", f"{int(preds.sum()):,}", f"{preds.mean()*100:.1f}% of batch"), unsafe_allow_html=True)
    k3.markdown(make_kpi_card("Average Risk", f"{probs.mean()*100:.1f}%"), unsafe_allow_html=True)
    k4.markdown(make_kpi_card("Threshold Used", f"{threshold*100:.1f}%"), unsafe_allow_html=True)

    st.write("")
    hist = go.Figure(
        go.Histogram(x=probs * 100, nbinsx=20, marker_color="#2563eb", opacity=0.85)
    )
    hist.add_vline(x=threshold * 100, line_color="#dc2626", line_dash="dash", annotation_text="Threshold")
    hist.update_layout(
        height=240,
        margin=dict(l=10, r=10, t=30, b=35),
        xaxis_title="Predicted Scam Probability (%)",
        yaxis_title="Postings",
        title="Batch Risk Distribution",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
    )
    st.plotly_chart(hist, width="stretch")

    display_cols = [c for c in ["title", "location", "industry", "scam_probability", "prediction", "safety_flags", "ground_truth"] if c in out_sorted.columns]
    st.dataframe(out_sorted[display_cols], width="stretch", hide_index=True)

    csv_bytes = out_sorted.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Scored CSV",
        data=csv_bytes,
        file_name="scored_job_postings.csv",
        mime="text/csv",
    )


def render_eval_tab(artifacts: dict[str, Any]) -> None:
    metrics = artifacts["metrics"]
    ds = metrics["dataset"]

    st.subheader("Model Evaluation")
    st.info(
        f"**Dataset split:** Raw EMSCAD had **{ds['raw_rows']:,}** postings ({ds['raw_fraud_count']:,} fraud). "
        f"Removed **{ds['exact_duplicates_removed']:,}** exact duplicates -> **{ds['dedup_rows']:,}** rows across "
        f"**{ds['unique_text_groups']:,}** unique `title + description` groups. "
        f"Outer split: **{ds['train_rows']:,} train / {ds['test_rows']:,} test** using **{ds['split_strategy']}**."
    )

    # Comparison table
    rows = []
    for m in metrics["models"]:
        t = m["test_tuned"]
        rows.append(
            {
                "Model": m["model"] + (" (best)" if m["model"] == metrics["best_model"] else ""),
                "CV PR-AUC": f"{m['cv_pr_auc_mean']:.4f} +/- {m['cv_pr_auc_std']:.4f}",
                "Test PR-AUC": round(m["test_pr_auc"], 4),
                "Test ROC-AUC": round(m["test_roc_auc"], 4),
                "OOF Thr": round(m["oof_best_threshold"], 3),
                "Test F1": round(t["f1"], 4),
                "Precision": round(t["precision"], 4),
                "Recall": round(t["recall"], 4),
                "Brier Score": round(m["test_brier"], 4),
                "Train (s)": round(m["train_seconds"], 1),
            }
        )
    st.markdown("##### Model Comparison *(ranked by out-of-fold CV PR-AUC)*")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    best_entry = metrics["models"][0]
    if best_entry.get("weights"):
        w_txt = ", ".join(f"**{k}**: {v:.2f}" for k, v in best_entry["weights"].items() if v > 0)
        st.caption(f"Ensemble weights (tuned on out-of-fold CV PR-AUC): {w_txt}")

    tm = metrics["text_only_model"]
    tm_res = tm["test_metrics"]
    st.info(
        f"**Companion Text-Only Ensemble (for short posters, flyers, and cropped screenshots):** "
        f"Test PR-AUC **{tm_res['pr_auc']:.4f}**, ROC-AUC **{tm_res['roc_auc']:.4f}**, "
        f"F1 **{tm_res['f1']:.4f}** (P={tm_res['precision']:.3f}, R={tm_res['recall']:.3f}) "
        f"at threshold **{tm['oof_best_threshold']:.2f}** using **{tm['feature_count']:,}** text + style features "
        f"(zero portal-metadata dependency)."
    )

    # Curves side by side
    c_pr, c_roc = st.columns(2)
    palette = ["#0f172a", "#15803d", "#2563eb", "#dc2626", "#ea580c", "#7c3aed"]

    with c_pr:
        fig_pr = go.Figure()
        for idx, m in enumerate(metrics["models"]):
            name = m["model"]
            pts = metrics["curves"][name]
            fig_pr.add_trace(
                go.Scatter(
                    x=pts["recall"],
                    y=pts["precision"],
                    mode="lines",
                    name=f"{name} (AP={m['test_pr_auc']:.3f})",
                    line=dict(color=palette[idx % len(palette)], width=2.5),
                )
            )
        baseline = ds["test_fraud_count"] / ds["test_rows"]
        fig_pr.add_hline(y=baseline, line_dash="dot", line_color="#64748b", annotation_text=f"No-skill ({baseline:.3f})")
        fig_pr.update_layout(
            height=340,
            title="Precision-Recall Curve (Held-out Test)",
            xaxis_title="Recall",
            yaxis_title="Precision",
            legend=dict(orientation="h", yanchor="top", y=-0.2),
            margin=dict(l=15, r=15, t=42, b=70),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        st.plotly_chart(fig_pr, width="stretch")

    with c_roc:
        fig_roc = go.Figure()
        for idx, m in enumerate(metrics["models"]):
            name = m["model"]
            pts = metrics["curves"][name]
            fig_roc.add_trace(
                go.Scatter(
                    x=pts["fpr"],
                    y=pts["tpr"],
                    mode="lines",
                    name=f"{name} (AUC={m['test_roc_auc']:.3f})",
                    line=dict(color=palette[idx % len(palette)], width=2.5),
                )
            )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="#64748b"), showlegend=False)
        )
        fig_roc.update_layout(
            height=340,
            title="ROC Curve (Held-out Test)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            legend=dict(orientation="h", yanchor="top", y=-0.2),
            margin=dict(l=15, r=15, t=42, b=70),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        st.plotly_chart(fig_roc, width="stretch")

    # Feature-group Ablation
    st.markdown("##### Feature-Group Ablation Study *(Logistic Regression, threshold = 0.50)*")
    abl_df = pd.DataFrame(metrics["ablation"])
    c_abl1, c_abl2 = st.columns([1.2, 1])
    with c_abl1:
        fig_abl = go.Figure()
        fig_abl.add_trace(go.Bar(name="PR-AUC", x=abl_df["feature_set"], y=abl_df["pr_auc"], marker_color="#2563eb"))
        fig_abl.add_trace(go.Bar(name="ROC-AUC", x=abl_df["feature_set"], y=abl_df["roc_auc"], marker_color="#0ea5e9"))
        fig_abl.add_trace(go.Bar(name="F1 @ 0.50", x=abl_df["feature_set"], y=abl_df["f1_at_050"], marker_color="#059669"))
        fig_abl.update_layout(
            barmode="group",
            height=290,
            yaxis=dict(range=[0, 1.05]),
            margin=dict(l=10, r=10, t=25, b=30),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        st.plotly_chart(fig_abl, width="stretch")
    with c_abl2:
        st.dataframe(abl_df, width="stretch", hide_index=True)

    # Interactive Threshold Simulator
    st.markdown("##### Interactive Threshold Simulator (Held-out Test Set)")
    sim_c1, sim_c2 = st.columns([1, 2])
    model_names = [m["model"] for m in metrics["models"]]
    with sim_c1:
        sim_model = st.selectbox("Model to inspect", options=model_names, index=0)
        sim_default = next(m["oof_best_threshold"] for m in metrics["models"] if m["model"] == sim_model)
        sim_thr = st.slider("Alert Threshold", min_value=0.05, max_value=0.95, value=float(sim_default), step=0.01)

    y_true = np.array(metrics["test_predictions"]["y_test"])
    probs = np.array(metrics["test_predictions"]["probs"][sim_model])
    preds = (probs >= sim_thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)

    with sim_c2:
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(make_kpi_card("Precision", f"{prec:.3f}", f"{fp} false alarms"), unsafe_allow_html=True)
        m2.markdown(make_kpi_card("Recall", f"{rec:.3f}", f"{fn} frauds missed"), unsafe_allow_html=True)
        m3.markdown(make_kpi_card("F1 Score", f"{f1:.3f}"), unsafe_allow_html=True)
        m4.markdown(make_kpi_card("Caught Fraud", f"{tp} / {tp + fn}"), unsafe_allow_html=True)

    cm_fig = go.Figure(
        data=go.Heatmap(
            z=[[int(tn), int(fp)], [int(fn), int(tp)]],
            x=["Predicted Legit", "Predicted Fraud"],
            y=["Actual Legit", "Actual Fraud"],
            text=[[f"TN: {tn:,}", f"FP: {fp:,}"], [f"FN: {fn:,}", f"TP: {tp:,}"]],
            texttemplate="%{text}",
            textfont={"size": 16},
            colorscale="Blues",
            showscale=False,
        )
    )
    cm_fig.update_layout(height=260, margin=dict(l=20, r=20, t=25, b=20), yaxis_autorange="reversed")
    st.plotly_chart(cm_fig, width="stretch")

    # Global top features
    st.markdown("##### Global Top Predictive Signals (Logistic Regression Signed Log-Odds)")
    gl = metrics["global_features_linear"]
    cg1, cg2 = st.columns(2)
    with cg1:
        risk_items = list(reversed(gl["top_risk"][:15]))
        fig_r = go.Figure(
            go.Bar(x=[d["weight"] for d in risk_items], y=[d["label"] for d in risk_items], orientation="h", marker_color="#dc2626")
        )
        fig_r.update_layout(
            height=400,
            title="Strongest Scam Signals (+)",
            xaxis_title="Weight (log-odds)",
            margin=dict(l=10, r=15, t=38, b=35),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        st.plotly_chart(fig_r, width="stretch")
    with cg2:
        trust_items = list(reversed(gl["top_trust"][:15]))
        fig_t = go.Figure(
            go.Bar(x=[d["weight"] for d in trust_items], y=[d["label"] for d in trust_items], orientation="h", marker_color="#059669")
        )
        fig_t.update_layout(
            height=400,
            title="Strongest Legitimacy Signals (-)",
            xaxis_title="Weight (log-odds)",
            margin=dict(l=10, r=15, t=38, b=35),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        st.plotly_chart(fig_t, width="stretch")


def render_eda_tab(artifacts: dict[str, Any]) -> None:
    eda = artifacts["eda"]
    st.subheader("EMSCAD Dataset Insights")

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(make_kpi_card("Unique Postings", f"{eda['total_rows']:,}"), unsafe_allow_html=True)
    k2.markdown(make_kpi_card("Fraudulent Rate", f"{eda['fraud_rate_pct']:.2f}%", f"{eda['fraud_count']:,} scam listings"), unsafe_allow_html=True)
    k3.markdown(
        make_kpi_card("Median Profile Len", f"{eda['median_profile_len_fraud']} vs {eda['median_profile_len_real']}", "Fraud vs Legit chars"),
        unsafe_allow_html=True,
    )
    k4.markdown(
        make_kpi_card("Median Desc Len", f"{eda['median_desc_len_fraud']} vs {eda['median_desc_len_real']}", "Fraud vs Legit chars"),
        unsafe_allow_html=True,
    )

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        miss_df = pd.DataFrame(eda["missingness"]).sort_values("missing_fraud_pct", ascending=True)
        fig_m = go.Figure()
        fig_m.add_trace(go.Bar(name="Legitimate", y=miss_df["field"], x=miss_df["missing_real_pct"], orientation="h", marker_color="#059669"))
        fig_m.add_trace(go.Bar(name="Fraudulent", y=miss_df["field"], x=miss_df["missing_fraud_pct"], orientation="h", marker_color="#dc2626"))
        fig_m.update_layout(
            barmode="group",
            height=380,
            title="Missing Field Rate (%) by Class",
            xaxis_title="% of postings leaving field blank",
            margin=dict(l=10, r=15, t=40, b=35),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        st.plotly_chart(fig_m, width="stretch")

    with c2:
        bin_df = pd.DataFrame(eda["binary_flags"])
        ct_df = pd.DataFrame(eda["contact_rates"])
        comb_labels = list(bin_df["flag"]) + list(ct_df["signal"])
        comb_real = list(bin_df["real_pct"]) + list(ct_df["real_pct"])
        comb_fraud = list(bin_df["fraud_pct"]) + list(ct_df["fraud_pct"])
        fig_b = go.Figure()
        fig_b.add_trace(go.Bar(name="Legitimate", x=comb_labels, y=comb_real, marker_color="#059669"))
        fig_b.add_trace(go.Bar(name="Fraudulent", x=comb_labels, y=comb_fraud, marker_color="#dc2626"))
        fig_b.update_layout(
            barmode="group",
            height=380,
            title="Listing Flags & Contact Signals (%)",
            yaxis_title="% of postings with signal",
            margin=dict(l=10, r=15, t=40, b=65),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        st.plotly_chart(fig_b, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        ind_df = pd.DataFrame(eda["top_industries"]).sort_values("fraud_rate_pct", ascending=True)
        fig_i = go.Figure(
            go.Bar(
                x=ind_df["fraud_rate_pct"],
                y=ind_df["industry"],
                orientation="h",
                marker_color="#ea580c",
                customdata=ind_df[["count", "fraud_count"]],
                hovertemplate="<b>%{y}</b><br>Fraud rate: %{x:.2f}%<br>Fraud / Total: %{customdata[1]} / %{customdata[0]}<extra></extra>",
            )
        )
        fig_i.update_layout(
            height=380,
            title="Industries with Highest Fraud Rate (>= 40 postings)",
            xaxis_title="Fraud rate (%)",
            margin=dict(l=10, r=15, t=40, b=35),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        st.plotly_chart(fig_i, width="stretch")

    with c4:
        cnt_df = pd.DataFrame(eda["top_countries"]).sort_values("fraud_rate_pct", ascending=True)
        fig_c = go.Figure(
            go.Bar(
                x=cnt_df["fraud_rate_pct"],
                y=cnt_df["country"],
                orientation="h",
                marker_color="#2563eb",
                customdata=cnt_df[["count", "fraud_count"]],
                hovertemplate="<b>%{y}</b><br>Fraud rate: %{x:.2f}%<br>Fraud / Total: %{customdata[1]} / %{customdata[0]}<extra></extra>",
            )
        )
        fig_c.update_layout(
            height=380,
            title="Fraud Rate by Top Posting Countries (>= 40 postings)",
            xaxis_title="Fraud rate (%)",
            margin=dict(l=10, r=15, t=40, b=35),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
        )
        st.plotly_chart(fig_c, width="stretch")


def main() -> None:
    try:
        artifacts = load_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    metrics = artifacts["metrics"]
    best_name = metrics["best_model"]
    best_row = metrics["models"][0]

    with st.sidebar:
        st.markdown("### Controls")
        model_choices = ["Auto", best_name, "Text-Only Ensemble", "Logistic Regression"]
        # Deduplicate while preserving order
        seen = set()
        model_choices = [x for x in model_choices if not (x in seen or seen.add(x))]
        selected_model_mode = st.radio(
            "Model mode",
            options=model_choices,
            index=0,
            help="Auto uses the full multimodal ensemble for web listings and the Text-Only Ensemble for short posters/screenshots.",
        )

        txt_meta = metrics["text_only_model"]
        if selected_model_mode in ("Auto", best_name):
            batch_model = artifacts["best_model"]
            default_thr = float(metrics["best_threshold"])
            thr_label = best_name
        elif selected_model_mode == "Text-Only Ensemble":
            batch_model = artifacts["text_only_model"]
            default_thr = float(txt_meta["oof_best_threshold"])
            thr_label = "Text-Only Ensemble"
        else:
            batch_model = artifacts["logreg_model"]
            lr_row = next(m for m in metrics["models"] if m["model"] == "Logistic Regression")
            default_thr = float(lr_row["oof_best_threshold"])
            thr_label = "Logistic Regression"

        threshold = st.slider(
            "Fraud alert threshold",
            min_value=0.05,
            max_value=0.95,
            value=default_thr,
            step=0.01,
            key=f"thr_{selected_model_mode}",
            help="Defaults to the out-of-fold F1-optimal threshold.",
        )
        st.caption(f"Default OOF threshold for {thr_label}: **{default_thr:.2f}**")
        st.divider()
        st.markdown("**Best Model Summary**")
        st.write(f"- Winner: **{best_name}**")
        st.write(f"- Test PR-AUC: **{best_row['test_pr_auc']:.4f}**")
        st.write(f"- Test ROC-AUC: **{best_row['test_roc_auc']:.4f}**")
        st.write(f"- Test F1 (tuned): **{best_row['test_tuned']['f1']:.4f}**")
        st.write(f"- Features: **{metrics['dataset']['feature_count']:,}**")
        st.divider()
        st.caption(
            "Dataset: EMSCAD (University of the Aegean). "
            "Predictions are advisory; verify employers independently."
        )

    st.title("Fake Job Posting Detector")
    st.caption(
        f"Word + char TF-IDF + metadata ensemble with dedicated Text-Only mode for posters/screenshots, "
        f"TreeSHAP explanations, and modern scam rules. Mode: **{selected_model_mode}**"
    )

    tab_scan, tab_batch, tab_eval, tab_eda = st.tabs(
        ["Scanner", "Batch CSV Scan", "Model Evaluation", "Dataset Insights"]
    )
    with tab_scan:
        thr_override = None if selected_model_mode == "Auto" else threshold
        render_scanner_tab(artifacts, selected_model_mode, thr_override)
    with tab_batch:
        render_batch_tab(artifacts, batch_model, threshold)
    with tab_eval:
        render_eval_tab(artifacts)
    with tab_eda:
        render_eda_tab(artifacts)


if __name__ == "__main__":
    main()
