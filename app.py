"""
app.py — AI Data Intelligence Engine v3
Fixes:
  - Leaderboard Arrow/PyArrow serialization error (mixed str+float columns)
  - use_container_width → width='stretch'
  - Sidebar simplified: no model picker, no Optuna toggle (auto-handled)
  - Simulator shows original column labels + human-readable categorical options
"""
from dotenv import load_dotenv
import os
import io
import json
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import requests

from engine import DataEngine
from models import ModelEngine

warnings.filterwarnings("ignore")
load_dotenv()
st.set_page_config(page_title="AI Data Intelligence Engine", layout="wide")

# ── Session state ──────────────────────────────────────────────────────────────
for key, default in [("trained", False), ("results", None), ("llm_advice", None)]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Groq helper ────────────────────────────────────────────────────────────────

GROQ_MODEL = "llama-3.3-70b-versatile"   # best quality, hardcoded — user doesn't need to pick

def ask_llm_feature_advisor(df, target_col, importance_df, p_type, report, api_key):
    sample_rows = df.head(5).to_dict(orient="records")
    corr_str = ""
    try:
        num_df = df.select_dtypes(include="number")
        if target_col in num_df.columns:
            corr = num_df.corr()[target_col].drop(target_col)\
                         .sort_values(key=abs, ascending=False).head(10)
            corr_str = corr.to_string()
    except Exception:
        pass

    prompt = f"""You are an expert data scientist advising on a machine-learning project.

TASK: {p_type} — predicting '{target_col}'

COLUMN NAMES & DTYPES:
{json.dumps({c: str(df[c].dtype) for c in df.columns}, indent=2)}

SAMPLE ROWS (first 5):
{json.dumps(sample_rows, indent=2, default=str)}

TOP-10 FEATURE IMPORTANCES:
{json.dumps(importance_df.head(10).to_dict(orient="records"), indent=2)}

CORRELATION WITH TARGET:
{corr_str}

ENGINE LOGS:
{chr(10).join(report)}

Give me:
1. Which features are most useful and why.
2. Which features look like noise or data leakage to drop.
3. 3–5 concrete new features to engineer (e.g. "ratio of A/B because...").
4. Any preprocessing improvements.
5. One-sentence summary of the highest-impact change.

Use actual column names. Be concise."""

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
        json={"model": GROQ_MODEL, "max_tokens": 1024,
              "messages": [{"role": "user", "content": prompt}],
              "temperature": 0.3},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# ── Leaderboard helper — fixes Arrow serialization ─────────────────────────────

def render_leaderboard(leaderboard: pd.DataFrame, metric_name: str):
    """
    Converts the leaderboard to all-string display so PyArrow never
    chokes on mixed-type columns (numeric + "Error" + "—").
    """
    lb = leaderboard.copy()

    # Sort by hold-out score if available
    sort_col = f"Hold-out {metric_name}"
    if sort_col in lb.columns:
        lb["_sort"] = pd.to_numeric(lb[sort_col], errors="coerce")
        lb = lb.sort_values("_sort", ascending=(metric_name == "RMSE"),
                            na_position="last").drop(columns=["_sort"])

    lb = lb.reset_index(drop=True)
    lb.index += 1

    # Convert every column to plain str so Arrow never fails
    lb_display = lb.copy()
    for col in lb_display.columns:
        lb_display[col] = lb_display[col].astype(str)

    st.dataframe(lb_display, width="stretch")


# ── Simulator helper — human-readable inputs ───────────────────────────────────

def build_simulator(X_data: pd.DataFrame, original_df: pd.DataFrame,
                    col_mapping: dict) -> dict:
    """
    Renders slider/selectbox inputs using original column names and
    actual category labels (not 0/1 encoded numbers).

    col_mapping: {engineered_col_name: {"original": str, "type": "numeric"|"binary"|"category", ...}}
    """
    user_input = {}
    cols_ui = st.columns(3)

    for i, eng_col in enumerate(X_data.columns):
        s     = X_data[eng_col]
        info  = col_mapping.get(eng_col, {})
        label = info.get("label", eng_col)

        with cols_ui[i % 3]:
            kind = info.get("type", "numeric")

            if kind == "category":
                options = info.get("options", ["No", "Yes"])
                chosen  = st.selectbox(label, options, key=f"sim_{eng_col}")
                opt_map = info.get("option_map", {o: idx for idx, o in enumerate(options)})
                user_input[eng_col] = opt_map.get(chosen, 0)

            elif kind == "binary":
                options = info.get("options", ["No", "Yes"])
                chosen  = st.selectbox(label, options, key=f"sim_{eng_col}")
                user_input[eng_col] = 1 if chosen == options[-1] else 0

            else:
                cmin  = float(s.min())
                cmax  = float(s.max())
                cmean = float(s.mean())

                # Single guard: any flat range → number_input, no slider
                if cmin >= cmax:
                    user_input[eng_col] = st.number_input(
                        label, value=round(cmean, 4), key=f"sim_{eng_col}")
                else:
                    orig_col = info.get("original", eng_col)
                    is_int   = (orig_col in original_df.columns and
                                pd.api.types.is_integer_dtype(original_df[orig_col]))
                    if is_int:
                        imin = int(cmin)
                        imax = int(cmax)
                        # int truncation can collapse range e.g. 0.1→0 and 0.9→0
                        if imin >= imax:
                            user_input[eng_col] = st.number_input(
                                label, value=int(cmean), key=f"sim_{eng_col}")
                        else:
                            user_input[eng_col] = st.slider(
                                label, imin, imax,
                                max(imin, min(imax, int(cmean))),
                                step=1, key=f"sim_{eng_col}")
                    else:
                        user_input[eng_col] = st.slider(
                            label, cmin, cmax,
                            max(cmin, min(cmax, round(cmean, 4))),
                            key=f"sim_{eng_col}")

    return user_input


def build_col_mapping(X_data: pd.DataFrame, original_df: pd.DataFrame) -> dict:
    """
    Best-effort mapping: for each engineered column, figure out what
    the original column was and what kind of input to show.
    Works by checking if the engineered col name starts with an original col name.
    """
    orig_cols   = set(original_df.columns)
    mapping     = {}

    for eng_col in X_data.columns:
        info = {"label": eng_col, "type": "numeric", "original": eng_col}

        # OHE columns look like "gender_Male" → orig = "gender", option = "Male"
        for orig in orig_cols:
            if eng_col.startswith(orig + "_"):
                suffix = eng_col[len(orig) + 1:]
                info["label"]    = f"{orig}: {suffix}?"
                info["type"]     = "binary"
                info["original"] = orig
                info["options"]  = ["No", "Yes"]
                break
            elif eng_col == orig:
                s_orig = original_df[orig].dropna()
                info["original"] = orig
                if pd.api.types.is_bool_dtype(s_orig):
                    info["type"]    = "binary"
                    info["options"] = ["No", "Yes"]
                elif not pd.api.types.is_numeric_dtype(s_orig):
                    # Categorical that was freq-encoded
                    unique_vals = sorted(s_orig.astype(str).unique().tolist())
                    if len(unique_vals) <= 20:
                        info["type"]    = "category"
                        info["label"]   = orig
                        # Map category → freq-encoded float
                        freq = s_orig.astype(str).value_counts(normalize=True)
                        info["options"]    = unique_vals
                        info["option_map"] = {v: float(freq.get(v, 0))
                                              for v in unique_vals}
                    else:
                        info["type"] = "numeric"
                else:
                    info["type"] = "numeric"
                break

        # Tidy up label: remove underscores, title-case
        if info["label"] == eng_col:
            info["label"] = eng_col.replace("_", " ").title()

        mapping[eng_col] = info

    return mapping


# ── Title ──────────────────────────────────────────────────────────────────────
st.title("🧠 AI Data Intelligence Engine")
st.markdown("---")

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.header("📂 Data Input")
uploaded_file = st.sidebar.file_uploader("Upload your CSV", type=["csv"])

if uploaded_file:

    @st.cache_data
    def load_data(file_name, raw_bytes):
        return pd.read_csv(io.BytesIO(raw_bytes))

    raw_bytes = uploaded_file.read()
    df        = load_data(uploaded_file.name, raw_bytes)

    st.sidebar.subheader("⚙️ Configuration")
    target_col = st.sidebar.selectbox("Target column (y)", df.columns)
    entity_col = st.sidebar.selectbox(
        "Entity / ID column (optional)", [None] + list(df.columns))

    st.sidebar.markdown("---")
    st.sidebar.subheader("🤖 AI Feature Advisor")
    groq_api_key = st.sidebar.text_input(
        "Groq API Key (optional)",
        type="password",
        placeholder="gsk_...",
        help="Free key at console.groq.com — needed only for the AI Feature Advisor tab.",
    )

    if st.sidebar.button("🚀 Run Intelligence Engine"):
        st.session_state.trained    = False
        st.session_state.results    = None
        st.session_state.llm_advice = None

        with st.spinner("⚙️ Processing dataset & training models…"):
            try:
                engine = DataEngine(df, target_col, entity_col)
                X, y, report, p_type, is_ts, is_imb, tmap = engine.run_pipeline()

                # Always try Optuna + ensemble internally; ModelEngine handles
                # graceful fallback if optuna not installed.
                model_eng = ModelEngine(X, y, p_type)
                (best_model, best_name, score,
                 m_name, importance, leaderboard) = model_eng.train_and_evaluate()

                # Build simulator column mapping from original df
                col_mapping = build_col_mapping(X, df)

                st.session_state.results = dict(
                    df=df, X=X, y=y, report=report, p_type=p_type,
                    is_ts=is_ts, is_imb=is_imb, tmap=tmap,
                    best_model=best_model, best_name=best_name,
                    score=score, m_name=m_name,
                    importance=importance, leaderboard=leaderboard,
                    target_col=target_col, col_mapping=col_mapping,
                )
                st.session_state.trained = True

            except Exception as exc:
                st.error(f"❌ Engine failed: {exc}")
                st.exception(exc)

    # ── Tabs ───────────────────────────────────────────────────────────────────
    if st.session_state.trained and st.session_state.results:
        res = st.session_state.results

        tab1, tab2, tab3 = st.tabs(
            ["📊 Results & Simulator", "🤖 AI Feature Advisor", "📄 Logs"])

        # ── TAB 1 ──────────────────────────────────────────────────────────────
        with tab1:
            st.success("✅ Analysis complete!")
            m1, m2, m3 = st.columns(3)
            m1.metric("Problem Type", res["p_type"])
            m2.metric("Time Series",  "Yes" if res["is_ts"]  else "No")
            m3.metric("Imbalanced",   "Yes" if res["is_imb"] else "No")

            st.divider()
            st.header("🏆 Model Leaderboard")
            render_leaderboard(res["leaderboard"], res["m_name"])

            st.metric(
                label=f"🥇 Best: {res['best_name']}",
                value=f"{res['score']:.4f}",
                help=f"Metric: {res['m_name']}")

            st.divider()
            st.subheader("📊 Feature Importance (Top 20)")
            top_imp = res["importance"].head(20).set_index("Feature")
            st.bar_chart(top_imp["Importance"])

            # ── Prediction Simulator ───────────────────────────────────────────
            st.divider()
            st.header("🔮 Prediction Simulator")
            st.info("Fill in the values below and click **Predict**.")

            user_input = build_simulator(
                X_data      = res["X"],
                original_df = res["df"],
                col_mapping = res["col_mapping"],
            )

            if st.button("✨ Predict", type="primary"):
                try:
                    input_df   = pd.DataFrame([user_input])
                    prediction = res["best_model"].predict(input_df)[0]

                    st.divider()
                    st.subheader("🎯 Result")

                    if res["p_type"] == "CLASSIFICATION":
                        tm = res.get("tmap")
                        if tm is not None:
                            try:
                                label = tm.inverse_transform(
                                    [int(round(prediction))])[0]
                            except Exception:
                                label = str(int(round(prediction)))
                        else:
                            label = "Positive" if prediction >= 0.5 else "Negative"

                        c1, c2 = st.columns(2)
                        with c1:
                            st.success(f"**Predicted:** {label}")
                        with c2:
                            if hasattr(res["best_model"], "predict_proba"):
                                probs = res["best_model"].predict_proba(input_df)[0]
                                conf  = float(np.max(probs))
                                st.metric("Confidence", f"{conf*100:.1f}%")
                                st.progress(conf)
                    else:
                        st.metric(
                            label=f"Predicted {res['y'].name}",
                            value=f"{prediction:,.4f}")

                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
                    st.exception(exc)

        # ── TAB 2: AI Advisor ──────────────────────────────────────────────────
        with tab2:
            st.header("🤖 AI Feature Advisor")
            st.markdown(
                "An LLM analyses your dataset and feature importances to suggest "
                "**concrete improvements** that could boost accuracy.")

            if st.session_state.llm_advice:
                st.markdown(st.session_state.llm_advice)
                if st.button("🔄 Get Fresh Advice"):
                    st.session_state.llm_advice = None
                    st.rerun()
            elif not groq_api_key:
                st.info(
                    "Add your **Groq API key** in the sidebar to activate this feature.  \n"
                    "It's free at [console.groq.com](https://console.groq.com) — "
                    "takes 30 seconds to set up.")
            else:
                if st.button("🧠 Analyse My Dataset", type="primary"):
                    with st.spinner("Analysing your dataset…"):
                        try:
                            advice = ask_llm_feature_advisor(
                                df            = res["df"],
                                target_col    = res["target_col"],
                                importance_df = res["importance"],
                                p_type        = res["p_type"],
                                report        = res["report"],
                                api_key       = os.getenv("GROQ_API_KEY"),
                            )
                            st.session_state.llm_advice = advice
                            st.rerun()
                        except Exception as exc:
                            st.error(f"AI Advisor failed: {exc}")
                            st.exception(exc)

        # ── TAB 3: Logs ────────────────────────────────────────────────────────
        with tab3:
            st.header("📄 Processing Logs")
            for log in res["report"]:
                st.write(log)

else:
    st.info("👈 Upload a CSV file from the sidebar to get started.")