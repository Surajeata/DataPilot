"""Modern Streamlit frontend for DataPilot — Automated Data Analyst."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from analyst_engine import (
    DEFAULT_MODEL,
    answer_question,
    clean_dataframe,
    generate_executive_report,
    load_dataset,
    profile_dataframe,
    render_chart_from_spec,
    suggest_charts,
)

load_dotenv()

st.set_page_config(
    page_title="DataPilot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------------------------------------------------
# Modern SaaS UI Theme & Styling (forced crisp light theme)
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Main light canvas */
    .stApp {
        background: linear-gradient(180deg, #F5F7FF 0%, #F8FAFC 45%, #F1F5F9 100%) !important;
        color: #0F172A !important;
    }

    /* Hide top black Streamlit header/toolbar, sidebar toggle & footer */
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"] {
        display: none !important;
        height: 0 !important;
        visibility: hidden !important;
    }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* Constrain top padding */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1200px;
    }

    /* Hero Banner */
    .dp-hero {
        background: linear-gradient(135deg, #1E1B4B 0%, #3730A3 48%, #0EA5E9 100%);
        border-radius: 20px;
        padding: 2rem 2.25rem;
        color: #FFFFFF !important;
        box-shadow: 0 18px 40px -15px rgba(55, 48, 163, 0.35);
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
    }
    .dp-hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #E0F2FE !important;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.75rem;
    }
    .dp-hero h1,
    .dp-hero h1 span,
    .dp-hero .dp-title {
        font-size: 2.35rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.025em !important;
        margin: 0 0 0.45rem 0 !important;
        color: #FFFFFF !important;
        line-height: 1.15 !important;
    }
    .dp-hero p {
        font-size: 1.02rem;
        color: #E2E8F0 !important;
        margin: 0;
        max-width: 680px;
        line-height: 1.55;
    }

    /* Upload Card Container */
    .dp-card-label {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #4338CA !important;
        margin-bottom: 0.35rem;
    }

    /* KPI Cards */
    .dp-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 1rem;
        margin: 1.25rem 0 1.5rem 0;
    }
    @media (max-width: 768px) {
        .dp-kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    .dp-kpi {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #4F46E5;
        border-radius: 16px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }
    .dp-kpi.accent-cyan { border-top-color: #0EA5E9; }
    .dp-kpi.accent-amber { border-top-color: #F59E0B; }
    .dp-kpi.accent-emerald { border-top-color: #10B981; }
    .dp-kpi-title {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748B !important;
        margin-bottom: 0.25rem;
    }
    .dp-kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #0F172A !important;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .dp-kpi-sub {
        font-size: 0.78rem;
        font-weight: 500;
        color: #64748B !important;
        margin-top: 0.2rem;
    }

    /* File Uploader Styling (fixes dark-mode black Upload button & faint text) */
    [data-testid="stFileUploader"] {
        background: #FFFFFF !important;
        border: 2px dashed #C7D2FE !important;
        border-radius: 16px !important;
        padding: 1rem 1.25rem !important;
        box-shadow: 0 4px 16px rgba(79, 70, 229, 0.06);
    }
    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploaderDropzone"] {
        background: #FFFFFF !important;
        border: none !important;
        padding: 0.25rem 0 !important;
        color: #0F172A !important;
    }
    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] label p {
        color: #0F172A !important;
        font-weight: 600 !important;
    }
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: #475569 !important;
        font-weight: 500 !important;
    }
    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploaderDropzone"] button {
        background: linear-gradient(135deg, #4F46E5 0%, #2563EB 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.45rem 1.1rem !important;
        box-shadow: 0 4px 12px -2px rgba(79, 70, 229, 0.35) !important;
    }
    [data-testid="stFileUploader"] button span,
    [data-testid="stFileUploader"] button svg,
    [data-testid="stFileUploaderDropzone"] button span,
    [data-testid="stFileUploaderDropzone"] button svg {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }
    [data-testid="stFileUploader"] button:hover,
    [data-testid="stFileUploaderDropzone"] button:hover {
        opacity: 0.92 !important;
        color: #FFFFFF !important;
    }

    /* Help tooltip icon visibility */
    [data-testid="stTooltipIcon"] svg {
        stroke: #64748B !important;
        color: #64748B !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 0.35rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
        color: #475569 !important;
        border: none !important;
        background: transparent;
        transition: all 0.15s ease;
    }
    .stTabs [aria-selected="true"],
    .stTabs [aria-selected="true"] p {
        background: linear-gradient(135deg, #4F46E5 0%, #0EA5E9 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Primary Buttons */
    div.stButton > button[kind="primary"],
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #4F46E5 0%, #2563EB 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.55rem 1.25rem !important;
        font-weight: 600 !important;
        box-shadow: 0 6px 16px -4px rgba(79, 70, 229, 0.35);
        transition: transform 0.12s ease, box-shadow 0.12s ease;
    }
    div.stButton > button[kind="primary"] p,
    div.stDownloadButton > button p {
        color: #FFFFFF !important;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 20px -4px rgba(79, 70, 229, 0.45);
        color: #FFFFFF !important;
    }
    div.stButton > button[kind="secondary"] {
        background: #FFFFFF !important;
        color: #334155 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }

    /* Clean content headings */
    .main h2, .main h3, .main h4 {
        color: #0F172A !important;
        letter-spacing: -0.015em;
    }

    /* Chat input */
    [data-testid="stChatInput"] {
        border-radius: 14px;
        border: 1px solid #CBD5E1;
        background: #FFFFFF;
    }

    /* White cards for dataframes */
    [data-testid="stDataFrame"] {
        background: #FFFFFF;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def resolve_api_key() -> str:
    """Read Gemini API key silently from Streamlit Secrets or environment."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


api_key = resolve_api_key()
model = DEFAULT_MODEL

# ------------------------------------------------------------------
# Hero Header (inline white color guarantees visibility in all themes)
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="dp-hero">
        <div class="dp-hero-badge">AI-Powered Analytics Studio</div>
        <h1 class="dp-title" style="color: #FFFFFF !important;">📊 DataPilot</h1>
        <p style="color: #E2E8F0 !important;">Turn raw spreadsheets and CSV files into clean datasets, interactive visuals, executive reports, and instant answers — in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Prominent Upload Section Right Under the Heading
# ------------------------------------------------------------------
st.markdown('<div class="dp-card-label">Start with your data</div>', unsafe_allow_html=True)

up_col, sample_col = st.columns([3, 1], vertical_alignment="center")
with up_col:
    uploaded_file = st.file_uploader(
        "Upload your CSV, Excel, or JSON file",
        type=["csv", "xlsx", "xls", "json"],
        help="Supported formats: CSV, Excel (.xlsx/.xls), JSON",
    )
with sample_col:
    use_sample = st.toggle(
        "Try sample sales data",
        value=not bool(uploaded_file),
        help="Explore DataPilot instantly using a built-in sales dataset.",
    )

sample_path = Path(__file__).parent / "sample_data.csv"

raw_df: pd.DataFrame | None = None
dataset_name = ""

if uploaded_file is not None:
    try:
        raw_df = load_dataset(uploaded_file)
        dataset_name = uploaded_file.name
    except Exception as exc:
        st.error(f"Could not read that file: {exc}")
        st.stop()
elif use_sample and sample_path.exists():
    raw_df = pd.read_csv(sample_path)
    dataset_name = "sample_data.csv"

if raw_df is None:
    st.info("Upload a file above — or switch on **Try sample sales data** — to start exploring.")
    st.stop()

# Reset state whenever a new dataset is selected
if st.session_state.get("dataset_name") != dataset_name:
    st.session_state["dataset_name"] = dataset_name
    st.session_state["working_df"] = raw_df.copy()
    st.session_state["clean_log"] = []
    st.session_state["report_md"] = ""
    st.session_state["chart_specs"] = []
    st.session_state["chat_history"] = []

df: pd.DataFrame = st.session_state["working_df"]
profile = profile_dataframe(df)

# ------------------------------------------------------------------
# Styled KPI Cards
# ------------------------------------------------------------------
st.markdown(
    f"""
    <div class="dp-kpi-grid">
        <div class="dp-kpi">
            <div class="dp-kpi-title">Total Rows</div>
            <div class="dp-kpi-value">{profile['rows']:,}</div>
            <div class="dp-kpi-sub">Active dataset: {dataset_name}</div>
        </div>
        <div class="dp-kpi accent-cyan">
            <div class="dp-kpi-title">Columns</div>
            <div class="dp-kpi-value">{profile['columns']:,}</div>
            <div class="dp-kpi-sub">{len(profile['numeric_cols'])} numeric · {len(profile['categorical_cols'])} categorical</div>
        </div>
        <div class="dp-kpi accent-amber">
            <div class="dp-kpi-title">Missing Cells</div>
            <div class="dp-kpi-value">{profile['total_missing_cells']:,}</div>
            <div class="dp-kpi-sub">{profile['missing_pct_overall']}% of total cells</div>
        </div>
        <div class="dp-kpi accent-emerald">
            <div class="dp-kpi-title">Duplicate Rows</div>
            <div class="dp-kpi-value">{profile['duplicate_rows']:,}</div>
            <div class="dp-kpi-sub">{'Ready for analysis' if profile['duplicate_rows'] == 0 else 'Cleanable in 1 click'}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Main Navigation Tabs
# ------------------------------------------------------------------
tab_overview, tab_clean, tab_charts, tab_report, tab_chat = st.tabs(
    [
        "🔍 Overview & Profile",
        "🧹 Data Cleaning",
        "📈 Auto Visuals",
        "📝 AI Report",
        "💬 Know More About Your Data",
    ]
)

# --- Tab 1: Overview & Profile ---
with tab_overview:
    st.subheader(f"Dataset Preview — {dataset_name}")
    st.dataframe(df.head(50), use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Column Breakdown")
        st.dataframe(profile["column_summary"], use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("#### Numeric Summary")
        if profile["numeric_cols"]:
            st.dataframe(df[profile["numeric_cols"]].describe().round(2), use_container_width=True)
        else:
            st.info("No numeric columns detected in this dataset.")

        if profile["outliers"]:
            st.markdown("#### Potential Outliers")
            outlier_df = pd.DataFrame.from_dict(profile["outliers"], orient="index")
            st.dataframe(outlier_df, use_container_width=True)

# --- Tab 2: Data Cleaning ---
with tab_clean:
    st.subheader("One-Click Data Cleaning")
    st.write("Tidy up missing values, duplicates, extra spaces, and date columns, then export your cleaned file.")

    opt1, opt2 = st.columns(2)
    with opt1:
        opt_dupes = st.checkbox("Remove duplicate rows", value=True)
        opt_trim = st.checkbox("Trim extra spaces in text", value=True)
        opt_dates = st.checkbox("Automatically format date columns", value=True)
    with opt2:
        opt_num = st.selectbox(
            "Fill missing numbers with",
            options=["median", "mean", "zero", "none"],
            index=0,
        )
        opt_cat = st.selectbox(
            "Fill missing text values with",
            options=["mode", "unknown", "none"],
            index=0,
        )

    btn_col1, btn_col2, _ = st.columns([1.2, 1.2, 2.6])
    with btn_col1:
        if st.button("Apply Cleaning Steps", type="primary"):
            cleaned_df, log = clean_dataframe(
                df,
                drop_duplicates=opt_dupes,
                trim_whitespace=opt_trim,
                parse_dates=opt_dates,
                numeric_strategy=opt_num,
                categorical_strategy=opt_cat,
            )
            st.session_state["working_df"] = cleaned_df
            st.session_state["clean_log"] = log
            st.rerun()
    with btn_col2:
        if st.button("Reset to Original", type="secondary"):
            st.session_state["working_df"] = raw_df.copy()
            st.session_state["clean_log"] = ["Restored original uploaded dataset."]
            st.rerun()

    if st.session_state["clean_log"]:
        st.success("\n".join(f"• {item}" for item in st.session_state["clean_log"]))

    csv_bytes = st.session_state["working_df"].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Cleaned CSV",
        data=csv_bytes,
        file_name=f"cleaned_{Path(dataset_name).stem}.csv",
        mime="text/csv",
    )

# --- Tab 3: Auto Visuals ---
with tab_charts:
    st.subheader("Smart Visualizations")
    st.write("Automatically generate the most meaningful charts for your dataset.")
    max_charts = st.slider("Number of charts", min_value=2, max_value=6, value=4)

    if st.button("Generate Charts", type="primary"):
        if not api_key:
            st.error("Service key is not configured yet. Add `GEMINI_API_KEY` in App Settings → Secrets (or `.env` locally).")
        else:
            with st.spinner("Creating your charts..."):
                try:
                    specs = suggest_charts(api_key, df, model=model, max_charts=max_charts)
                    st.session_state["chart_specs"] = specs
                except Exception as exc:
                    st.error(f"Could not generate charts: {exc}")

    specs = st.session_state.get("chart_specs", [])
    if specs:
        for i in range(0, len(specs), 2):
            cols = st.columns(2)
            for j, col in enumerate(cols):
                idx = i + j
                if idx >= len(specs):
                    break
                spec = specs[idx]
                with col:
                    fig = render_chart_from_spec(df, spec)
                    if fig is not None:
                        fig.update_layout(
                            paper_bgcolor="#FFFFFF",
                            plot_bgcolor="#F8FAFC",
                            font=dict(family="Inter, sans-serif", color="#0F172A"),
                            margin=dict(t=55, r=20, b=40, l=45),
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        if spec.get("reason"):
                            st.caption(spec["reason"])
                    else:
                        st.warning(f"Skipped chart '{spec.get('title')}' due to incompatible columns.")
    else:
        st.info("Click **Generate Charts** to automatically visualize key patterns in your data.")

# --- Tab 4: AI Report ---
with tab_report:
    st.subheader("Executive Insights Report")
    business_context = st.text_area(
        "What would you like to focus on? (optional)",
        placeholder="e.g., Highlight top-performing categories, sales dips, and quick wins for next quarter.",
        height=85,
    )

    if st.button("Generate Executive Report", type="primary"):
        if not api_key:
            st.error("Service key is not configured yet. Add `GEMINI_API_KEY` in App Settings → Secrets (or `.env` locally).")
        else:
            with st.spinner("Preparing your report..."):
                try:
                    report = generate_executive_report(
                        api_key, df, model=model, business_context=business_context
                    )
                    st.session_state["report_md"] = report
                except Exception as exc:
                    st.error(f"Could not generate report: {exc}")

    if st.session_state.get("report_md"):
        st.markdown(st.session_state["report_md"])
        st.download_button(
            label="⬇️ Download Report (.md)",
            data=st.session_state["report_md"].encode("utf-8"),
            file_name=f"{Path(dataset_name).stem}_insights_report.md",
            mime="text/markdown",
        )

# --- Tab 5: Know More About Your Data ---
with tab_chat:
    st.subheader("Know More About Your Data")
    st.write("Ask any question in plain English and get instant answers, tables, and charts.")

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("fig") is not None:
                st.plotly_chart(msg["fig"], use_container_width=True)
            if msg.get("result_df") is not None:
                st.dataframe(msg["result_df"], use_container_width=True)
            if msg.get("code"):
                with st.expander("See how this was calculated"):
                    st.code(msg["code"], language="python")

    user_q = st.chat_input("Ask a question (e.g., Which region generated the highest revenue?)")
    if user_q:
        st.session_state["chat_history"].append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        if not api_key:
            err_msg = "Service key is not configured yet. Add `GEMINI_API_KEY` in App Settings → Secrets (or `.env` locally)."
            st.session_state["chat_history"].append({"role": "assistant", "content": err_msg})
            with st.chat_message("assistant"):
                st.error(err_msg)
        else:
            with st.chat_message("assistant"):
                with st.spinner("Finding your answer..."):
                    resp = answer_question(api_key, df, user_q, model=model)
                st.markdown(resp["answer"])
                result_df = None
                if isinstance(resp["result"], pd.DataFrame):
                    result_df = resp["result"]
                    st.dataframe(result_df, use_container_width=True)
                elif isinstance(resp["result"], pd.Series):
                    result_df = resp["result"].to_frame()
                    st.dataframe(result_df, use_container_width=True)
                if resp["fig"] is not None:
                    resp["fig"].update_layout(
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#F8FAFC",
                        font=dict(family="Inter, sans-serif", color="#0F172A"),
                    )
                    st.plotly_chart(resp["fig"], use_container_width=True)
                with st.expander("See how this was calculated"):
                    st.code(resp["code"], language="python")

                st.session_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": resp["answer"],
                        "result_df": result_df,
                        "fig": resp["fig"],
                        "code": resp["code"],
                    }
                )