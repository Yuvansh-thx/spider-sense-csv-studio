import html
import os

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from utils import build_llm, query_agent

load_dotenv()

LOCAL_MODELS = ["qwen2.5:1.5b", "llama3.2:1b"]
SPIDER_RED = "#C8102E"
SPIDER_NAVY = "#0F2C56"
CLOUD_PRESETS = {
    "Groq (Free tier available)": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.1-8b-instant",
        "suggested_models": ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "suggested_models": ["gpt-4o-mini", "gpt-4o"],
    },
    "Google Gemini (OpenAI endpoint)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.0-flash",
        "suggested_models": ["gemini-2.0-flash", "gemini-2.5-flash"],
    },
    "Custom OpenAI-Compatible": {
        "base_url": "",
        "default_model": "",
        "suggested_models": [],
    },
}

WEB_BG_SVG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='220' height='220' viewBox='0 0 220 220'%3E"
    "%3Cg fill='none' stroke='%230F2C56' stroke-opacity='0.06' stroke-width='1'%3E"
    "%3Cpath d='M0 0 L220 220 M220 0 L0 220 M110 0 L110 220 M0 110 L220 110'/%3E"
    "%3Ccircle cx='110' cy='110' r='28'/%3E"
    "%3Ccircle cx='110' cy='110' r='58'/%3E"
    "%3Ccircle cx='110' cy='110' r='92'/%3E"
    "%3C/g%3E%3C/svg%3E"
)

SPIDEY_BADGE_SVG = """
<svg width="74" height="74" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="suitGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#E01A34"/>
      <stop offset="100%" stop-color="#9E0B1E"/>
    </linearGradient>
  </defs>
  <rect x="4" y="4" width="92" height="92" rx="26" fill="url(#suitGrad)" stroke="#0F2C56" stroke-width="3"/>
  <g stroke="#2B0409" stroke-opacity="0.45" stroke-width="1.3" fill="none">
    <path d="M50 8 L50 92 M8 50 L92 50 M18 18 L82 82 M82 18 L18 82"/>
    <circle cx="50" cy="50" r="18"/>
    <circle cx="50" cy="50" r="33"/>
  </g>
  <path d="M22 40 C28 34, 42 42, 44 54 C33 58, 22 52, 22 40 Z" fill="#FFFFFF" stroke="#111827" stroke-width="3"/>
  <path d="M78 40 C72 34, 58 42, 56 54 C67 58, 78 52, 78 40 Z" fill="#FFFFFF" stroke="#111827" stroke-width="3"/>
</svg>
"""


def get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables first, then Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key)
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return default


@st.cache_data(ttl=120, show_spinner=False)
def fetch_cloud_models(api_key: str, base_url: str) -> list[str]:
    """Query the OpenAI-compatible /models endpoint for accessible models."""
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    return sorted(m.id for m in client.models.list().data if getattr(m, "id", None))


def build_sample_prompts(df: pd.DataFrame) -> list[str]:
    """Generate dynamic starter questions based on the loaded DataFrame columns."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()

    prompts = ["How many rows and columns are in this dataset?"]
    if numeric_cols:
        num = numeric_cols[-1]
        prompts.append(f"What is the average, minimum, and maximum {num}?")
        prompts.append(f"Show the top 5 rows with the highest {num}.")
    if categorical_cols and numeric_cols:
        cat = categorical_cols[0]
        num = numeric_cols[-1]
        prompts.append(f"Which {cat} has the highest average {num}?")
    elif categorical_cols:
        cat = categorical_cols[0]
        prompts.append(f"What are the top 5 most frequent values in {cat}?")
    return prompts[:4]


def render_profile_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build a compact column summary DataFrame for the Data Profile tab."""
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Type": [str(t) for t in df.dtypes],
            "Non-Null": [int(df[c].notna().sum()) for c in df.columns],
            "Missing": [int(df[c].isna().sum()) for c in df.columns],
            "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )


def render_spidey_card(label: str, value: str, subtitle: str, variant: str) -> str:
    """Return HTML for a tactile Spider-Man squircle KPI widget."""
    return (
        f'<div class="spidey-kpi spidey-kpi-{variant}">'
        f'<div class="spidey-kpi-label">{html.escape(label)}</div>'
        f'<div class="spidey-kpi-value">{html.escape(value)}</div>'
        f'<div class="spidey-kpi-sub">{html.escape(subtitle)}</div>'
        "</div>"
    )


st.set_page_config(page_title="Spider-Sense CSV Studio", page_icon="🕸️", layout="wide")

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');

    .stApp {{
        background: radial-gradient(circle at top right, #F7F8FA 0%, #E6E9EF 55%, #DDE1E8 100%);
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #161B26;
    }}
    .block-container {{
        padding-top: 1.3rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }}
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #F4F5F8 0%, #E7EBF1 100%);
        border-right: 2px solid rgba(15, 44, 86, 0.14);
    }}

    /* Tactile Hero Squircle Banner */
    .spidey-hero {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.25rem;
        background-color: #FAFAFC;
        background-image: url("{WEB_BG_SVG}");
        border: 1.5px solid rgba(15, 44, 86, 0.16);
        border-bottom: 5px solid {SPIDER_RED};
        border-radius: 28px;
        padding: 1.35rem 1.75rem;
        box-shadow: 0 14px 32px rgba(15, 44, 86, 0.10), inset 0 1px 0 #FFFFFF;
        margin-bottom: 1.2rem;
    }}
    .spidey-eyebrow {{
        display: inline-block;
        background: {SPIDER_NAVY};
        color: #FFFFFF;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }}
    .spidey-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.95rem;
        font-weight: 700;
        color: #121826;
        margin: 0;
        line-height: 1.15;
    }}
    .spidey-title span {{
        color: {SPIDER_RED};
    }}
    .spidey-subtitle {{
        color: #4B5565;
        font-size: 0.95rem;
        margin: 0.35rem 0 0 0;
    }}

    /* Control-Center Style Squircle KPI Cards */
    .spidey-kpi {{
        border-radius: 26px;
        padding: 1.05rem 1.2rem;
        min-height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 12px 24px rgba(15, 44, 86, 0.11), inset 0 1px 0 rgba(255,255,255,0.35);
        transition: transform 0.16s ease, box-shadow 0.16s ease;
    }}
    .spidey-kpi:hover {{
        transform: translateY(-2px);
        box-shadow: 0 16px 28px rgba(15, 44, 86, 0.16);
    }}
    .spidey-kpi-light {{
        background-color: #FAFAFC;
        background-image: url("{WEB_BG_SVG}");
        border: 1.5px solid rgba(15, 44, 86, 0.15);
        border-bottom: 4px solid {SPIDER_NAVY};
        color: #161B26;
    }}
    .spidey-kpi-red {{
        background: linear-gradient(145deg, #D91C36 0%, #AC0C22 100%);
        border: 1.5px solid #8F091B;
        border-bottom: 4px solid #6F0614;
        color: #FFFFFF;
    }}
    .spidey-kpi-navy {{
        background: linear-gradient(145deg, #163B70 0%, #0B2142 100%);
        border: 1.5px solid #091B36;
        border-bottom: 4px solid #051022;
        color: #FFFFFF;
    }}
    .spidey-kpi-label {{
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        opacity: 0.85;
    }}
    .spidey-kpi-value {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.45rem;
        font-weight: 700;
        line-height: 1.2;
        word-break: break-word;
        margin: 0.25rem 0;
    }}
    .spidey-kpi-sub {{
        font-size: 0.78rem;
        opacity: 0.82;
    }}

    /* Capsule Tabs */
    div[data-baseweb="tab-list"] {{
        gap: 0.6rem;
        background: #F4F5F8;
        padding: 0.45rem;
        border-radius: 999px;
        border: 1.5px solid rgba(15, 44, 86, 0.14);
        box-shadow: inset 0 2px 5px rgba(15, 44, 86, 0.06);
        width: fit-content;
        margin-top: 1rem;
        margin-bottom: 0.75rem;
    }}
    button[data-baseweb="tab"] {{
        border-radius: 999px !important;
        padding: 0.45rem 1.15rem !important;
        font-weight: 700 !important;
        color: {SPIDER_NAVY} !important;
        border: none !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        background: linear-gradient(145deg, #D91C36 0%, #B30E24 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 5px 12px rgba(200, 16, 46, 0.30) !important;
    }}
    div[data-baseweb="tab-highlight"] {{
        display: none !important;
    }}

    /* Tactile Pill Buttons */
    .stButton > button, .stFormSubmitButton > button {{
        border-radius: 999px !important;
        font-weight: 600 !important;
        border: 1.5px solid rgba(15, 44, 86, 0.20) !important;
        background-color: #FFFFFF !important;
        color: #161B26 !important;
        box-shadow: 0 4px 10px rgba(15, 44, 86, 0.08) !important;
        transition: all 0.15s ease !important;
    }}
    .stButton > button:hover, .stFormSubmitButton > button:hover {{
        border-color: {SPIDER_RED} !important;
        color: {SPIDER_RED} !important;
        transform: translateY(-1px);
    }}
    .stFormSubmitButton > button[kind="primaryFormSubmit"] {{
        background: linear-gradient(145deg, #D91C36 0%, #AE0D23 100%) !important;
        color: #FFFFFF !important;
        border: 1.5px solid #8A091B !important;
        box-shadow: 0 6px 14px rgba(200, 16, 46, 0.28) !important;
    }}
    .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover {{
        color: #FFFFFF !important;
        filter: brightness(1.06);
    }}

    /* Tactile Answer Cards & Forms */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: #FAFAFC !important;
        border-radius: 24px !important;
        border: 1.5px solid rgba(15, 44, 86, 0.15) !important;
        box-shadow: 0 10px 24px rgba(15, 44, 86, 0.08) !important;
    }}
    div[data-testid="stForm"] {{
        background-color: #FAFAFC;
        border: 1.5px solid rgba(15, 44, 86, 0.15);
        border-radius: 24px;
        padding: 1rem 1.15rem;
        box-shadow: 0 8px 20px rgba(15, 44, 86, 0.07);
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="spidey-hero">
      <div>
        <div class="spidey-eyebrow">🕸️ Friendly Neighborhood Data Lab</div>
        <h1 class="spidey-title">Spider-Sense <span>CSV Studio</span></h1>
        <p class="spidey-subtitle">
          Tactile dataset control center — explore tables, spin up crimson/navy charts, and ask the LangChain Pandas Agent anything.
        </p>
      </div>
      <div>{SPIDEY_BADGE_SVG}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "csv_qa_history" not in st.session_state:
    st.session_state.csv_qa_history = []
if "active_dataset_name" not in st.session_state:
    st.session_state.active_dataset_name = ""

default_provider = get_setting("LLM_PROVIDER", "Ollama (Local / Remote)")
provider_options = ["Ollama (Local / Remote)", "Cloud API (OpenAI-Compatible)"]
provider_index = (
    provider_options.index(default_provider)
    if default_provider in provider_options
    else 0
)

with st.sidebar:
    st.markdown("### 🕸️ Suit Controls")
    provider = st.radio("Provider", provider_options, index=provider_index)
    api_key = ""
    if provider == "Ollama (Local / Remote)":
        default_model = get_setting("OLLAMA_MODEL", "qwen2.5:1.5b")
        idx = LOCAL_MODELS.index(default_model) if default_model in LOCAL_MODELS else 0
        selected_model = st.selectbox("Ollama Model", LOCAL_MODELS, index=idx)
        custom_model = st.text_input("Or custom Ollama model", value="")
        model_name = custom_model.strip() or selected_model
        base_url = st.text_input(
            "Ollama Base URL",
            value=get_setting("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    else:
        preset_name = st.selectbox("Cloud Provider Preset", list(CLOUD_PRESETS.keys()))
        preset = CLOUD_PRESETS[preset_name]
        base_url = st.text_input(
            "API Base URL",
            value=get_setting("OPENAI_BASE_URL", "") or preset["base_url"],
            key=f"base_url_{preset_name}",
        )
        api_key = st.text_input(
            "API Key",
            value=get_setting("OPENAI_API_KEY", ""),
            type="password",
        )
        available_models = list(preset["suggested_models"])
        if api_key.strip():
            try:
                live = fetch_cloud_models(api_key.strip(), base_url.strip())
                if live:
                    available_models = live
            except Exception:
                pass
        default_cloud = get_setting("CLOUD_MODEL", "") or preset["default_model"]
        if available_models:
            idx = available_models.index(default_cloud) if default_cloud in available_models else 0
            selected_cloud = st.selectbox("Model", available_models, index=idx, key=f"sel_{preset_name}")
            custom_cloud = st.text_input("Or custom model ID", value="", key=f"cust_{preset_name}")
            model_name = custom_cloud.strip() or selected_cloud
        else:
            model_name = st.text_input("Model Name", value=default_cloud, key=f"mod_{preset_name}")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)

    st.divider()
    st.markdown("### 📂 Data Source")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    use_sample = st.checkbox(
        "Use sample dataset (employees.csv)",
        value=uploaded_file is None,
    )

df = None
dataset_name = ""
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    dataset_name = uploaded_file.name
elif use_sample and os.path.exists("employees.csv"):
    df = pd.read_csv("employees.csv")
    dataset_name = "employees.csv"

if dataset_name and dataset_name != st.session_state.active_dataset_name:
    st.session_state.active_dataset_name = dataset_name
    st.session_state.csv_qa_history = []

if df is None:
    st.info("Upload a CSV file or enable the sample dataset in the sidebar to begin.")
    st.stop()

numeric_cols = df.select_dtypes(include="number").columns.tolist()
missing_total = int(df.isna().sum().sum())

k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    render_spidey_card("Active File", dataset_name, "Loaded into Pandas", "light"),
    unsafe_allow_html=True,
)
k2.markdown(
    render_spidey_card("Total Rows", f"{df.shape[0]:,}", "Records ready", "red"),
    unsafe_allow_html=True,
)
k3.markdown(
    render_spidey_card(
        "Columns", f"{df.shape[1]:,}", f"{len(numeric_cols)} numeric fields", "navy"
    ),
    unsafe_allow_html=True,
)
k4.markdown(
    render_spidey_card(
        "Missing Cells",
        f"{missing_total:,}",
        "Clean data" if missing_total == 0 else "Nulls detected",
        "light",
    ),
    unsafe_allow_html=True,
)

tab_ai, tab_explore, tab_profile = st.tabs(
    ["🕸️ Ask AI Analyst", "📊 Visual Explorer", "🧾 Data Profile"]
)

with tab_ai:
    st.markdown("**Quick Web-Slinger Prompts (click to run):**")
    starter_prompts = build_sample_prompts(df)
    prompt_cols = st.columns(len(starter_prompts))
    selected_chip = None
    for idx, prompt_text in enumerate(starter_prompts):
        if prompt_cols[idx].button(prompt_text, key=f"chip_{idx}", use_container_width=True):
            selected_chip = prompt_text

    with st.form("csv_query_form", clear_on_submit=True):
        query_input = st.text_input(
            "Ask a question about your CSV:",
            placeholder="e.g., What is the average SALARY by DEPARTMENT_ID?",
        )
        col_btn, col_clear = st.columns([4, 1])
        submit = col_btn.form_submit_button(
            "🕸️ Analyze CSV", type="primary", use_container_width=True
        )
        clear_clicked = col_clear.form_submit_button("Clear", use_container_width=True)

    if clear_clicked:
        st.session_state.csv_qa_history = []
        st.rerun()

    active_query = selected_chip or (query_input.strip() if submit else "")
    if active_query:
        if provider != "Ollama (Local / Remote)" and not api_key.strip():
            st.warning("Please enter an API key in the sidebar or Secrets.")
        else:
            try:
                llm = build_llm(
                    provider=provider,
                    model_name=model_name.strip(),
                    temperature=temperature,
                    base_url=base_url.strip(),
                    api_key=api_key.strip(),
                )
                with st.spinner(f"Running Spider-Sense analysis with {model_name}..."):
                    result = query_agent(df, active_query, llm)

                st.session_state.csv_qa_history.insert(
                    0,
                    {
                        "question": active_query,
                        "answer": str(result.get("output", result)),
                        "steps": [
                            (str(a.tool), str(a.tool_input), str(obs))
                            for a, obs in result.get("intermediate_steps", [])
                        ],
                    },
                )
            except Exception as exc:
                st.error(f"Analysis failed ({model_name}): {exc}")

    if st.session_state.csv_qa_history:
        for idx, item in enumerate(st.session_state.csv_qa_history):
            with st.container(border=True):
                st.markdown(f"**Q:** {item['question']}")
                st.markdown(item["answer"])
                if item["steps"]:
                    with st.expander("Executed Python / Pandas Steps", expanded=(idx == 0)):
                        for step_num, (tool_name, tool_input, obs) in enumerate(item["steps"], start=1):
                            st.caption(f"Step {step_num} • `{tool_name}`")
                            st.code(tool_input, language="python")
                            st.text(f"Output: {obs}")
    else:
        st.info("Pick a quick prompt pill above or type your own question to analyze the CSV.")

with tab_explore:
    search_term = st.text_input("Filter rows (search across all columns)", placeholder="Type to filter...")
    filtered_df = df
    if search_term.strip():
        mask = df.astype(str).apply(
            lambda col: col.str.contains(search_term.strip(), case=False, na=False)
        ).any(axis=1)
        filtered_df = df[mask]

    st.caption(f"Showing {len(filtered_df):,} of {len(df):,} rows")
    st.dataframe(filtered_df, use_container_width=True, height=320)

    if len(df.columns) >= 1:
        st.divider()
        st.subheader("Quick Interactive Chart")
        ch1, ch2, ch3, ch4 = st.columns(4)
        chart_type = ch1.selectbox("Chart Type", ["Bar", "Line", "Scatter", "Histogram"])
        x_col = ch2.selectbox("X Axis", df.columns.tolist(), index=0)

        if chart_type == "Histogram":
            hist_col = ch3.selectbox("Numeric Column", numeric_cols or df.columns.tolist())
            chart = (
                alt.Chart(filtered_df)
                .mark_bar(color=SPIDER_RED, cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X(hist_col, bin=alt.Bin(maxbins=20)),
                    y="count()",
                    tooltip=[hist_col, "count()"],
                )
                .properties(background="#FAFAFC")
                .interactive()
            )
            st.altair_chart(chart, use_container_width=True)
        elif numeric_cols:
            y_col = ch3.selectbox("Y Axis", numeric_cols, index=len(numeric_cols) - 1)
            agg_mode = ch4.selectbox("Aggregation", ["Mean", "Sum", "Count", "Raw"])

            if chart_type == "Scatter":
                chart = (
                    alt.Chart(filtered_df)
                    .mark_circle(size=85, color=SPIDER_NAVY, opacity=0.82)
                    .encode(
                        x=x_col,
                        y=y_col,
                        tooltip=df.columns.tolist()[:6],
                    )
                    .properties(background="#FAFAFC")
                    .interactive()
                )
                st.altair_chart(chart, use_container_width=True)
            else:
                plot_df = filtered_df.copy()
                if agg_mode != "Raw":
                    agg_fn = {"Mean": "mean", "Sum": "sum", "Count": "count"}[agg_mode]
                    plot_df = plot_df.groupby(x_col, as_index=False)[y_col].agg(agg_fn)

                if chart_type == "Bar":
                    mark_chart = alt.Chart(plot_df).mark_bar(
                        color=SPIDER_RED,
                        cornerRadiusTopLeft=6,
                        cornerRadiusTopRight=6,
                    )
                else:
                    mark_chart = alt.Chart(plot_df).mark_line(
                        color=SPIDER_NAVY,
                        strokeWidth=3,
                        point=alt.OverlayMarkDef(color=SPIDER_RED, size=70),
                    )
                chart = (
                    mark_chart.encode(
                        x=alt.X(x_col, sort="-y" if chart_type == "Bar" else None),
                        y=y_col,
                        tooltip=[x_col, y_col],
                    )
                    .properties(background="#FAFAFC")
                    .interactive()
                )
                st.altair_chart(chart, use_container_width=True)
        else:
            st.info("No numeric columns detected for Y-axis charts; switch Chart Type to Histogram.")

with tab_profile:
    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.subheader("Column Schema & Missing Values")
        st.dataframe(render_profile_table(df), use_container_width=True, hide_index=True)
    with col_right:
        st.subheader("Summary Statistics")
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)
