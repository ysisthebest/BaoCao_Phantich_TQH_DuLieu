"""
Dashboard PT05: Phân tích và Dự báo Nhu cầu Xe đạp Công cộng
Giao diện phong cách Adminator (hỗ trợ hoàn chỉnh cả Dark Mode & Light Mode).
Cách chạy: streamlit run app.py
"""

from __future__ import annotations

import base64
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.apriori_scratch import (
    apriori_from_scratch,
    build_transactions,
    generate_rules_from_scratch,
)

ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "outputs" / "reports"
MODELS_DIR = ROOT / "outputs" / "models"

st.set_page_config(
    page_title="Thuê Xe Đạp TVT (Nhóm 2)",
    page_icon=str(ROOT / "src" / "assets" / "logo.png") if (ROOT / "src" / "assets" / "logo.png").exists() else "🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_logo_b64() -> str | None:
    logo_path = ROOT / "src" / "assets" / "logo.png"
    if not logo_path.exists():
        return None
    return base64.b64encode(logo_path.read_bytes()).decode("ascii")


def _clean_html(html_str: str) -> str:
    """Loại bỏ khoảng trắng đầu dòng để Streamlit Markdown không bao giờ hiểu nhầm HTML là code block."""
    return "\n".join(line.strip() for line in html_str.splitlines() if line.strip())


# =============================================================================
# DATA & MODEL LOADERS
# =============================================================================
@st.cache_data
def load_data():
    df = pd.read_csv(PROCESSED_DIR / "hour_clean.csv", parse_dates=["datetime"])
    daily_clust = pd.read_csv(PROCESSED_DIR / "daily_profiles_clustered.csv")
    ts_daily = pd.read_csv(PROCESSED_DIR / "daily_timeseries.csv", parse_dates=["dteday"])
    reg_res = pd.read_csv(REPORTS_DIR / "d4b_regression_results.csv")
    cls_res = pd.read_csv(REPORTS_DIR / "d4b_classification_results.csv")
    test_pred = pd.read_csv(REPORTS_DIR / "d4b_test_predictions.csv", parse_dates=["datetime"])
    fi_df = pd.read_csv(REPORTS_DIR / "d4b_feature_importance.csv")
    anomalies = pd.read_csv(REPORTS_DIR / "d4c_ts_anomalies.csv")

    with open(REPORTS_DIR / "d2_d3_health_report.json", encoding="utf-8") as f:
        health = json.load(f)
    with open(REPORTS_DIR / "d4a_verification.json", encoding="utf-8") as f:
        apriori_ver = json.load(f)
    with open(REPORTS_DIR / "d4b_modeling_summary.json", encoding="utf-8") as f:
        mod_sum = json.load(f)
    with open(REPORTS_DIR / "d4c_summary.json", encoding="utf-8") as f:
        d4c_sum = json.load(f)

    return (
        df,
        daily_clust,
        ts_daily,
        reg_res,
        cls_res,
        test_pred,
        fi_df,
        anomalies,
        health,
        apriori_ver,
        mod_sum,
        d4c_sum,
    )


@st.cache_resource
def load_models():
    with open(MODELS_DIR / "rf_casual.pkl", "rb") as f:
        rf_casual = pickle.load(f)
    with open(MODELS_DIR / "rf_registered.pkl", "rb") as f:
        rf_registered = pickle.load(f)
    return rf_casual, rf_registered


@st.cache_data
def get_transactions(_df: pd.DataFrame):
    return build_transactions(_df)


# =============================================================================
# ADMINATOR THEME TOKENS & FULL CSS (DARK + LIGHT)
# =============================================================================
def get_theme_tokens(is_dark: bool) -> dict:
    if is_dark:
        return {
            "is_dark": True,
            "bg": "#0b0f19",
            "sidebar_bg": "#0f1422",
            "card_bg": "#131929",
            "card_border": "#1f293d",
            "card_shadow": "0 4px 20px rgba(0,0,0,0.35)",
            "input_bg": "#161e31",
            "input_border": "#26324a",
            "hover_bg": "#1c263d",
            "text_primary": "#f8fafc",
            "text_secondary": "#94a3b8",
            "text_muted": "#64748b",
            "divider": "#1e293b",
            "track_bg": "#1e293b",
            "pill_bg": "#161e31",
            "pill_border": "#28354f",
            "pill_active_bg": "rgba(59,130,246,0.22)",
            "pill_active_text": "#60a5fa",
            "pill_active_border": "#3b82f6",
            "plotly_template": "plotly_dark",
            "grid_color": "rgba(148,163,184,0.12)",
            "glow_green": "radial-gradient(circle at 85% 15%, rgba(16,185,129,0.15), transparent 60%)",
            "glow_red": "radial-gradient(circle at 85% 15%, rgba(239,68,68,0.14), transparent 60%)",
            "glow_purple": "radial-gradient(circle at 85% 15%, rgba(139,92,246,0.15), transparent 60%)",
            "glow_blue": "radial-gradient(circle at 85% 15%, rgba(59,130,246,0.15), transparent 60%)",
        }
    return {
        "is_dark": False,
        "bg": "#f3f6fb",
        "sidebar_bg": "#ffffff",
        "card_bg": "#ffffff",
        "card_border": "#e5ebf4",
        "card_shadow": "0 4px 16px rgba(15,23,42,0.05)",
        "input_bg": "#f8fafc",
        "input_border": "#dce4f0",
        "hover_bg": "#eef4ff",
        "text_primary": "#0f172a",
        "text_secondary": "#475569",
        "text_muted": "#64748b",
        "divider": "#e2e8f0",
        "track_bg": "#e2e8f0",
        "pill_bg": "#f8fafc",
        "pill_border": "#dce4f0",
        "pill_active_bg": "#eff6ff",
        "pill_active_text": "#2563eb",
        "pill_active_border": "#3b82f6",
        "plotly_template": "plotly_white",
        "grid_color": "rgba(15,23,42,0.07)",
        "glow_green": "radial-gradient(circle at 85% 15%, rgba(16,185,129,0.12), transparent 60%)",
        "glow_red": "radial-gradient(circle at 85% 15%, rgba(239,68,68,0.10), transparent 60%)",
        "glow_purple": "radial-gradient(circle at 85% 15%, rgba(139,92,246,0.11), transparent 60%)",
        "glow_blue": "radial-gradient(circle at 85% 15%, rgba(59,130,246,0.11), transparent 60%)",
    }


def inject_adminator_css(t: dict) -> None:
    scheme = "dark" if t["is_dark"] else "light"
    opt_active_bg = "#1e3a6e" if t["is_dark"] else "#eff6ff"
    opt_active_txt = "#93c5fd" if t["is_dark"] else "#1d4ed8"
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {{
        color-scheme: {scheme} !important;
        --background-color: {t["bg"]} !important;
        --secondary-background-color: {t["card_bg"]} !important;
        --text-color: {t["text_primary"]} !important;
        --primary-color: #3b82f6 !important;
        --border-color: {t["card_border"]} !important;
    }}
    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 15.5px;
        color: {t["text_primary"]};
        background-color: {t["bg"]};
    }}
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background-color: {t["bg"]} !important;
        color: {t["text_primary"]} !important;
    }}
    header[data-testid="stHeader"] {{
        background-color: {t["bg"]} !important;
        color: {t["text_primary"]} !important;
    }}
    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] span,
    header[data-testid="stHeader"] svg,
    [data-testid="stToolbar"] button,
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarCollapseButton"] svg {{
        color: {t["text_secondary"]} !important;
        fill: {t["text_secondary"]} !important;
    }}
    .block-container {{
        padding-top: 3.4rem !important;
        padding-bottom: 2rem !important;
        max-width: 1440px !important;
    }}
    /* Sidebar container & inner wrapper */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div,
    [data-testid="stSidebarContent"] {{
        background-color: {t["sidebar_bg"]} !important;
    }}
    section[data-testid="stSidebar"] {{
        border-right: 1px solid {t["card_border"]} !important;
    }}
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div {{
        color: {t["text_primary"]};
    }}
    /* Main text elements */
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stCaption,
    label[data-testid="stWidgetLabel"] p {{
        color: {t["text_primary"]} !important;
    }}
    /* Sidebar Sleek Navigation Buttons (Adminator style - căn lề trái tuyệt đối + Material Icons) */
    section[data-testid="stSidebar"] .stButton > button {{
        width: 100% !important;
        display: flex !important;
        justify-content: flex-start !important;
        align-items: center !important;
        text-align: left !important;
        padding: 10px 14px !important;
        gap: 10px !important;
        border-radius: 10px !important;
        font-size: 0.96rem !important;
        font-weight: 500 !important;
        transition: all 0.16s ease !important;
        box-shadow: none !important;
    }}
    section[data-testid="stSidebar"] .stButton > button > div,
    section[data-testid="stSidebar"] .stButton > button [data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] .stButton > button p {{
        width: 100% !important;
        text-align: left !important;
        justify-content: flex-start !important;
        font-size: 0.96rem !important;
        margin: 0 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button [data-testid="stIconMaterial"] {{
        font-size: 1.24rem !important;
        margin-right: 4px !important;
        flex-shrink: 0 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
        background-color: transparent !important;
        color: {t["text_secondary"]} !important;
        border: 1px solid transparent !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
        background-color: {t["hover_bg"]} !important;
        color: {t["text_primary"]} !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background: linear-gradient(90deg, rgba(37,99,235,0.20), rgba(59,130,246,0.10)) !important;
        color: {t["pill_active_text"]} !important;
        border: 1px solid rgba(59,130,246,0.45) !important;
        font-weight: 700 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] p {{
        color: {t["pill_active_text"]} !important;
        font-weight: 700 !important;
    }}
    /* Pills & Segmented Control (Bắt trọn cả stButtonGroup lẫn BaseWeb button-group, nổi bật rõ nút đang chọn) */
    [data-testid="stButtonGroup"],
    [data-testid="stButtonGroup"] > div,
    [data-baseweb="button-group"] {{
        background-color: transparent !important;
    }}
    [data-testid="stButtonGroup"] button,
    [data-baseweb="button-group"] button {{
        background-color: {t["pill_bg"]} !important;
        color: {t["text_secondary"]} !important;
        border: 1px solid {t["pill_border"]} !important;
        border-radius: 9px !important;
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        padding: 6px 11px !important;
        transition: all 0.14s ease !important;
    }}
    [data-testid="stButtonGroup"] button p,
    [data-baseweb="button-group"] button p {{
        color: {t["text_secondary"]} !important;
    }}
    [data-testid="stButtonGroup"] button:hover,
    [data-baseweb="button-group"] button:hover {{
        border-color: #3b82f6 !important;
        color: {t["text_primary"]} !important;
    }}
    [data-testid="stButtonGroup"] button:hover p,
    [data-baseweb="button-group"] button:hover p {{
        color: {t["text_primary"]} !important;
    }}
    section[data-testid="stSidebar"] button[aria-pressed="true"],
    section[data-testid="stSidebar"] button[aria-checked="true"],
    section[data-testid="stSidebar"] button[kind="pillsActive"],
    section[data-testid="stSidebar"] button[kind="segmented_controlActive"],
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-pillsActive"],
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-segmented_controlActive"],
    [data-testid="stButtonGroup"] button[aria-pressed="true"],
    [data-testid="stButtonGroup"] button[aria-checked="true"],
    [data-baseweb="button-group"] button[aria-pressed="true"],
    [data-baseweb="button-group"] button[aria-checked="true"],
    button[kind="pillsActive"],
    button[kind="segmented_controlActive"],
    button[data-testid="stBaseButton-pillsActive"],
    button[data-testid="stBaseButton-segmented_controlActive"] {{
        background: #2563eb !important;
        background-color: #2563eb !important;
        color: #ffffff !important;
        border: 1px solid #3b82f6 !important;
        font-weight: 700 !important;
        box-shadow: 0 2px 10px rgba(37,99,235,0.38) !important;
    }}
    section[data-testid="stSidebar"] button[aria-pressed="true"] *,
    section[data-testid="stSidebar"] button[aria-checked="true"] *,
    button[kind="pillsActive"] *,
    button[kind="segmented_controlActive"] *,
    button[data-testid="stBaseButton-pillsActive"] *,
    button[data-testid="stBaseButton-segmented_controlActive"] * {{
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 700 !important;
    }}
    /* Toggle & Checkbox */
    [data-testid="stCheckbox"] label p,
    [data-testid="stCheckbox"] [data-testid="stIconMaterial"] {{
        color: {t["text_primary"]} !important;
    }}
    /* Sliders (đồng bộ 100% Dark & Light) */
    [data-testid="stSlider"] label p,
    [data-testid="stSliderTickBarMin"],
    [data-testid="stSliderTickBarMax"] {{
        color: {t["text_secondary"]} !important;
    }}
    [data-testid="stThumbValue"] {{
        color: {t["pill_active_text"]} !important;
        font-weight: 700 !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div {{
        background-color: {t["track_bg"]} !important;
    }}
    /* Native Selectbox / Dropdown / Popover (Đảm bảo độ tương phản cao tuyệt đối ở cả Sáng & Tối) */
    [data-testid="stSelectbox"] div[data-baseweb="select"],
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
    div[data-baseweb="select"],
    div[data-baseweb="select"] > div,
    div[data-baseweb="select"] > div > div {{
        background: {t["input_bg"]} !important;
        background-color: {t["input_bg"]} !important;
        color: {t["text_primary"]} !important;
    }}
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
        border: 1px solid {t["input_border"]} !important;
        border-radius: 10px !important;
        box-shadow: none !important;
        transition: border-color 0.15s ease !important;
    }}
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {{
        border-color: #3b82f6 !important;
    }}
    [data-testid="stSelectbox"] div[data-baseweb="select"] * {{
        color: {t["text_primary"]} !important;
        -webkit-text-fill-color: {t["text_primary"]} !important;
    }}
    [data-testid="stSelectbox"] div[data-baseweb="select"] input {{
        background: transparent !important;
        background-color: transparent !important;
    }}
    [data-testid="stSelectbox"] div[data-baseweb="select"] svg {{
        fill: {t["text_secondary"]} !important;
        color: {t["text_secondary"]} !important;
    }}
    /* Dropdown Popover Portal (phủ mọi lớp con của BaseWeb Layer & Virtual List) */
    body div[data-baseweb="popover"],
    body div[data-baseweb="popover"] > div,
    body div[data-baseweb="popover"] ul,
    body div[data-baseweb="popover"] div,
    body [data-testid="stSelectboxVirtualDropdown"],
    body [data-testid="stSelectboxVirtualDropdown"] div {{
        background-color: {t["card_bg"]} !important;
        color: {t["text_primary"]} !important;
    }}
    body div[data-baseweb="popover"] > div {{
        border: 1px solid {t["card_border"]} !important;
        border-radius: 12px !important;
        box-shadow: {t["card_shadow"]} !important;
        overflow: hidden !important;
    }}
    body div[data-baseweb="popover"] li[role="option"] {{
        background-color: {t["card_bg"]} !important;
        color: {t["text_primary"]} !important;
        padding: 9px 14px !important;
        font-size: 0.92rem !important;
    }}
    body div[data-baseweb="popover"] li[role="option"] * {{
        background-color: transparent !important;
        color: {t["text_primary"]} !important;
        -webkit-text-fill-color: {t["text_primary"]} !important;
    }}
    body div[data-baseweb="popover"] li[role="option"]:hover {{
        background-color: {t["hover_bg"]} !important;
    }}
    body div[data-baseweb="popover"] li[role="option"]:hover * {{
        background-color: transparent !important;
        color: {t["text_primary"]} !important;
        -webkit-text-fill-color: {t["text_primary"]} !important;
    }}
    body div[data-baseweb="popover"] li[role="option"][aria-selected="true"] {{
        background-color: {opt_active_bg} !important;
        font-weight: 700 !important;
    }}
    body div[data-baseweb="popover"] li[role="option"][aria-selected="true"] * {{
        background-color: transparent !important;
        color: {opt_active_txt} !important;
        -webkit-text-fill-color: {opt_active_txt} !important;
        font-weight: 700 !important;
    }}
    body div[data-baseweb="popover"] svg {{
        fill: {t["text_secondary"]} !important;
        color: {t["text_secondary"]} !important;
    }}
    div[data-testid="stExpander"],
    div[data-testid="stExpander"] details,
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpanderDetails"] {{
        background: {t["card_bg"]} !important;
        background-color: {t["card_bg"]} !important;
        border-color: {t["card_border"]} !important;
        border-radius: 12px !important;
    }}
    div[data-testid="stExpander"] summary:hover {{
        background: {t["hover_bg"]} !important;
        background-color: {t["hover_bg"]} !important;
    }}
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] summary p,
    div[data-testid="stExpander"] summary svg {{
        color: {t["text_primary"]} !important;
        fill: {t["text_primary"]} !important;
    }}
    div[data-testid="stAlert"],
    div[data-testid="stAlert"] > div,
    div[role="alert"] {{
        background-color: {t["card_bg"]} !important;
        border: 1px solid {t["card_border"]} !important;
        color: {t["text_primary"]} !important;
        border-radius: 12px !important;
    }}
    div[role="alert"] p,
    div[role="alert"] strong,
    div[role="alert"] span {{
        color: {t["text_primary"]} !important;
    }}
    div[data-testid="stJson"] {{
        background-color: {t["card_bg"]} !important;
        border: 1px solid {t["card_border"]} !important;
        border-radius: 12px !important;
        padding: 12px !important;
    }}
    /* Reset Filter Button */
    button[data-testid="stBaseButton-secondary"] {{
        background-color: {t["input_bg"]} !important;
        color: {t["text_primary"]} !important;
        border: 1px solid {t["input_border"]} !important;
        border-radius: 9px !important;
        font-weight: 600 !important;
    }}
    button[data-testid="stBaseButton-secondary"]:hover {{
        border-color: #3b82f6 !important;
        color: #3b82f6 !important;
    }}
    /* Breadcrumb & Topbar */
    .adm-topbar {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 2px 18px 2px;
        border-bottom: 1px solid {t["divider"]};
        margin-bottom: 22px;
    }}
    .adm-breadcrumb {{
        font-size: 1.05rem;
        color: {t["text_muted"]};
        font-weight: 500;
    }}
    .adm-breadcrumb b {{
        color: {t["text_primary"]};
        font-weight: 700;
    }}
    .adm-badge-top {{
        background: {t["pill_active_bg"]};
        color: {t["pill_active_text"]};
        border: 1px solid {t["pill_active_border"]};
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.88rem;
        font-weight: 600;
    }}
    /* Filter Bar Box */
    .adm-filter-box {{
        background-color: {t["input_bg"]};
        border: 1px solid {t["card_border"]};
        border-radius: 12px;
        padding: 12px 12px 6px 12px;
        margin-top: 8px;
    }}
    /* KPI Card */
    .adm-kpi {{
        background-color: {t["card_bg"]};
        border: 1px solid {t["card_border"]};
        border-radius: 16px;
        padding: 20px 22px;
        box-shadow: {t["card_shadow"]};
        margin-bottom: 18px;
    }}
    .adm-kpi-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 14px;
    }}
    .adm-kpi-label {{
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 0.96rem;
        font-weight: 600;
        color: {t["text_secondary"]};
    }}
    .adm-icon-box {{
        width: 36px;
        height: 36px;
        border-radius: 10px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
    }}
    .adm-pill {{
        font-size: 0.80rem;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 999px;
    }}
    .adm-kpi-val {{
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: {t["text_primary"]};
        line-height: 1.12;
        margin-bottom: 12px;
    }}
    .adm-kpi-unit {{
        font-size: 1.18rem;
        font-weight: 600;
        color: {t["text_muted"]};
        margin-left: 4px;
    }}
    .adm-kpi-sub {{
        font-size: 0.88rem;
        color: {t["text_muted"]};
        border-top: 1px dashed {t["divider"]};
        padding-top: 11px;
        line-height: 1.4;
    }}
    .adm-kpi-sub b {{
        color: {t["text_secondary"]};
    }}
    /* Generic Panel Card */
    .adm-card {{
        background-color: {t["card_bg"]};
        border: 1px solid {t["card_border"]};
        border-radius: 16px;
        padding: 22px 24px;
        box-shadow: {t["card_shadow"]};
        margin-bottom: 20px;
    }}
    .adm-card-eyebrow {{
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {t["text_muted"]};
        margin-bottom: 4px;
    }}
    .adm-card-title {{
        font-size: 1.18rem;
        font-weight: 700;
        color: {t["text_primary"]};
        margin-bottom: 18px;
        line-height: 1.35;
    }}
    /* Progress Bars Row */
    .adm-prog-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 22px;
        padding-bottom: 22px;
        border-bottom: 1px solid {t["divider"]};
    }}
    .adm-prog-name {{
        font-size: 0.92rem;
        color: {t["text_secondary"]};
        font-weight: 600;
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        gap: 7px;
    }}
    .adm-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
    }}
    .adm-prog-num {{
        font-size: 1.68rem;
        font-weight: 800;
        color: {t["text_primary"]};
        margin-bottom: 9px;
    }}
    .adm-prog-pct {{
        font-size: 0.90rem;
        font-weight: 600;
        color: {t["text_muted"]};
        margin-left: 7px;
    }}
    .adm-track {{
        width: 100%;
        height: 7px;
        background: {t["track_bg"]};
        border-radius: 99px;
        overflow: hidden;
    }}
    .adm-fill {{
        height: 100%;
        border-radius: 99px;
    }}
    /* Circular Rings Row */
    .adm-rings-grid {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 18px;
        padding-top: 22px;
    }}
    .adm-ring-item {{
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 16px;
    }}
    .adm-ring-title {{
        font-size: 1.0rem;
        font-weight: 700;
        color: {t["text_primary"]};
    }}
    .adm-ring-sub {{
        font-size: 0.86rem;
        color: {t["text_muted"]};
        margin-top: 2px;
    }}
    /* Action Checklist Card */
    .adm-todo-item {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 13px 0;
        border-bottom: 1px solid {t["divider"]};
        gap: 14px;
    }}
    .adm-todo-item:last-child {{
        border-bottom: none;
    }}
    .adm-todo-text {{
        font-size: 0.96rem;
        font-weight: 600;
        color: {t["text_primary"]};
        line-height: 1.38;
    }}
    .adm-todo-sub {{
        font-size: 0.85rem;
        color: {t["text_muted"]};
        margin-top: 3px;
    }}
    .adm-tag {{
        font-size: 0.76rem;
        font-weight: 700;
        padding: 5px 10px;
        border-radius: 7px;
        white-space: nowrap;
        letter-spacing: 0.04em;
    }}
    /* Sidebar Brand */
    .adm-brand {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 4px 4px 16px 4px;
        border-bottom: 1px solid {t["divider"]};
        margin-bottom: 14px;
    }}
    .adm-brand-logo {{
        width: 40px;
        height: 40px;
        border-radius: 11px;
        background: linear-gradient(135deg, #2563eb, #4f46e5);
        color: #ffffff !important;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1.18rem;
        box-shadow: 0 4px 12px rgba(37,99,235,0.35);
    }}
    .adm-sec-hdr {{
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {t["text_muted"]} !important;
        margin: 16px 0 8px 2px;
    }}
    /* Clean DataFrame styling */
    .adm-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.94rem;
    }}
    .adm-table th {{
        text-align: left;
        padding: 12px 14px;
        color: {t["text_muted"]};
        font-weight: 700;
        font-size: 0.84rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        border-bottom: 1px solid {t["divider"]};
    }}
    .adm-table td {{
        padding: 12px 14px;
        color: {t["text_primary"]};
        border-bottom: 1px solid {t["divider"]};
    }}
    .adm-table tr:last-child td {{
        border-bottom: none;
    }}
    @media (max-width: 900px) {{
        .adm-prog-grid {{ grid-template-columns: repeat(2, 1fr); }}
        .adm-rings-grid {{ grid-template-columns: 1fr; }}
    }}
    </style>
    """
    st.markdown(_clean_html(css), unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    unit: str,
    pill_text: str,
    pill_color: str,
    pill_bg: str,
    icon: str,
    icon_bg: str,
    sub_html: str,
    glow: str,
) -> str:
    return _clean_html(
        f"""
        <div class="adm-kpi" style="background-image: {glow};">
        <div class="adm-kpi-top">
        <div class="adm-kpi-label">
        <span class="adm-icon-box" style="background:{icon_bg};">{icon}</span>
        <span>{label}</span>
        </div>
        <span class="adm-pill" style="color:{pill_color}; background:{pill_bg};">{pill_text}</span>
        </div>
        <div class="adm-kpi-val">{value}<span class="adm-kpi-unit">{unit}</span></div>
        <div class="adm-kpi-sub">{sub_html}</div>
        </div>
        """
    )


def render_svg_ring(pct: float, color: str, track: str, text_color: str) -> str:
    r = 30
    circ = 2 * np.pi * r
    offset = circ * (1 - min(max(pct, 0.0), 100.0) / 100.0)
    return (
        f'<svg width="76" height="76" viewBox="0 0 76 76" style="flex-shrink:0;">'
        f'<circle cx="38" cy="38" r="{r}" fill="none" stroke="{track}" stroke-width="6.5"/>'
        f'<circle cx="38" cy="38" r="{r}" fill="none" stroke="{color}" stroke-width="6.5" '
        f'stroke-dasharray="{circ:.1f}" stroke-dashoffset="{offset:.1f}" '
        f'stroke-linecap="round" transform="rotate(-90 38 38)"/>'
        f'<text x="38" y="43" text-anchor="middle" fill="{text_color}" '
        f'font-size="14.5" font-weight="800" font-family="Inter, sans-serif">{pct:.0f}%</text>'
        f'</svg>'
    )


def render_html_table(df_in: pd.DataFrame) -> str:
    """Render bảng HTML đồng bộ 100% với Dark/Light Mode (không bị lệch nền như dataframe mặc định)."""
    headers = "".join(f"<th>{col}</th>" for col in df_in.columns)
    rows_html = ""
    for _, row in df_in.iterrows():
        cells = "".join(f"<td>{val}</td>" for val in row.values)
        rows_html += f"<tr>{cells}</tr>"
    return _clean_html(
        f'<div class="adm-card" style="padding:12px 16px; overflow-x:auto;">'
        f'<table class="adm-table"><thead><tr>{headers}</tr></thead><tbody>{rows_html}</tbody></table>'
        f'</div>'
    )


def style_plotly(fig: go.Figure, t: dict, height: int = 390) -> go.Figure:
    fig.update_layout(
        template=t["plotly_template"],
        height=height + 45,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=t["text_primary"], size=14),
        title=dict(font=dict(color=t["text_primary"], size=16.5)),
        margin=dict(l=20, r=20, t=54, b=24),
        xaxis=dict(
            gridcolor=t["grid_color"],
            zeroline=False,
            tickfont=dict(color=t["text_secondary"], size=13),
            title_font=dict(color=t["text_primary"], size=14),
        ),
        yaxis=dict(
            gridcolor=t["grid_color"],
            zeroline=False,
            tickfont=dict(color=t["text_secondary"], size=13),
            title_font=dict(color=t["text_primary"], size=14),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=t["text_secondary"], size=13.5),
        ),
        hoverlabel=dict(
            bgcolor=t["card_bg"],
            bordercolor=t["card_border"],
            font=dict(color=t["text_primary"], size=13, family="Inter, sans-serif"),
        ),
        coloraxis_colorbar=dict(
            tickfont=dict(color=t["text_secondary"], size=12),
            title=dict(font=dict(color=t["text_primary"], size=13)),
        ),
    )
    return fig


def fmt_compact(val: float) -> tuple[str, str]:
    if val >= 1_000_000:
        return f"{val / 1_000_000:.2f}", "M"
    if val >= 1_000:
        return f"{val / 1_000:.1f}", "K"
    return f"{val:.0f}", ""


# =============================================================================
# MAIN APP
# =============================================================================
def main():
    if not (PROCESSED_DIR / "hour_clean.csv").exists():
        st.error("Chưa có dữ liệu đã xử lý. Vui lòng chạy `python run_all.py` trước khi mở Dashboard.")
        st.stop()

    (
        df,
        daily_clust,
        ts_daily,
        reg_res,
        cls_res,
        test_pred,
        fi_df,
        anomalies,
        health,
        apriori_ver,
        mod_sum,
        d4c_sum,
    ) = load_data()
    rf_casual, rf_registered = load_models()

    # =========================================================================
    # SIDEBAR: BRAND + THEME TOGGLE + NAVIGATION + COMPACT FILTER PANEL
    # =========================================================================
    with st.sidebar:
        logo_b64 = load_logo_b64()
        if logo_b64:
            logo_html = (
                f'<img src="data:image/png;base64,{logo_b64}" '
                f'style="width:44px; height:44px; border-radius:11px; object-fit:cover; flex-shrink:0; '
                f'box-shadow: 0 4px 12px rgba(37,99,235,0.25);" alt="Logo"/>'
            )
        else:
            logo_html = '<div class="adm-brand-logo">B</div>'

        st.markdown(
            _clean_html(
                f"""
                <div class="adm-brand">
                {logo_html}
                <div>
                <div style="font-weight:800; font-size:0.98rem; line-height:1.25;">Thuê Xe Đạp TVT (Nhóm 2)</div>
                <div style="font-size:0.76rem; opacity:0.72; line-height:1.3; margin-top:2px;">Phân tích và dự báo nhu cầu xe đạp công cộng</div>
                </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        theme_mode = st.toggle(":material/dark_mode: Chế độ tối (Dark Mode)", value=True)
        t = get_theme_tokens(theme_mode)
        inject_adminator_css(t)

        if "nav_page" not in st.session_state:
            st.session_state["nav_page"] = "Dashboard"

        st.markdown('<div class="adm-sec-hdr">WORKSPACE</div>', unsafe_allow_html=True)
        nav_items = [
            ("Dashboard", "Dashboard", ":material/space_dashboard:"),
            ("Biểu đồ & Thời tiết", "Biểu đồ & Thời tiết", ":material/bar_chart:"),
            ("Dự báo What-If", "Dự báo What-If", ":material/auto_graph:"),
            ("Luật kết hợp (Apriori)", "Luật kết hợp (Apriori)", ":material/hub:"),
            ("Phân cụm & Chuỗi thời gian", "Phân cụm & Chuỗi thời gian", ":material/timeline:"),
            ("Sức khỏe dữ liệu", "Sức khỏe dữ liệu", ":material/verified_user:"),
        ]
        for key_name, label_txt, icon_name in nav_items:
            is_active = st.session_state["nav_page"] == key_name
            if st.button(
                label_txt,
                key=f"nav_{key_name}",
                icon=icon_name,
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["nav_page"] = key_name
                st.rerun()

        clean_page_name = st.session_state["nav_page"]

        # Bộ lọc nghiệp vụ gọn gàng trong 1 khung riêng có viền rõ ràng
        st.markdown('<div class="adm-sec-hdr" style="margin-top:18px;">BỘ LỌC NGHIỆP VỤ</div>', unsafe_allow_html=True)

        year_sel = st.pills(
            "Năm",
            options=["Tất cả", "2011", "2012"],
            default="Tất cả",
            selection_mode="single",
            key="flt_year",
        )
        day_sel = st.pills(
            "Loại ngày",
            options=["Tất cả", "Ngày làm việc", "Cuối tuần / Lễ"],
            default="Tất cả",
            selection_mode="single",
            key="flt_day",
        )
        season_short = st.pills(
            "Mùa",
            options=["Đông", "Xuân", "Hè", "Thu"],
            default=["Đông", "Xuân", "Hè", "Thu"],
            selection_mode="multi",
            key="flt_season",
        )
        weather_short = st.pills(
            "Thời tiết",
            options=["Quang đãng", "Nhiều mây", "Mưa / Tuyết"],
            default=["Quang đãng", "Nhiều mây", "Mưa / Tuyết"],
            selection_mode="multi",
            key="flt_weather",
        )

        if st.button("Đặt lại bộ lọc", key="btn_reset_flt", icon=":material/restart_alt:", use_container_width=True):
            for k in ["flt_year", "flt_day", "flt_season", "flt_weather"]:
                if k in st.session_state:
                    del st.session_state[k]
            st.rerun()

    # Map lựa chọn gọn -> nhãn đầy đủ trong DataFrame
    years = [2011, 2012] if (year_sel in (None, "Tất cả")) else [int(year_sel)]
    day_types = (
        ["Ngày làm việc", "Cuối tuần / Lễ"]
        if (day_sel in (None, "Tất cả"))
        else [day_sel]
    )
    season_map_rev = {
        "Đông": "Đông (Q1)",
        "Xuân": "Xuân (Q2)",
        "Hè": "Hè (Q3)",
        "Thu": "Thu (Q4)",
    }
    weather_map_rev = {
        "Quang đãng": "Quang đãng / Ít mây",
        "Nhiều mây": "Sương mù / Nhiều mây",
        "Mưa / Tuyết": "Mưa nhẹ / Tuyết nhẹ",
    }
    seasons = [season_map_rev[s] for s in (season_short or [])]
    weathers = [weather_map_rev[w] for w in (weather_short or [])]

    df_f = df[
        df["year_label"].isin(years)
        & df["season_label"].isin(seasons)
        & df["day_type"].isin(day_types)
        & df["weather_label"].isin(weathers)
    ]

    st.markdown(
        _clean_html(
            f"""
            <div class="adm-topbar">
            <div class="adm-breadcrumb">Workspace &nbsp;›&nbsp; <b>{clean_page_name}</b></div>
            <div class="adm-badge-top">Capital Bikeshare · {len(df_f):,} giờ được lọc</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if df_f.empty:
        st.warning("Chưa có dữ liệu khớp bộ lọc hiện tại. Vui lòng chọn ít nhất 1 Mùa và 1 Thời tiết ở thanh bên trái.")
        st.stop()

    # =========================================================================
    # PAGE 1: ADMINATOR EXECUTIVE DASHBOARD (1 MÀN HÌNH TỔNG QUAN)
    # =========================================================================
    if clean_page_name == "Dashboard":
        total_cnt = float(df_f["cnt"].sum())
        avg_hr = float(df_f["cnt"].mean())
        reg_sum = float(df_f["registered"].sum())
        cas_sum = float(df_f["casual"].sum())
        reg_pct = reg_sum / max(total_cnt, 1.0) * 100.0
        peak_hr = int(df_f.groupby("hr")["cnt"].mean().idxmax())
        peak_val = float(df_f.groupby("hr")["cnt"].mean().max())
        yoy = d4c_sum["time_series"]["yoy_growth_pct"]

        tot_num, tot_unit = fmt_compact(total_cnt)
        reg_num, reg_unit = fmt_compact(reg_sum)

        # Row 1: 4 Glossy KPI Cards
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                render_kpi_card(
                    label="Tổng lượt thuê",
                    value=tot_num,
                    unit=tot_unit,
                    pill_text=f"↗ +{yoy:.1f}%",
                    pill_color="#10b981",
                    pill_bg="rgba(16,185,129,0.15)",
                    icon="🚲",
                    icon_bg="rgba(16,185,129,0.15)",
                    sub_html="Tăng mạnh từ <b>1.24M</b> (2011) lên <b>2.05M</b> (2012)",
                    glow=t["glow_green"],
                ),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                render_kpi_card(
                    label="Khách đăng ký",
                    value=reg_num,
                    unit=reg_unit,
                    pill_text=f"{reg_pct:.1f}%",
                    pill_color="#8b5cf6",
                    pill_bg="rgba(139,92,246,0.15)",
                    icon="👥",
                    icon_bg="rgba(139,92,246,0.15)",
                    sub_html=f"Khách vãng lai chiếm <b>{100 - reg_pct:.1f}%</b> ({cas_sum/1000:.1f}K lượt)",
                    glow=t["glow_purple"],
                ),
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                render_kpi_card(
                    label="Trung bình / giờ",
                    value=f"{avg_hr:.0f}",
                    unit="lượt",
                    pill_text=f"Max {int(df_f['cnt'].max())}",
                    pill_color="#ef4444",
                    pill_bg="rgba(239,68,68,0.14)",
                    icon="⚡",
                    icon_bg="rgba(239,68,68,0.14)",
                    sub_html=f"Trung vị <b>{df_f['cnt'].median():.0f}</b> lượt/h · Lệch phải mạnh",
                    glow=t["glow_red"],
                ),
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                render_kpi_card(
                    label="Khung giờ đỉnh",
                    value=f"{peak_hr:02d}:00",
                    unit="",
                    pill_text="• cao điểm",
                    pill_color="#3b82f6",
                    pill_bg="rgba(59,130,246,0.15)",
                    icon="⏰",
                    icon_bg="rgba(59,130,246,0.15)",
                    sub_html=f"Đạt trung bình <b>{peak_val:.0f}</b> lượt/giờ theo bộ lọc",
                    glow=t["glow_blue"],
                ),
                unsafe_allow_html=True,
            )

        # Row 2: Overview Card (4 progress bars theo Mùa + 3 SVG Donut Rings - đã bỏ indent để không bao giờ hiện code!)
        season_order = [
            ("Hè (Q3)", "#10b981"),
            ("Xuân (Q2)", "#3b82f6"),
            ("Thu (Q4)", "#8b5cf6"),
            ("Đông (Q1)", "#64748b"),
        ]
        season_sums = df_f.groupby("season_label")["cnt"].sum().to_dict()
        max_season = max(season_sums.values()) if season_sums else 1.0

        prog_parts = []
        for s_name, s_col in season_order:
            s_val = float(season_sums.get(s_name, 0))
            s_share = s_val / max(total_cnt, 1.0) * 100.0
            s_bar_w = s_val / max(max_season, 1.0) * 100.0
            s_n, s_u = fmt_compact(s_val)
            prog_parts.append(
                f'<div>'
                f'<div class="adm-prog-name"><span class="adm-dot" style="background:{s_col};"></span>{s_name}</div>'
                f'<div class="adm-prog-num">{s_n}{s_u}<span class="adm-prog-pct">{s_share:.0f}%</span></div>'
                f'<div class="adm-track"><div class="adm-fill" style="width:{s_bar_w:.1f}%; background:{s_col};"></div></div>'
                f'</div>'
            )
        prog_html = "".join(prog_parts)

        best_r2_pct = float(reg_res.iloc[0]["R2"]) * 100.0
        best_auc_pct = float(cls_res[cls_res["model"].str.contains("Random Forest")]["roc_auc"].iloc[0]) * 100.0

        ring1 = render_svg_ring(reg_pct, "#ef4444", t["track_bg"], t["text_primary"])
        ring2 = render_svg_ring(best_r2_pct, "#38bdf8", t["track_bg"], t["text_primary"])
        ring3 = render_svg_ring(best_auc_pct, "#f59e0b", t["track_bg"], t["text_primary"])

        overview_html = _clean_html(
            f"""
            <div class="adm-card">
            <div class="adm-card-eyebrow">PHÂN BỔ THEO MÙA & HIỆU NĂNG MÔ HÌNH</div>
            <div class="adm-card-title">Cơ cấu lượt thuê theo mùa và các chỉ số tin cậy</div>
            <div class="adm-prog-grid">{prog_html}</div>
            <div class="adm-rings-grid">
            <div class="adm-ring-item">
            {ring1}
            <div>
            <div class="adm-ring-title">Khách đăng ký</div>
            <div class="adm-ring-sub">Tỉ trọng người đi làm thường xuyên</div>
            </div>
            </div>
            <div class="adm-ring-item">
            {ring2}
            <div>
            <div class="adm-ring-title">Độ chính xác R²</div>
            <div class="adm-ring-sub">RF tách Casual + Registered (Test 20%)</div>
            </div>
            </div>
            <div class="adm-ring-item">
            {ring3}
            <div>
            <div class="adm-ring-title">ROC-AUC Cao điểm</div>
            <div class="adm-ring-sub">Phân lớp giờ cao điểm (Random Forest)</div>
            </div>
            </div>
            </div>
            </div>
            """
        )
        st.markdown(overview_html, unsafe_allow_html=True)

        # Row 3: Bottom 2-Column Bento (Left: Smooth Area Chart | Right: Actionable Checklist)
        left_col, right_col = st.columns([1.35, 1.0])
        with left_col:
            st.markdown(
                _clean_html(
                    """
                    <div class="adm-card" style="margin-bottom:0; border-bottom-left-radius:0; border-bottom-right-radius:0; border-bottom:none; padding-bottom:6px;">
                    <div class="adm-card-eyebrow">PERFORMANCE · NHU CẦU THEO GIỜ</div>
                    <div class="adm-card-title" style="margin-bottom:4px;">Ngày đi làm tạo 2 đỉnh (8h, 17–18h); cuối tuần tạo 1 đỉnh trưa (12–16h)</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            hr_agg = df_f.groupby(["hr", "day_type"])["cnt"].mean().reset_index()
            fig_main = go.Figure()
            color_map = {"Ngày làm việc": "#3b82f6", "Cuối tuần / Lễ": "#10b981"}
            fill_map = {
                "Ngày làm việc": "rgba(59,130,246,0.16)",
                "Cuối tuần / Lễ": "rgba(16,185,129,0.14)",
            }
            for dt_name in hr_agg["day_type"].unique():
                sub = hr_agg[hr_agg["day_type"] == dt_name]
                fig_main.add_trace(
                    go.Scatter(
                        x=sub["hr"],
                        y=sub["cnt"],
                        mode="lines",
                        name=dt_name,
                        line=dict(color=color_map.get(dt_name, "#8b5cf6"), width=2.8, shape="spline"),
                        fill="tozeroy",
                        fillcolor=fill_map.get(dt_name, "rgba(139,92,246,0.12)"),
                    )
                )
            fig_main.update_xaxes(dtick=2, title="Giờ trong ngày (0–23h)")
            fig_main.update_yaxes(title="Lượt thuê TB/giờ")
            st.plotly_chart(style_plotly(fig_main, t, height=325), use_container_width=True)

        with right_col:
            todo_html = _clean_html(
                """
                <div class="adm-card">
                <div class="adm-card-eyebrow">KHUYẾN NGHỊ VẬN HÀNH (D6)</div>
                <div class="adm-card-title">Kế hoạch điều phối & bảo dưỡng ưu tiên</div>
                <div class="adm-todo-item">
                <div>
                <div class="adm-todo-text">Bổ sung xe trước 7:00 & 16:00 ngày đi làm</div>
                <div class="adm-todo-sub">Đón 2 đỉnh 8h (584 lượt/h) và 17h (670 lượt/h)</div>
                </div>
                <span class="adm-tag" style="background:rgba(239,68,68,0.15); color:#ef4444;">GẤP · CAO ĐIỂM</span>
                </div>
                <div class="adm-todo-item">
                <div>
                <div class="adm-todo-text">Dồn xe về công viên / điểm du lịch cuối tuần</div>
                <div class="adm-todo-sub">Khách vãng lai tăng lên 33.7%, đỉnh 12–16h</div>
                </div>
                <span class="adm-tag" style="background:rgba(16,185,129,0.15); color:#10b981;">CUỐI TUẦN</span>
                </div>
                <div class="adm-todo-item">
                <div>
                <div class="adm-todo-text">Xếp lịch bảo dưỡng khung 0:00–5:00 sáng</div>
                <div class="adm-todo-sub">Luật Apriori xác nhận 98.8% là giờ nhu cầu thấp</div>
                </div>
                <span class="adm-tag" style="background:rgba(59,130,246,0.15); color:#3b82f6;">BẢO DƯỠNG</span>
                </div>
                <div class="adm-todo-item">
                <div>
                <div class="adm-todo-text">Kích hoạt cảnh báo thời tiết cực đoan / bão</div>
                <div class="adm-todo-sub">Bảo vệ đội xe khi cầu tụt sâu (như Bão Sandy: 22 lượt)</div>
                </div>
                <span class="adm-tag" style="background:rgba(245,158,11,0.15); color:#d97706;">RỦI RO</span>
                </div>
                <div class="adm-todo-item">
                <div>
                <div class="adm-todo-text">Mở rộng đội xe chuẩn bị mùa Hè & Thu</div>
                <div class="adm-todo-sub">Tốc độ tăng trưởng +64.9%/năm, nhiệt độ tối ưu 20–30°C</div>
                </div>
                <span class="adm-tag" style="background:rgba(139,92,246,0.15); color:#8b5cf6;">CHIẾN LƯỢC</span>
                </div>
                </div>
                """
            )
            st.markdown(todo_html, unsafe_allow_html=True)

    # =========================================================================
    # PAGE 2: BIỂU ĐỒ & THỜI TIẾT (CÂU HỎI 1)
    # =========================================================================
    elif clean_page_name == "Biểu đồ & Thời tiết":
        c1, c2 = st.columns(2)
        with c1:
            wd_order = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]
            hm = (
                df_f.pivot_table(index="weekday_label", columns="hr", values="cnt", aggfunc="mean")
                .reindex(wd_order)
            )
            fig_hm = px.imshow(
                hm,
                color_continuous_scale="YlOrRd",
                aspect="auto",
                title="Khung 17–18h Thứ 2–Thứ 6 đạt mật độ thuê cao nhất tuần",
                labels={"x": "Giờ (0–23h)", "y": "Thứ", "color": "Lượt/h"},
            )
            st.plotly_chart(style_plotly(fig_hm, t, height=380), use_container_width=True)

        with c2:
            sample_s = df_f.sample(n=min(2500, len(df_f)), random_state=42)
            fig_sc = px.scatter(
                sample_s,
                x="temp_c",
                y="cnt",
                color="weather_label",
                opacity=0.5,
                title="Nhu cầu tăng mạnh theo nhiệt độ đến ~30°C và giảm sâu khi mưa",
                labels={"temp_c": "Nhiệt độ (°C)", "cnt": "Lượt thuê/giờ", "weather_label": "Thời tiết"},
            )
            st.plotly_chart(style_plotly(fig_sc, t, height=380), use_container_width=True)

        user_hr = df_f.groupby("hr")[["registered", "casual"]].mean().reset_index()
        fig_area = go.Figure()
        fig_area.add_trace(
            go.Scatter(
                x=user_hr["hr"],
                y=user_hr["registered"],
                stackgroup="one",
                name="Khách đăng ký",
                line=dict(color="#3b82f6"),
            )
        )
        fig_area.add_trace(
            go.Scatter(
                x=user_hr["hr"],
                y=user_hr["casual"],
                stackgroup="one",
                name="Khách vãng lai",
                line=dict(color="#f59e0b"),
            )
        )
        fig_area.update_layout(
            title="Cơ cấu theo giờ: Khách đăng ký tạo đỉnh đi làm, khách vãng lai tập trung giữa ngày",
            xaxis_title="Giờ trong ngày (0–23h)",
            yaxis_title="Lượt thuê TB/giờ",
        )
        st.plotly_chart(style_plotly(fig_area, t, height=340), use_container_width=True)

    # =========================================================================
    # PAGE 3: DỰ BÁO & MÔ PHỎNG WHAT-IF (CÂU HỎI 2 - CHƯƠNG 4)
    # =========================================================================
    elif clean_page_name == "Dự báo What-If":
        st.markdown(
            _clean_html(
                """
                <div class="adm-card-eyebrow">WHAT-IF SIMULATOR · RANDOM FOREST TÁCH CASUAL + REGISTERED</div>
                <div class="adm-card-title">Mô phỏng dự báo nhu cầu theo điều kiện thời tiết & khung giờ</div>
                """
            ),
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        sim_hr = m1.slider("Giờ trong ngày", 0, 23, 17)
        sim_temp = m2.slider("Nhiệt độ (°C)", 0.0, 40.0, 24.0, 0.5)
        sim_hum = m3.slider("Độ ẩm (%)", 10.0, 100.0, 55.0, 1.0)
        sim_wind = m4.slider("Tốc độ gió (km/h)", 1.0, 50.0, 12.0, 1.0)

        m5, m6, m7, m8 = st.columns(4)
        sim_yr = m5.selectbox("Năm tham chiếu", options=[2012, 2011], index=0)
        sim_season = m6.selectbox(
            "Mùa",
            options=[(1, "Đông (Q1)"), (2, "Xuân (Q2)"), (3, "Hè (Q3)"), (4, "Thu (Q4)")],
            index=2,
            format_func=lambda x: x[1],
        )[0]
        sim_weather = m7.selectbox(
            "Thời tiết",
            options=[(1, "Quang đãng / Ít mây"), (2, "Sương mù / Nhiều mây"), (3, "Mưa nhẹ / Tuyết nhẹ")],
            index=0,
            format_func=lambda x: x[1],
        )[0]
        sim_work = m8.selectbox(
            "Loại ngày", options=[(1, "Ngày làm việc"), (0, "Cuối tuần / Lễ")], format_func=lambda x: x[1]
        )[0]

        sim_mnth = {1: 2, 2: 5, 3: 8, 4: 11}[sim_season]
        sim_wd = 3 if sim_work == 1 else 6
        sim_input = pd.DataFrame(
            [
                {
                    "yr": 1 if sim_yr == 2012 else 0,
                    "temp_c": sim_temp,
                    "hum_pct": sim_hum,
                    "windspeed_kmh": sim_wind,
                    "hr_sin": np.sin(2 * np.pi * sim_hr / 24.0),
                    "hr_cos": np.cos(2 * np.pi * sim_hr / 24.0),
                    "mnth_sin": np.sin(2 * np.pi * sim_mnth / 12.0),
                    "mnth_cos": np.cos(2 * np.pi * sim_mnth / 12.0),
                    "weekday_sin": np.sin(2 * np.pi * sim_wd / 7.0),
                    "weekday_cos": np.cos(2 * np.pi * sim_wd / 7.0),
                    "hr": sim_hr,
                    "season": sim_season,
                    "holiday": 0,
                    "workingday": sim_work,
                    "weathersit_clean": sim_weather,
                }
            ]
        )

        p_cas = float(max(rf_casual.predict(sim_input)[0], 0))
        p_reg = float(max(rf_registered.predict(sim_input)[0], 0))
        p_tot = p_cas + p_reg
        peak_thr = mod_sum["split_info"]["peak_threshold_train_q75"]
        is_hi = p_tot >= peak_thr

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.markdown(
                render_kpi_card(
                    "Dự báo tổng",
                    f"{p_tot:.0f}",
                    "lượt/h",
                    "CAO ĐIỂM" if is_hi else "BÌNH THƯỜNG",
                    "#ef4444" if is_hi else "#10b981",
                    "rgba(239,68,68,0.15)" if is_hi else "rgba(16,185,129,0.15)",
                    "🎯",
                    "rgba(59,130,246,0.15)",
                    f"Ngưỡng cao điểm Q75: <b>{peak_thr:.0f}</b> lượt/h",
                    t["glow_blue"],
                ),
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                render_kpi_card(
                    "Khách đăng ký",
                    f"{p_reg:.0f}",
                    "lượt/h",
                    f"{p_reg/max(p_tot,1)*100:.0f}%",
                    "#8b5cf6",
                    "rgba(139,92,246,0.15)",
                    "👤",
                    "rgba(139,92,246,0.15)",
                    "Mô hình RF riêng cho registered",
                    t["glow_purple"],
                ),
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                render_kpi_card(
                    "Khách vãng lai",
                    f"{p_cas:.0f}",
                    "lượt/h",
                    f"{p_cas/max(p_tot,1)*100:.0f}%",
                    "#d97706",
                    "rgba(245,158,11,0.15)",
                    "🧳",
                    "rgba(245,158,11,0.15)",
                    "Mô hình RF riêng cho casual",
                    t["glow_green"],
                ),
                unsafe_allow_html=True,
            )
        with r4:
            st.markdown(
                render_kpi_card(
                    "k-NN tự cài",
                    f"{mod_sum['scratch_knn_verification']['prediction_match_rate']*100:.1f}",
                    "%",
                    "khớp sklearn",
                    "#10b981",
                    "rgba(16,185,129,0.15)",
                    "✅",
                    "rgba(16,185,129,0.15)",
                    "Chia tập 80/20 theo thời gian (0% rò rỉ)",
                    t["glow_green"],
                ),
                unsafe_allow_html=True,
            )

        c_reg, c_cls = st.columns(2)
        with c_reg:
            st.markdown("**So sánh 5 mô hình Hồi quy (Tập kiểm thử 20% cuối)**")
            st.markdown(render_html_table(reg_res[["model", "MAE", "RMSE", "R2"]]), unsafe_allow_html=True)
        with c_cls:
            st.markdown("**So sánh 4 mô hình Phân lớp giờ cao điểm**")
            st.markdown(
                render_html_table(cls_res[["model", "precision", "recall", "f1", "roc_auc"]]),
                unsafe_allow_html=True,
            )

        sample_plot = test_pred.iloc[: 24 * 7]
        fig_pred = go.Figure()
        fig_pred.add_trace(
            go.Scatter(x=sample_plot["datetime"], y=sample_plot["cnt"], name="Thực tế", line=dict(color="#3b82f6", width=2.2))
        )
        fig_pred.add_trace(
            go.Scatter(
                x=sample_plot["datetime"],
                y=sample_plot["pred_rf_split"],
                name="Dự báo (RF tách Casual + Reg)",
                line=dict(color="#ef4444", width=2, dash="dash"),
            )
        )
        fig_pred.update_layout(
            title="Đối chiếu Thực tế vs Dự báo trong 7 ngày đầu tập kiểm thử",
            xaxis_title="Thời gian",
            yaxis_title="Lượt thuê/giờ",
        )
        st.plotly_chart(style_plotly(fig_pred, t, height=340), use_container_width=True)

    # =========================================================================
    # PAGE 4: LUẬT KẾT HỢP APRIORI TƯƠNG TÁC (CHƯƠNG 3)
    # =========================================================================
    elif clean_page_name == "Luật kết hợp (Apriori)":
        st.info(
            f"Đối chiếu tự động với mlxtend (min_sup={apriori_ver['min_support']}, min_conf={apriori_ver['min_confidence']}): "
            f"Tập phổ biến khớp 100% = **{apriori_ver['freq_itemsets_exact_match']}** "
            f"({apriori_ver['n_freq_itemsets_scratch']} tập) · Luật khớp 100% = **{apriori_ver['rules_exact_match']}** "
            f"({apriori_ver['n_rules_scratch']} luật)."
        )

        a1, a2, a3 = st.columns(3)
        user_sup = a1.slider("Ngưỡng min_support", 0.03, 0.12, 0.05, 0.01)
        user_conf = a2.slider("Ngưỡng min_confidence", 0.45, 0.85, 0.60, 0.05)
        target_filter = a3.selectbox(
            "Lọc vế phải (Consequent)",
            options=["Tất cả mức nhu cầu (Cao/Thấp)", "Nhu_cau_Cao", "Nhu_cau_Thap", "Tất cả luật"],
        )

        txs = get_transactions(df)
        freq_live = apriori_from_scratch(txs, min_support=user_sup, max_len=4)
        rules_live = generate_rules_from_scratch(freq_live, min_confidence=user_conf)
        rules_live = rules_live.drop(columns=["antecedents_set", "consequents_set"], errors="ignore")

        if target_filter == "Tất cả mức nhu cầu (Cao/Thấp)":
            rules_show = rules_live[rules_live["consequents"].isin(["Nhu_cau_Cao", "Nhu_cau_Thap"])]
        elif target_filter in ("Nhu_cau_Cao", "Nhu_cau_Thap"):
            rules_show = rules_live[rules_live["consequents"] == target_filter]
        else:
            rules_show = rules_live

        st.write(f"Tìm thấy **{len(freq_live)}** tập mục phổ biến và **{len(rules_show)}** luật thỏa điều kiện.")
        st.markdown(render_html_table(rules_show.head(15)), unsafe_allow_html=True)

        if not rules_show.empty:
            fig_r = px.scatter(
                rules_show.head(40),
                x="support",
                y="confidence",
                size="kulczynski",
                color="lift",
                hover_data=["antecedents", "consequents", "imbalance_ratio"],
                title="Phân bố luật kết hợp theo Support, Confidence, Lift (Kích thước = Kulczynski)",
                color_continuous_scale="Viridis",
            )
            st.plotly_chart(style_plotly(fig_r, t, height=380), use_container_width=True)

    # =========================================================================
    # PAGE 5: PHÂN CỤM 24H & CHUỖI THỜI GIAN (CÂU HỎI 3 - CHƯƠNG 5)
    # =========================================================================
    elif clean_page_name == "Phân cụm & Chuỗi thời gian":
        k_live = st.slider("Chọn số cụm k để chạy trực tiếp K-Means trên biểu đồ 24 giờ", 2, 6, 3)

        hour_cols = [f"hr_{h:02d}" for h in range(24)]
        X_day = StandardScaler().fit_transform(daily_clust[hour_cols])
        km_live = KMeans(n_clusters=k_live, n_init=20, random_state=42)
        labels_live = km_live.fit_predict(X_day)
        sil_live = silhouette_score(X_day, labels_live)

        st.success(f"K-Means với **k = {k_live}** đạt **Silhouette Score = {sil_live:.4f}** trên {len(daily_clust)} ngày.")

        tmp_day = daily_clust.copy()
        tmp_day["cluster_live"] = [f"Cụm {c + 1}" for c in labels_live]
        prof_long = (
            tmp_day.groupby("cluster_live")[hour_cols]
            .mean()
            .reset_index()
            .melt(id_vars="cluster_live", var_name="hr_str", value_name="cnt_mean")
        )
        prof_long["hr"] = prof_long["hr_str"].str.replace("hr_", "").astype(int)

        c1, c2 = st.columns(2)
        with c1:
            fig_prof = px.line(
                prof_long,
                x="hr",
                y="cnt_mean",
                color="cluster_live",
                markers=True,
                title=f"Biểu đồ phụ tải 24 giờ đại diện của {k_live} cụm ngày",
                labels={"hr": "Giờ (0–23h)", "cnt_mean": "Lượt thuê TB/giờ", "cluster_live": "Cụm"},
            )
            fig_prof.update_xaxes(dtick=2)
            st.plotly_chart(style_plotly(fig_prof, t, height=360), use_container_width=True)
        with c2:
            fig_pca = px.scatter(
                tmp_day,
                x="pc1",
                y="pc2",
                color="cluster_live",
                hover_data=["dteday", "day_type", "season_label", "cnt_total"],
                title="Phân bố các cụm ngày trên không gian PCA 2 chiều",
            )
            st.plotly_chart(style_plotly(fig_pca, t, height=360), use_container_width=True)

        fig_ts = go.Figure()
        fig_ts.add_trace(
            go.Scatter(
                x=ts_daily["dteday"],
                y=ts_daily["cnt"],
                name="Tổng lượt/ngày",
                line=dict(color="rgba(148,163,184,0.45)", width=1.2),
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=ts_daily["dteday"],
                y=ts_daily["trend"],
                name="Xu hướng (Trend)",
                line=dict(color="#3b82f6", width=2.8),
            )
        )
        anom_pts = ts_daily[ts_daily["is_anomaly"]]
        fig_ts.add_trace(
            go.Scatter(
                x=anom_pts["dteday"],
                y=anom_pts["cnt"],
                mode="markers",
                name="Ngày bất thường (|Z| ≥ 2.5)",
                marker=dict(color="#ef4444", size=9),
            )
        )
        fig_ts.update_layout(
            title=f"Tăng trưởng +{d4c_sum['time_series']['yoy_growth_pct']:.1f}% (2011→2012) & phát hiện {len(anom_pts)} ngày bất thường (Bão Sandy 29/10/2012)",
            xaxis_title="Ngày",
            yaxis_title="Tổng lượt thuê/ngày",
        )
        st.plotly_chart(style_plotly(fig_ts, t, height=380), use_container_width=True)
        with st.expander("Xem bảng chi tiết 16 ngày bất thường"):
            anom_disp = anomalies.copy()
            anom_disp["temp_c"] = anom_disp["temp_c"].round(1)
            st.markdown(render_html_table(anom_disp), unsafe_allow_html=True)

    # =========================================================================
    # PAGE 6: SỨC KHỎE DỮ LIỆU (D2-D3)
    # =========================================================================
    else:
        hb = health["health_before"]
        ha = health["health_after"]
        imp = health["imputation_comparison"]

        df_before = pd.DataFrame(
            [
                ("Số dòng × cột", f"{hb['n_rows']:,} × {hb['n_cols']}"),
                ("Giờ bị thiếu trong chuỗi liên tục 2 năm", hb["missing_hours_in_timeline"]),
                ("Kiểm tra cnt != casual + registered", hb["cnt_equation_mismatches"]),
                ("Giá trị bất hợp lý hum = 0", hb["hum_zero_count"]),
                ("Giá trị bất hợp lý windspeed = 0", hb["windspeed_zero_count"]),
                ("Tương quan dư thừa temp vs atemp", hb["temp_atemp_pearson_r"]),
            ],
            columns=["Chỉ tiêu kiểm tra (D2)", "Giá trị trước xử lý"],
        )
        df_after = pd.DataFrame(
            [
                ("Số dòng × cột", f"{ha['n_rows']:,} × {ha['n_cols']}"),
                ("Giá trị thiếu còn lại", ha["missing_values_total"]),
                ("hum <= 0 / windspeed <= 0", f"{ha['hum_zero_count']} / {ha['windspeed_zero_count']}"),
                ("RMSE Nội suy tuyến tính (windspeed)", f"{imp['method_1_linear_interpolation']['RMSE_kmh']} km/h"),
                ("RMSE Trung vị tháng-giờ (windspeed)", f"{imp['method_2_group_median_mnth_hr']['RMSE_kmh']} km/h"),
                ("Số thành phần PCA giữ >= 85% phương sai", f"{ha['pca_summary']['components_for_85pct']} (91.08%)"),
            ],
            columns=["Chỉ tiêu kiểm tra (D3)", "Kết quả sau xử lý"],
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Báo cáo sức khỏe dữ liệu TRƯỚC xử lý (D2)**")
            st.markdown(render_html_table(df_before), unsafe_allow_html=True)
        with c2:
            st.markdown("**Báo cáo sức khỏe SAU xử lý (D3) & So sánh nội suy**")
            st.markdown(render_html_table(df_after), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
