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
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.apriori_scratch import (
    apriori_from_scratch,
    build_transactions,
    generate_rules_from_scratch,
)
from src.realtime_ops import (
    CAPITAL_BIKESHARE_2012_FLEET,
    HANOI_LAT,
    HANOI_LON,
    TNGO_HANOI_2023_FLEET,
    allocate_hanoi_stations_for_hour,
    build_hanoi_map_routes,
    build_model_features_from_weather,
    fetch_hanoi_forecast_48h,
    find_nearest_surplus_stations,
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
    k_sel = pd.read_csv(REPORTS_DIR / "d4c_kmeans_k_selection.csv")
    cl_cmp = pd.read_csv(REPORTS_DIR / "d4c_clustering_comparison.csv")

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
        k_sel,
        cl_cmp,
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


@st.cache_data(ttl=180, show_spinner=False)
def get_hanoi_forecast_cached():
    return fetch_hanoi_forecast_48h()


def fmt_vi_int(val: float | int) -> str:
    """Định dạng số nguyên theo chuẩn tiếng Việt dùng dấu chấm ngăn nghìn (vd: 1.000)."""
    return f"{int(round(val)):,}".replace(",", ".")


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
    /* Tabs & Download buttons đồng bộ Dark/Light */
    div[data-baseweb="tab-list"] {{
        gap: 8px;
        border-bottom: 1px solid {t["divider"]} !important;
    }}
    button[data-baseweb="tab"] {{
        background: transparent !important;
        color: {"#cbd5e1" if t["is_dark"] else "#475569"} !important;
        font-weight: 600 !important;
        padding: 8px 14px !important;
        opacity: 1 !important;
    }}
    button[data-baseweb="tab"] p {{
        color: {"#cbd5e1" if t["is_dark"] else "#475569"} !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"],
    button[data-baseweb="tab"][aria-selected="true"] p {{
        color: {t["pill_active_text"]} !important;
        border-bottom: 2px solid #3b82f6 !important;
    }}
    /* Thẻ phẳng tối giản (không glow, không bóng đổ) cho trang Dự báo 48 giờ */
    .flat-kpi {{
        background: {t["card_bg"]};
        border: 1px solid {t["card_border"]};
        border-radius: 6px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }}
    .flat-kpi-warn {{
        border-left: 3px solid #ef4444;
    }}
    .flat-kpi-label {{
        font-size: 0.84rem;
        color: {t["text_secondary"]};
        font-weight: 600;
        margin-bottom: 6px;
    }}
    .flat-kpi-val {{
        font-size: 1.75rem;
        font-weight: 700;
        color: {t["text_primary"]};
        line-height: 1.15;
    }}
    .flat-kpi-sub {{
        font-size: 0.82rem;
        color: {t["text_secondary"]};
        margin-top: 6px;
        line-height: 1.35;
    }}
    .plain-table-wrap {{
        width: 100%;
        overflow-x: auto;
        margin-top: 6px;
        margin-bottom: 14px;
    }}
    .lead-box {{
        background: {t["card_bg"]};
        border: 1px solid {t["card_border"]};
        border-left: 3px solid #3b82f6;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 14px;
        font-size: 1rem;
        font-weight: 600;
        color: {t["text_primary"]};
    }}
    .lead-box-warn {{
        border-left-color: #ef4444;
    }}
    div[data-testid="stDownloadButton"] > button,
    [data-testid="stMain"] .stButton > button {{
        background: {t["input_bg"]} !important;
        color: {t["text_primary"]} !important;
        border: 1px solid {t["input_border"]} !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }}
    div[data-testid="stDownloadButton"] > button:hover,
    [data-testid="stMain"] .stButton > button:hover {{
        border-color: #3b82f6 !important;
        background: {t["hover_bg"]} !important;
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


def render_plain_table(df_in: pd.DataFrame) -> str:
    """Render bảng phẳng không bọc thẻ, dùng cho trang Dự báo 48 giờ."""
    headers = "".join(f"<th>{col}</th>" for col in df_in.columns)
    rows_html = ""
    for _, row in df_in.iterrows():
        cells = "".join(f"<td>{val}</td>" for val in row.values)
        rows_html += f"<tr>{cells}</tr>"
    return _clean_html(
        f'<div class="plain-table-wrap">'
        f'<table class="adm-table"><thead><tr>{headers}</tr></thead><tbody>{rows_html}</tbody></table>'
        f'</div>'
    )


def render_flat_kpi(label: str, value: str, sub: str, warn: bool = False) -> str:
    cls = "flat-kpi flat-kpi-warn" if warn else "flat-kpi"
    val_style = ' style="color:#ef4444;"' if warn else ""
    return _clean_html(
        f"""
        <div class="{cls}">
        <div class="flat-kpi-label">{label}</div>
        <div class="flat-kpi-val"{val_style}>{value}</div>
        <div class="flat-kpi-sub">{sub}</div>
        </div>
        """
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
        k_sel,
        cl_cmp,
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
            ("Dự báo 48 giờ (Hà Nội)", "Dự báo 48 giờ (Hà Nội)", ":material/schedule:"),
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

        # Ẩn bộ lọc lịch sử 2011-2012 khi ở trang Dự báo 48 giờ (vì không tác động trang này)
        if clean_page_name != "Dự báo 48 giờ (Hà Nội)":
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
        else:
            year_sel = "Tất cả"
            day_sel = "Tất cả"
            season_short = ["Đông", "Xuân", "Hè", "Thu"]
            weather_short = ["Quang đãng", "Nhiều mây", "Mưa / Tuyết"]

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

    if clean_page_name != "Dự báo 48 giờ (Hà Nội)":
        st.markdown(
            _clean_html(
                f"""
                <div class="adm-topbar">
                <div class="adm-breadcrumb">Workspace &nbsp;›&nbsp; <b>{clean_page_name}</b></div>
                <div class="adm-badge-top">Capital Bikeshare · {fmt_vi_int(len(df_f))} giờ được lọc</div>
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
    # PAGE 2: DỰ BÁO NHU CẦU 48 GIỜ TỚI TẠI HÀ NỘI
    # =========================================================================
    elif clean_page_name == "Dự báo 48 giờ (Hà Nội)":
        hdr_l, hdr_r = st.columns([4.2, 1.0])
        with hdr_l:
            st.markdown(
                "<h2 style='margin:0 0 4px 0; font-size:1.55rem; font-weight:700;'>"
                "Dự báo nhu cầu xe đạp 48 giờ tới</h2>",
                unsafe_allow_html=True,
            )
        with hdr_r:
            if st.button("Tải lại dữ liệu", icon=":material/refresh:", use_container_width=True, key="btn_refresh_hn"):
                get_hanoi_forecast_cached.clear()
                st.rerun()

        with st.spinner("Đang tải dữ liệu thời tiết và không khí Hà Nội..."):
            df_w48, cur_hn = get_hanoi_forecast_cached()

        w_live = cur_hn["weather_live"]
        aq_live = cur_hn["aq_live"]

        with st.expander("Tham số quy đổi & kịch bản vận hành", expanded=False):
            sc1, sc2, sc3 = st.columns(3)
            hn_fleet_size = sc1.slider(
                "Tổng số xe toàn thành phố (TNGo 2023: 1.000 xe)",
                min_value=500,
                max_value=3000,
                value=TNGO_HANOI_2023_FLEET,
                step=100,
            )
            hn_hourly_cap = sc2.slider(
                "Công suất đáp ứng tối đa (xe/giờ)",
                min_value=80,
                max_value=600,
                value=250,
                step=10,
            )
            apply_aqi_adj = sc3.toggle(
                "Giảm dự báo theo mức AQI (giả định của nhóm)",
                value=aq_live,
                disabled=not aq_live,
                key="hn_aqi_adj",
            )
            sc4, sc5, sc6 = st.columns(3)
            event_pct = sc4.slider(
                "Biến động nhu cầu sự kiện đột xuất (%)",
                min_value=-40,
                max_value=60,
                value=0,
                step=5,
            )
            avail_pct = sc5.slider(
                "Tỉ lệ đội xe sẵn sàng hoạt động (%)",
                min_value=50,
                max_value=100,
                value=100,
                step=5,
            )
            fare_vnd = sc6.number_input(
                "Giá vé bình quân / lượt (VNĐ, TNGo 5.000đ/30 phút)",
                min_value=1000,
                max_value=30000,
                value=5000,
                step=1000,
            )
            st.caption(
                f"Quy đổi tuyến tính theo số xe: mô hình huấn luyện trên Capital Bikeshare năm 2012 "
                f"(khoảng {fmt_vi_int(CAPITAL_BIKESHARE_2012_FLEET)} xe), nhân tỉ lệ "
                f"{fmt_vi_int(hn_fleet_size)} / {fmt_vi_int(CAPITAL_BIKESHARE_2012_FLEET)} "
                f"({hn_fleet_size / CAPITAL_BIKESHARE_2012_FLEET:.2f}) cho quy mô TNGo Hà Nội "
                f"(1.000 xe và 79 trạm theo công bố khai trương năm 2023). "
                "Hệ số giảm cầu theo AQI (0,96 / 0,88 / 0,76 / 0,62) là giả định của nhóm để thử nghiệm kịch bản."
            )

        scale_ratio = hn_fleet_size / CAPITAL_BIKESHARE_2012_FLEET
        eff_hourly_cap = int(round(hn_hourly_cap * avail_pct / 100.0))
        event_mult = 1.0 + event_pct / 100.0
        X_hn_48 = build_model_features_from_weather(df_w48)
        raw_cas = np.clip(rf_casual.predict(X_hn_48), 0, None) * scale_ratio * event_mult
        raw_reg = np.clip(rf_registered.predict(X_hn_48), 0, None) * scale_ratio * event_mult
        aqi_mult = df_w48["aqi_factor"].values if (apply_aqi_adj and aq_live) else np.ones(len(df_w48))

        df_fc = df_w48.copy()
        df_fc["is_holiday"] = X_hn_48["holiday"].values
        df_fc["workingday"] = X_hn_48["workingday"].values
        df_fc["day_kind"] = np.where(
            df_fc["is_holiday"] == 1,
            "Ngày lễ",
            np.where(df_fc["workingday"] == 1, "Ngày làm việc", "Cuối tuần"),
        )
        df_fc["pred_casual"] = np.round(raw_cas * aqi_mult, 0).astype(int)
        df_fc["pred_registered"] = np.round(raw_reg * aqi_mult, 0).astype(int)
        df_fc["pred_total"] = df_fc["pred_casual"] + df_fc["pred_registered"]

        # Tính số xe đã được người dùng lập phiếu bổ sung trong phiên làm việc
        if "hn_dispatch_tickets" not in st.session_state:
            st.session_state["hn_dispatch_tickets"] = []
        added_by_slot: dict[str, int] = {}
        for tk in st.session_state["hn_dispatch_tickets"]:
            added_by_slot[tk["slot"]] = added_by_slot.get(tk["slot"], 0) + int(tk["qty"])

        df_fc["slot_label"] = df_fc["datetime"].dt.strftime("%d/%m %H:%M")
        df_fc["xe_bo_sung"] = df_fc["slot_label"].map(lambda s: added_by_slot.get(s, 0))
        df_fc["eff_cap"] = eff_hourly_cap + df_fc["xe_bo_sung"]
        df_fc["shortage_raw"] = np.maximum(df_fc["pred_total"] - eff_hourly_cap, 0)
        df_fc["shortage"] = np.maximum(df_fc["pred_total"] - df_fc["eff_cap"], 0)
        hn_peak_thr = mod_sum["split_info"]["peak_threshold_train_q75"] * scale_ratio

        # Tách riêng cột Điều xe (ưu tiên nhu cầu thực) và cột Cảnh báo môi trường
        def _dispatch_action(row):
            hr_v = row["datetime"].hour
            if row["shortage"] > 0:
                return f"Thiếu {int(row['shortage'])} xe"
            if row["pred_total"] >= hn_peak_thr:
                return "Cao điểm"
            if (hr_v <= 5 or hr_v >= 22) and row["pred_total"] <= max(25, int(hn_peak_thr * 0.25)):
                return "Bảo dưỡng đêm"
            return "Bình thường"

        def _env_warning(row):
            parts = []
            if row["weathersit_clean"] >= 3 or row["rain_prob"] >= 60:
                parts.append(f"Mưa ({int(round(row['rain_prob']))}%)")
            if pd.notna(row["us_aqi"]) and row["us_aqi"] >= 151:
                parts.append(f"AQI {int(round(row['us_aqi']))} ({row['aqi_label']})")
            return ", ".join(parts) if parts else "—"

        df_fc["dieu_xe"] = df_fc.apply(_dispatch_action, axis=1)
        df_fc["canh_bao_mt"] = df_fc.apply(_env_warning, axis=1)

        # Câu kết luận ngắn đặt ngay đầu trang (tự cập nhật khi người dùng lập phiếu điều xe)
        short_df = df_fc[df_fc["shortage"] > 0]
        peak_row = df_fc.loc[int(df_fc["pred_total"].idxmax())]
        if not short_df.empty:
            worst_row = short_df.loc[int(short_df["shortage"].idxmax())]
            lead_msg = (
                f"{worst_row['datetime'].strftime('%Hh ngày %d/%m')} còn thiếu {fmt_vi_int(worst_row['shortage'])} xe "
                f"(dự báo {fmt_vi_int(worst_row['pred_total'])} lượt/giờ). "
                f"Tổng cộng {len(short_df)} khung giờ vượt công suất {fmt_vi_int(eff_hourly_cap)} xe/giờ trong 48 giờ tới."
            )
            lead_warn = True
        else:
            lead_msg = (
                f"48 giờ tới đáp ứng đủ công suất {fmt_vi_int(eff_hourly_cap)} xe/giờ. "
                f"Mức cao nhất rơi vào {peak_row['datetime'].strftime('%Hh ngày %d/%m')} "
                f"với {fmt_vi_int(peak_row['pred_total'])} lượt/giờ."
            )
            lead_warn = False

        lead_cls = "lead-box lead-box-warn" if lead_warn else "lead-box"
        st.markdown(f'<div class="{lead_cls}">{lead_msg}</div>', unsafe_allow_html=True)

        # Dòng trạng thái nguồn dữ liệu trung thực
        if w_live and aq_live:
            src_note = f"Nguồn dữ liệu: Open-Meteo (Hà Nội), cập nhật lúc {cur_hn['time_display']}."
        elif w_live and not aq_live:
            src_note = (
                f"Nguồn dữ liệu: thời tiết Hà Nội từ Open-Meteo lúc {cur_hn['time_display']}. "
                "API không khí không phản hồi nên không hiển thị AQI."
            )
        else:
            src_note = (
                f"Dữ liệu mô phỏng (ngoại tuyến) tạo lúc {cur_hn['time_display']} "
                "do máy không kết nối được tới Open-Meteo."
            )
        st.caption(src_note)

        # 4 ô chỉ số nền phẳng, không emoji, không glow
        now_row = df_fc.iloc[0]
        aqi_val_txt = f"{cur_hn['us_aqi']} AQI" if aq_live and cur_hn["us_aqi"] is not None else "Chưa có"
        aqi_sub_txt = (
            f"{cur_hn['aqi_label']}, PM2.5 đạt {cur_hn['pm2_5']:.1f} µg/m³"
            if aq_live and cur_hn["pm2_5"] is not None
            else "Không lấy được dữ liệu từ API không khí"
        )
        aqi_is_warn = bool(aq_live and cur_hn["us_aqi"] is not None and cur_hn["us_aqi"] >= 151)

        hk1, hk2, hk3, hk4 = st.columns(4)
        with hk1:
            st.markdown(
                render_flat_kpi(
                    "Thời tiết hiện tại",
                    f"{cur_hn['temp_c']:.1f} °C",
                    f"{cur_hn['weather_label']}, ẩm {int(round(cur_hn['hum_pct']))}%, gió {cur_hn['windspeed_kmh']:.1f} km/h",
                ),
                unsafe_allow_html=True,
            )
        with hk2:
            st.markdown(
                render_flat_kpi(
                    "Chất lượng không khí",
                    aqi_val_txt,
                    aqi_sub_txt,
                    warn=aqi_is_warn,
                ),
                unsafe_allow_html=True,
            )
        with hk3:
            st.markdown(
                render_flat_kpi(
                    "Dự báo giờ hiện tại",
                    f"{fmt_vi_int(now_row['pred_total'])} lượt",
                    f"Đi làm {fmt_vi_int(now_row['pred_registered'])}, vãng lai {fmt_vi_int(now_row['pred_casual'])} ({now_row['day_kind'].lower()})",
                    warn=bool(now_row["shortage"] > 0),
                ),
                unsafe_allow_html=True,
            )
        with hk4:
            st.markdown(
                render_flat_kpi(
                    "Giờ đỉnh 48 giờ tới",
                    f"{fmt_vi_int(peak_row['pred_total'])} lượt",
                    f"Lúc {peak_row['datetime'].strftime('%Hh ngày %d/%m')}, {peak_row['dieu_xe'].lower()}",
                    warn=bool(peak_row["shortage"] > 0),
                ),
                unsafe_allow_html=True,
            )

        data_tag = "" if w_live else " (dữ liệu mô phỏng)"
        hn_t0, hn_t1, hn_t2, hn_t3 = st.tabs(
            ["Bản đồ điều phối", "Biểu đồ 48 giờ", "Lịch điều xe", "Lập phiếu điều xe"]
        )

        with hn_t0:
            slot_list = df_fc["slot_label"].tolist()
            default_map_slot = (
                short_df.iloc[0]["slot_label"]
                if not short_df.empty
                else peak_row["slot_label"]
            )
            mc1, mc2 = st.columns([3.0, 1.2])
            with mc1:
                sel_map_slot = st.select_slider(
                    "Chọn khung giờ xem trên bản đồ (48 giờ tới)",
                    options=slot_list,
                    value=default_map_slot,
                    key="hn_map_slot_slider",
                )
            with mc2:
                st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                show_map_routes = st.checkbox("Hiện tuyến điều xe (≤ 6 km)", value=True, key="hn_show_map_routes")

            slot_row = df_fc[df_fc["slot_label"] == sel_map_slot].iloc[0]

            # Tổng hợp số xe đã điều bổ sung riêng cho từng trạm tại khung giờ đang xem
            st_added_for_slot: dict[str, int] = {}
            for tk in st.session_state["hn_dispatch_tickets"]:
                if tk["slot"] == sel_map_slot:
                    st_added_for_slot[tk["area"]] = st_added_for_slot.get(tk["area"], 0) + int(tk["qty"])

            df_map_st = allocate_hanoi_stations_for_hour(
                pred_reg=float(slot_row["pred_registered"]),
                pred_cas=float(slot_row["pred_casual"]),
                eff_hourly_cap=eff_hourly_cap,
                station_added_map=st_added_for_slot,
            )
            routes_tbl, map_routes = build_hanoi_map_routes(df_map_st, max_routes=5, max_km=6.0)

            st.caption(
                f"Khung giờ {sel_map_slot} ({slot_row['day_kind']}, {slot_row['temp_c']:.1f} °C, "
                f"tổng dự báo {fmt_vi_int(slot_row['pred_total'])} lượt). "
                "Phân bổ theo 15 điểm trạm tiêu biểu dựa trên trọng số khu vực đi làm và vãng lai "
                "(mô phỏng từ tổng dự báo vì TNGo chưa mở API trạm trực tiếp)."
            )

            map_col, ctrl_col = st.columns([1.65, 1.0])
            with map_col:
                fig_hn_map = px.scatter_map(
                    df_map_st,
                    lat="lat",
                    lon="lon",
                    color="trang_thai",
                    size="marker_size",
                    size_max=18,
                    zoom=12.1,
                    center=dict(lat=HANOI_LAT, lon=HANOI_LON - 0.02),
                    hover_name="name",
                    custom_data=["name"],
                    hover_data={
                        "district": True,
                        "zone": True,
                        "tong_cung": True,
                        "cau_du_bao": True,
                        "thieu_xe": True,
                        "du_xe": True,
                        "lat": False,
                        "lon": False,
                        "marker_size": False,
                    },
                    labels={
                        "trang_thai": "Trạng thái",
                        "district": "Quận",
                        "zone": "Đặc thù",
                        "tong_cung": "Xe hiện có",
                        "cau_du_bao": "Cầu dự báo",
                        "thieu_xe": "Thiếu xe",
                        "du_xe": "Dư xe",
                    },
                    color_discrete_map={
                        "Thiếu nhiều xe": "#ef4444",
                        "Thiếu nhẹ": "#f59e0b",
                        "Cân bằng": "#10b981",
                        "Đang dư xe (Nguồn rút)": "#3b82f6",
                    },
                    map_style="carto-darkmatter" if t["is_dark"] else "open-street-map",
                    title=f"Bản đồ phân bổ 15 điểm trạm Hà Nội lúc {sel_map_slot}",
                )

                if show_map_routes and map_routes:
                    rlats, rlons, rtxts = [], [], []
                    for rt in map_routes:
                        rlats.extend([rt["src_lat"], rt["dst_lat"], None])
                        rlons.extend([rt["src_lon"], rt["dst_lon"], None])
                        rtxts.extend(
                            [
                                f"{rt['route_id']}: Lấy {rt['qty']} xe từ {rt['src_name']} → {rt['dst_name']} ({rt['dist_km']} km)",
                                f"{rt['route_id']}: Giao {rt['qty']} xe tới {rt['dst_name']} ({rt['dist_km']} km)",
                                "",
                            ]
                        )
                    fig_hn_map.add_trace(
                        go.Scattermap(
                            lat=rlats,
                            lon=rlons,
                            mode="lines+markers",
                            name="Tuyến điều xe đề xuất",
                            line=dict(width=3.0, color="#38bdf8"),
                            marker=dict(size=7, color="#38bdf8"),
                            text=rtxts,
                            hoverinfo="text",
                        )
                    )

                fig_hn_map.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Inter, sans-serif", color=t["text_primary"], size=13),
                    title=dict(font=dict(color=t["text_primary"], size=15), x=0.01, y=0.98),
                    margin=dict(l=0, r=0, t=42, b=0),
                    height=470,
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=0.01,
                        xanchor="left",
                        x=0.01,
                        bgcolor="rgba(15,20,34,0.82)" if t["is_dark"] else "rgba(255,255,255,0.92)",
                        bordercolor=t["card_border"],
                        borderwidth=1,
                        font=dict(color=t["text_primary"], size=12),
                    ),
                )
                map_ev = st.plotly_chart(
                    fig_hn_map,
                    use_container_width=True,
                    on_select="rerun",
                    selection_mode="points",
                    key="hn_interactive_map",
                )

            # Xác định trạm đang chọn (ưu tiên click trực tiếp trên bản đồ)
            clicked_st_name = None
            if map_ev and hasattr(map_ev, "selection") and map_ev.selection and map_ev.selection.points:
                pt0 = map_ev.selection.points[0]
                if "customdata" in pt0 and pt0["customdata"]:
                    clicked_st_name = pt0["customdata"][0]

            with ctrl_col:
                st.markdown("**Kiểm tra & thao tác tại trạm**")
                st_names = df_map_st["name"].tolist()
                default_st_idx = (
                    st_names.index(clicked_st_name)
                    if clicked_st_name in st_names
                    else int(df_map_st["thieu_xe"].idxmax())
                )
                sel_st_name = st.selectbox(
                    "Chọn trạm (hoặc bấm trực tiếp chấm trên bản đồ)",
                    options=st_names,
                    index=default_st_idx,
                    key="hn_map_station_sel",
                )
                st_cur = df_map_st[df_map_st["name"] == sel_st_name].iloc[0]

                st.markdown(
                    render_flat_kpi(
                        f"{st_cur['name']} ({st_cur['district']})",
                        f"Thiếu {int(st_cur['thieu_xe'])} xe" if st_cur["thieu_xe"] > 0 else f"Dư {int(st_cur['du_xe'])} xe",
                        f"Đặc thù: {st_cur['zone']} · Hiện có {int(st_cur['tong_cung'])} xe "
                        f"(đã bổ sung {int(st_cur['xe_bo_sung'])}) · Cầu dự báo {int(st_cur['cau_du_bao'])} lượt "
                        f"(đi làm {int(st_cur['cau_di_lam'])}, vãng lai {int(st_cur['cau_vang_lai'])})",
                        warn=bool(st_cur["thieu_xe"] > 0),
                    ),
                    unsafe_allow_html=True,
                )

                b_qty = st.number_input(
                    "Số xe điều bổ sung cho trạm này",
                    min_value=2,
                    max_value=100,
                    value=max(int(st_cur["thieu_xe"]), 6),
                    step=2,
                    key="hn_map_add_qty",
                )
                if st.button(
                    "Điều xe ngay cho trạm đang chọn",
                    icon=":material/local_shipping:",
                    use_container_width=True,
                    key="btn_dispatch_one_station",
                ):
                    st.session_state["hn_dispatch_tickets"].append(
                        {
                            "slot": sel_map_slot,
                            "area": sel_st_name,
                            "qty": int(b_qty),
                            "team": "Tổ xe tải 1",
                            "note": f"Tạo từ bản đồ ({st_cur['district']})",
                        }
                    )
                    st.rerun()

                if not routes_tbl.empty:
                    if st.button(
                        f"Áp dụng cả {len(routes_tbl)} tuyến đề xuất cho giờ {sel_map_slot}",
                        icon=":material/bolt:",
                        use_container_width=True,
                        key="btn_apply_all_routes",
                    ):
                        for idx_r, rr in routes_tbl.iterrows():
                            st.session_state["hn_dispatch_tickets"].append(
                                {
                                    "slot": sel_map_slot,
                                    "area": rr["Trạm nhận xe"],
                                    "qty": int(rr["Số xe chuyển"]),
                                    "team": f"Tổ xe tải {(idx_r % 2) + 1}",
                                    "note": f"Lấy từ {rr['Trạm lấy xe']} ({rr['Khoảng cách (km)']} km)",
                                }
                            )
                        st.rerun()

                near_surplus = find_nearest_surplus_stations(df_map_st, sel_st_name, top_n=3)
                if not near_surplus.empty:
                    st.markdown("**Trạm lân cận còn dư xe (gợi ý nguồn rút)**")
                    st.markdown(render_plain_table(near_surplus), unsafe_allow_html=True)

            if not routes_tbl.empty:
                st.markdown(f"**Tuyến xe tải đề xuất lúc {sel_map_slot} (bán kính ≤ 6 km)**")
                st.markdown(render_plain_table(routes_tbl), unsafe_allow_html=True)
            else:
                st.caption(f"Lúc {sel_map_slot}, các điểm trạm trên bản đồ đều đủ xe so với cầu dự báo.")

        with hn_t1:
            # Biểu đồ 1: Dự báo lượt thuê 48 giờ (không ghép trục phụ để tránh số lẻ rối mắt)
            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Bar(
                    x=df_fc["datetime"],
                    y=df_fc["pred_registered"],
                    name="Khách đi làm",
                    marker_color="#3b82f6",
                )
            )
            fig_fc.add_trace(
                go.Bar(
                    x=df_fc["datetime"],
                    y=df_fc["pred_casual"],
                    name="Khách vãng lai",
                    marker_color="#f59e0b",
                )
            )
            fig_fc.add_hline(
                y=eff_hourly_cap,
                line_dash="dash",
                line_color="#ef4444",
                line_width=2,
                annotation_text=f"Công suất {fmt_vi_int(eff_hourly_cap)} xe/giờ",
                annotation_position="top left",
            )
            fig_fc.update_layout(
                barmode="stack",
                title=f"Lượt thuê dự báo theo giờ với quy mô {fmt_vi_int(hn_fleet_size)} xe{data_tag}",
                xaxis=dict(tickformat="%Hh %d/%m", title="Thời gian"),
                yaxis=dict(title="Lượt thuê / giờ"),
            )
            fig_fc = style_plotly(fig_fc, t, height=340)
            fig_fc.update_layout(
                margin=dict(l=20, r=20, t=48, b=64),
                legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="left", x=0),
            )
            st.plotly_chart(fig_fc, use_container_width=True)

            # Biểu đồ 2 & 3 tách riêng Nhiệt độ và Xác suất mưa
            w_c1, w_c2 = st.columns(2)
            with w_c1:
                fig_temp = go.Figure()
                fig_temp.add_trace(
                    go.Scatter(
                        x=df_fc["datetime"],
                        y=df_fc["temp_c"],
                        mode="lines",
                        name="Nhiệt độ (°C)",
                        line=dict(color="#10b981", width=2.2),
                    )
                )
                fig_temp.update_layout(
                    title=f"Nhiệt độ 48 giờ tới{data_tag}",
                    xaxis=dict(tickformat="%Hh %d/%m", title="Thời gian"),
                    yaxis=dict(title="Nhiệt độ (°C)", dtick=2),
                    showlegend=False,
                )
                st.plotly_chart(style_plotly(fig_temp, t, height=280), use_container_width=True)

            with w_c2:
                fig_rain = go.Figure()
                fig_rain.add_trace(
                    go.Bar(
                        x=df_fc["datetime"],
                        y=df_fc["rain_prob"],
                        name="Xác suất mưa (%)",
                        marker_color="#60a5fa",
                    )
                )
                fig_rain.update_layout(
                    title=f"Xác suất mưa 48 giờ tới{data_tag}",
                    xaxis=dict(tickformat="%Hh %d/%m", title="Thời gian"),
                    yaxis=dict(title="Xác suất mưa (%)", range=[0, 100], dtick=20),
                    showlegend=False,
                )
                st.plotly_chart(style_plotly(fig_rain, t, height=280), use_container_width=True)

            # Biểu đồ 4: Chỉ vẽ khi API không khí trả dữ liệu thật
            if aq_live:
                fig_aq = go.Figure()
                fig_aq.add_trace(
                    go.Scatter(
                        x=df_fc["datetime"],
                        y=df_fc["us_aqi"],
                        mode="lines",
                        name="US AQI",
                        line=dict(color="#ef4444", width=2.2),
                    )
                )
                fig_aq.add_trace(
                    go.Scatter(
                        x=df_fc["datetime"],
                        y=df_fc["pm2_5"],
                        mode="lines",
                        name="PM2.5 (µg/m³)",
                        line=dict(color="#f59e0b", width=1.8, dash="dot"),
                    )
                )
                fig_aq.add_hline(
                    y=150,
                    line_dash="dash",
                    line_color="#ef4444",
                    annotation_text="Ngưỡng AQI 150 (Xấu)",
                )
                fig_aq.update_layout(
                    title="Diễn biến US AQI và bụi mịn PM2.5 trong 48 giờ tới",
                    xaxis=dict(tickformat="%Hh %d/%m", title="Thời gian"),
                    yaxis=dict(title="Giá trị"),
                )
                fig_aq = style_plotly(fig_aq, t, height=290)
                fig_aq.update_layout(
                    margin=dict(l=20, r=20, t=48, b=64),
                    legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
                )
                st.plotly_chart(fig_aq, use_container_width=True)

        with hn_t2:
            # Tóm tắt hành động sinh trực tiếp từ dữ liệu 48 giờ tới (không viết cứng)
            summary_rows = []
            if not short_df.empty:
                hrs_short = ", ".join(short_df["datetime"].dt.strftime("%Hh (%d/%m)").tolist()[:6])
                if len(short_df) > 6:
                    hrs_short += f" và {len(short_df) - 6} giờ khác"
                summary_rows.append(
                    (
                        hrs_short,
                        "Khu văn phòng, ga Metro, trường đại học",
                        f"Bổ sung tối thiểu {fmt_vi_int(short_df['shortage'].max())} xe trước khung giờ thiếu",
                    )
                )
            else:
                summary_rows.append(
                    (
                        peak_row["datetime"].strftime("%Hh ngày %d/%m"),
                        "Toàn mạng lưới",
                        f"Đủ công suất; theo dõi giờ đỉnh {fmt_vi_int(peak_row['pred_total'])} lượt",
                    )
                )

            maint_df = df_fc[df_fc["dieu_xe"] == "Bảo dưỡng đêm"]
            if not maint_df.empty:
                summary_rows.append(
                    (
                        f"{len(maint_df)} khung giờ đêm (0h–5h, 22h–23h)",
                        "Kho bảo dưỡng và trạm tập kết",
                        "Gom xe hỏng, kiểm tra phanh và phân bổ lại trước sáng hôm sau",
                    )
                )

            env_df = df_fc[df_fc["canh_bao_mt"] != "—"]
            if not env_df.empty:
                summary_rows.append(
                    (
                        f"{len(env_df)} khung giờ có mưa hoặc AQI xấu",
                        "Toàn thành phố",
                        "Gửi cảnh báo thời tiết/không khí trên ứng dụng, giảm xe chờ ngoài trời",
                    )
                )

            st.markdown("**Tóm tắt việc cần làm**")
            st.markdown(
                render_plain_table(pd.DataFrame(summary_rows, columns=["Khung giờ", "Khu vực", "Việc cần làm"])),
                unsafe_allow_html=True,
            )

            only_act = st.checkbox(
                "Chỉ hiện các khung giờ có biến động hoặc cảnh báo",
                value=True,
                key="hn_only_action",
            )
            fc_disp = (
                df_fc[(df_fc["dieu_xe"] != "Bình thường") | (df_fc["canh_bao_mt"] != "—")]
                if only_act
                else df_fc
            )
            fc_tbl = fc_disp[
                ["datetime", "day_kind", "temp_c", "pred_registered", "pred_casual", "pred_total", "dieu_xe", "canh_bao_mt"]
            ].copy()
            fc_tbl["datetime"] = fc_tbl["datetime"].dt.strftime("%d/%m %H:%M")
            fc_tbl["temp_c"] = fc_tbl["temp_c"].round(1)
            fc_tbl.columns = [
                "Thời điểm",
                "Loại ngày",
                "Nhiệt độ (°C)",
                "Đi làm",
                "Vãng lai",
                "Tổng dự báo",
                "Điều xe",
                "Cảnh báo môi trường",
            ]
            fc_l, fc_r = st.columns([3.2, 1.0])
            fc_l.markdown(f"**Chi tiết {len(fc_tbl)} khung giờ**")
            fc_r.download_button(
                "Tải lịch điều xe (.csv)",
                data=fc_tbl.to_csv(index=False).encode("utf-8-sig"),
                file_name="lich_dieu_xe_48h_ha_noi.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.markdown(render_plain_table(fc_tbl), unsafe_allow_html=True)

        with hn_t3:
            # Tác động thực tế của các phiếu điều xe người dùng đã lập
            raw_lost_trips = int(df_fc["shortage_raw"].sum())
            rem_lost_trips = int(df_fc["shortage"].sum())
            saved_trips = max(raw_lost_trips - rem_lost_trips, 0)
            saved_rev = saved_trips * int(fare_vnd)

            tk_k1, tk_k2, tk_k3 = st.columns(3)
            with tk_k1:
                st.markdown(
                    render_flat_kpi(
                        "Số phiếu đã lập",
                        f"{len(st.session_state['hn_dispatch_tickets'])} phiếu",
                        f"Tổng {fmt_vi_int(sum(int(x['qty']) for x in st.session_state['hn_dispatch_tickets']))} lượt xe đã điều bổ sung",
                    ),
                    unsafe_allow_html=True,
                )
            with tk_k2:
                st.markdown(
                    render_flat_kpi(
                        "Lượt thuê giữ lại được",
                        f"{fmt_vi_int(saved_trips)} lượt",
                        f"Giảm thiếu từ {fmt_vi_int(raw_lost_trips)} xuống {fmt_vi_int(rem_lost_trips)} lượt",
                        warn=bool(rem_lost_trips > 0),
                    ),
                    unsafe_allow_html=True,
                )
            with tk_k3:
                st.markdown(
                    render_flat_kpi(
                        "Doanh thu giữ lại ước tính",
                        f"{fmt_vi_int(saved_rev)} đ",
                        f"Tính theo giá bình quân {fmt_vi_int(fare_vnd)} đ/lượt",
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown("**Tạo phiếu điều xe cho ca trực**")
            slot_options = df_fc["slot_label"].tolist()
            default_slot_idx = (
                slot_options.index(short_df.iloc[0]["slot_label"])
                if not short_df.empty
                else int(df_fc["pred_total"].idxmax())
            )
            with st.form("form_dispatch_ticket", clear_on_submit=False):
                f1, f2, f3, f4 = st.columns([1.2, 1.5, 0.9, 1.1])
                tk_slot = f1.selectbox("Khung giờ cần bổ sung", options=slot_options, index=default_slot_idx)
                tk_area = f2.selectbox(
                    "Khu vực nhận xe",
                    options=[
                        "Ga Metro Cát Linh – Cầu Giấy",
                        "Cụm ĐH Điện Lực – Hoàng Quốc Việt",
                        "Hoàn Kiếm – Hồ Gươm",
                        "Trục ven Hồ Tây",
                        "Đống Đa – Hai Bà Trưng",
                    ],
                )
                sel_short = int(df_fc.loc[df_fc["slot_label"] == tk_slot, "shortage"].iloc[0])
                tk_qty = f3.number_input(
                    "Số xe bổ sung",
                    min_value=5,
                    max_value=500,
                    value=max(sel_short, 20),
                    step=5,
                )
                tk_team = f4.selectbox("Tổ phụ trách", options=["Tổ xe tải 1", "Tổ xe tải 2", "Tổ kỹ thuật"])
                tk_note = st.text_input("Ghi chú điều phối (tùy chọn)", placeholder="Ví dụ: ưu tiên bổ sung trước 15 phút")
                submitted = st.form_submit_button("Thêm vào phiếu ca trực", use_container_width=False)
                if submitted:
                    st.session_state["hn_dispatch_tickets"].append(
                        {
                            "slot": tk_slot,
                            "area": tk_area,
                            "qty": int(tk_qty),
                            "team": tk_team,
                            "note": tk_note.strip() or "—",
                        }
                    )
                    st.rerun()

            if st.session_state["hn_dispatch_tickets"]:
                tk_df = pd.DataFrame(st.session_state["hn_dispatch_tickets"])
                tk_df.columns = ["Khung giờ", "Khu vực nhận xe", "Số xe bổ sung", "Tổ phụ trách", "Ghi chú"]
                act1, act2, act3 = st.columns([2.4, 1.0, 0.8])
                act1.markdown(f"**Danh sách phiếu đã giao ({len(tk_df)} lệnh)**")
                act2.download_button(
                    "Xuất phiếu ca trực (.csv)",
                    data=tk_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="phieu_dieu_xe_ca_truc_ha_noi.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                if act3.button("Xóa tất cả", use_container_width=True, key="btn_clear_tickets"):
                    st.session_state["hn_dispatch_tickets"] = []
                    st.rerun()
                st.markdown(render_plain_table(tk_df), unsafe_allow_html=True)
            else:
                st.caption("Chưa có phiếu điều xe nào. Chọn khung giờ thiếu xe ở trên rồi bấm Thêm vào phiếu ca trực.")

    # =========================================================================
    # PAGE 3: BIỂU ĐỒ & THỜI TIẾT (CÂU HỎI 1)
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

        # Nâng cao D2: Ma trận tương quan + Boxplot phân phối & Calendar Heatmap
        eda_t1, eda_t2 = st.tabs(["Tương quan & Phân phối (Boxplot)", "Lịch Calendar Heatmap 365 ngày"])
        with eda_t1:
            e1, e2 = st.columns(2)
            with e1:
                corr_cols = ["temp_c", "hum_pct", "windspeed_kmh", "casual", "registered", "cnt"]
                corr_labels = ["Nhiệt độ", "Độ ẩm", "Tốc độ gió", "Vãng lai", "Đăng ký", "Tổng thuê"]
                corr_mat = df_f[corr_cols].corr().round(2)
                corr_mat.index = corr_labels
                corr_mat.columns = corr_labels
                fig_corr = px.imshow(
                    corr_mat,
                    text_auto=True,
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title="Nhiệt độ tương quan dương mạnh (+0.40); độ ẩm tương quan âm (-0.32)",
                )
                st.plotly_chart(style_plotly(fig_corr, t, height=370), use_container_width=True)
            with e2:
                fig_box = px.box(
                    df_f,
                    x="season_label",
                    y="cnt",
                    color="weather_label",
                    title="Phân phối lượt thuê lệch phải mạnh, giảm sâu khi thời tiết mưa/tuyết",
                    labels={"season_label": "Mùa", "cnt": "Lượt thuê/giờ", "weather_label": "Thời tiết"},
                )
                st.plotly_chart(style_plotly(fig_box, t, height=370), use_container_width=True)

        with eda_t2:
            cal_yr = st.radio("Chọn năm hiển thị lịch ngày", options=[2012, 2011], horizontal=True, key="cal_yr_sel")
            cal_sub = ts_daily[ts_daily["dteday"].dt.year == cal_yr].copy()
            cal_sub["month"] = cal_sub["dteday"].dt.month
            cal_sub["day"] = cal_sub["dteday"].dt.day
            cal_piv = cal_sub.pivot_table(index="month", columns="day", values="cnt", aggfunc="sum")
            cal_piv.index = [f"Tháng {m}" for m in cal_piv.index]
            fig_cal = px.imshow(
                cal_piv,
                color_continuous_scale="YlGnBu",
                aspect="auto",
                title=f"Bản đồ lịch lượt thuê từng ngày năm {cal_yr} (rõ mùa cao điểm Hè–Thu & ngày bão tụt sâu)",
                labels={"x": "Ngày trong tháng", "y": "Tháng", "color": "Tổng lượt/ngày"},
            )
            st.plotly_chart(style_plotly(fig_cal, t, height=400), use_container_width=True)

    # =========================================================================
    # PAGE 4: DỰ BÁO WHAT-IF, ĐIỀU PHỐI ĐỘI XE & PHÂN TÍCH MÔ HÌNH (D4b)
    # =========================================================================
    elif clean_page_name == "Dự báo What-If":
        st.markdown(
            _clean_html(
                """
                <div class="adm-card-eyebrow">WHAT-IF & FLEET SIMULATOR · RANDOM FOREST TÁCH CASUAL + REGISTERED</div>
                <div class="adm-card-title">Mô phỏng dự báo 24 giờ, cảnh báo thiếu xe & đánh giá chuyên sâu mô hình</div>
                """
            ),
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        sim_hr = m1.slider("Giờ đang xét", 0, 23, 17)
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

        fleet_cap = st.slider(
            "Công suất đội xe sẵn sàng điều phối (xe/giờ) — Mô phỏng ngưỡng thiếu xe (Prescriptive D6)",
            min_value=150,
            max_value=900,
            value=450,
            step=25,
        )

        sim_mnth = {1: 2, 2: 5, 3: 8, 4: 11}[sim_season]
        sim_wd = 3 if sim_work == 1 else 6
        sim_24h = pd.DataFrame(
            [
                {
                    "yr": 1 if sim_yr == 2012 else 0,
                    "temp_c": sim_temp,
                    "hum_pct": sim_hum,
                    "windspeed_kmh": sim_wind,
                    "hr_sin": np.sin(2 * np.pi * h / 24.0),
                    "hr_cos": np.cos(2 * np.pi * h / 24.0),
                    "mnth_sin": np.sin(2 * np.pi * sim_mnth / 12.0),
                    "mnth_cos": np.cos(2 * np.pi * sim_mnth / 12.0),
                    "weekday_sin": np.sin(2 * np.pi * sim_wd / 7.0),
                    "weekday_cos": np.cos(2 * np.pi * sim_wd / 7.0),
                    "hr": h,
                    "season": sim_season,
                    "holiday": 0,
                    "workingday": sim_work,
                    "weathersit_clean": sim_weather,
                }
                for h in range(24)
            ]
        )

        pred_cas_24 = np.clip(rf_casual.predict(sim_24h), 0, None)
        pred_reg_24 = np.clip(rf_registered.predict(sim_24h), 0, None)
        pred_tot_24 = pred_cas_24 + pred_reg_24

        p_cas = float(pred_cas_24[sim_hr])
        p_reg = float(pred_reg_24[sim_hr])
        p_tot = float(pred_tot_24[sim_hr])
        peak_thr = mod_sum["split_info"]["peak_threshold_train_q75"]
        is_hi = p_tot >= peak_thr
        shortage_24 = np.maximum(pred_tot_24 - fleet_cap, 0)
        n_short_hrs = int((shortage_24 > 0).sum())
        max_short = float(shortage_24.max())

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.markdown(
                render_kpi_card(
                    f"Dự báo lúc {sim_hr:02d}:00",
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
                    f"Tổng cả ngày: <b>{pred_reg_24.sum():,.0f}</b> lượt",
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
                    f"Tổng cả ngày: <b>{pred_cas_24.sum():,.0f}</b> lượt",
                    t["glow_green"],
                ),
                unsafe_allow_html=True,
            )
        with r4:
            st.markdown(
                render_kpi_card(
                    "Cảnh báo thiếu xe",
                    f"{n_short_hrs}",
                    "giờ/ngày",
                    f"Thiếu max {max_short:.0f} xe" if n_short_hrs > 0 else "Đủ công suất",
                    "#ef4444" if n_short_hrs > 0 else "#10b981",
                    "rgba(239,68,68,0.15)" if n_short_hrs > 0 else "rgba(16,185,129,0.15)",
                    "🚨" if n_short_hrs > 0 else "✅",
                    "rgba(239,68,68,0.15)" if n_short_hrs > 0 else "rgba(16,185,129,0.15)",
                    f"Nguy cơ mất <b>{shortage_24.sum():.0f}</b> lượt/ngày (Ngưỡng {fleet_cap} xe/h)",
                    t["glow_red"] if n_short_hrs > 0 else t["glow_green"],
                ),
                unsafe_allow_html=True,
            )

        hrs_arr = np.arange(24)
        fig_24 = go.Figure()
        fig_24.add_trace(
            go.Bar(
                x=hrs_arr,
                y=pred_reg_24,
                name="Khách đăng ký (dự báo)",
                marker_color="rgba(59,130,246,0.75)",
            )
        )
        fig_24.add_trace(
            go.Bar(
                x=hrs_arr,
                y=pred_cas_24,
                name="Khách vãng lai (dự báo)",
                marker_color="rgba(245,158,11,0.82)",
            )
        )
        fig_24.add_hline(
            y=fleet_cap,
            line_dash="dash",
            line_color="#ef4444",
            line_width=2.2,
            annotation_text=f"Công suất đội xe ({fleet_cap} xe/h)",
            annotation_position="top left",
        )
        fig_24.add_vline(
            x=sim_hr,
            line_dash="dot",
            line_color="#10b981",
            line_width=2,
            annotation_text=f"Giờ đang xét ({sim_hr:02d}h)",
        )
        fig_24.update_layout(
            barmode="stack",
            title=f"Đường cong dự báo 24 giờ ({sim_temp:.1f}°C, ẩm {sim_hum:.0f}%) — Cần bổ sung tối thiểu {max_short:.0f} xe trước giờ đỉnh",
            xaxis_title="Giờ trong ngày (0–23h)",
            yaxis_title="Lượt thuê dự báo (xe/giờ)",
            xaxis=dict(dtick=1),
        )
        st.plotly_chart(style_plotly(fig_24, t, height=340), use_container_width=True)

        mt1, mt2, mt3, mt4 = st.tabs(
            [
                "So sánh Mô hình & Thực tế vs Dự báo",
                "Phân tích Lỗi (Residual Analysis)",
                "Tầm quan trọng Đặc trưng (Feature Importance)",
                "Phân lớp Cao điểm (ROC, PR & Confusion Matrix)",
            ]
        )

        with mt1:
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

            p_c1, p_c2 = st.columns([1.2, 2.0])
            n_days_view = p_c1.slider("Số ngày kiểm thử hiển thị", 3, 45, 10, key="test_days_view")
            show_models = p_c2.multiselect(
                "Chọn đường dự báo để đối chiếu",
                options=["RF tách Casual + Reg", "RF dự báo trực tiếp", "Ridge Regression"],
                default=["RF tách Casual + Reg", "Ridge Regression"],
            )
            sample_plot = test_pred.iloc[: 24 * n_days_view]
            fig_pred = go.Figure()
            fig_pred.add_trace(
                go.Scatter(
                    x=sample_plot["datetime"],
                    y=sample_plot["cnt"],
                    name="Thực tế",
                    line=dict(color="#3b82f6", width=2.2),
                )
            )
            if "RF tách Casual + Reg" in show_models:
                fig_pred.add_trace(
                    go.Scatter(
                        x=sample_plot["datetime"],
                        y=sample_plot["pred_rf_split"],
                        name="RF tách Casual + Reg (RMSE=80.76)",
                        line=dict(color="#ef4444", width=2, dash="dash"),
                    )
                )
            if "RF dự báo trực tiếp" in show_models:
                fig_pred.add_trace(
                    go.Scatter(
                        x=sample_plot["datetime"],
                        y=sample_plot["pred_rf_direct"],
                        name="RF trực tiếp (RMSE=81.21)",
                        line=dict(color="#10b981", width=1.8, dash="dot"),
                    )
                )
            if "Ridge Regression" in show_models:
                fig_pred.add_trace(
                    go.Scatter(
                        x=sample_plot["datetime"],
                        y=sample_plot["pred_ridge"],
                        name="Ridge Regression (tuyến tính)",
                        line=dict(color="#f59e0b", width=1.6),
                    )
                )
            fig_pred.update_layout(
                title=f"Đối chiếu Thực tế vs Dự báo đa mô hình trong {n_days_view} ngày đầu tập kiểm thử",
                xaxis_title="Thời gian",
                yaxis_title="Lượt thuê/giờ",
            )
            st.plotly_chart(style_plotly(fig_pred, t, height=360), use_container_width=True)

        with mt2:
            er1, er2 = st.columns(2)
            with er1:
                fig_res_hist = px.histogram(
                    test_pred,
                    x="residual",
                    nbins=50,
                    title="Phân phối sai số (Thực tế − Dự báo) tập trung quanh 0",
                    labels={"residual": "Sai số (lượt/giờ)", "count": "Số giờ"},
                    color_discrete_sequence=["#3b82f6"],
                )
                fig_res_hist.add_vline(x=0, line_dash="dash", line_color="#ef4444")
                st.plotly_chart(style_plotly(fig_res_hist, t, height=350), use_container_width=True)
            with er2:
                mae_by_hr = test_pred.groupby("hr")["abs_error"].mean().reset_index()
                fig_mae_hr = px.bar(
                    mae_by_hr,
                    x="hr",
                    y="abs_error",
                    title="Sai số tuyệt đối trung bình (MAE) cao nhất vào giờ cao điểm 17–18h",
                    labels={"hr": "Giờ (0–23h)", "abs_error": "MAE (lượt/giờ)"},
                    color="abs_error",
                    color_continuous_scale="OrRd",
                )
                fig_mae_hr.update_xaxes(dtick=2)
                st.plotly_chart(style_plotly(fig_mae_hr, t, height=350), use_container_width=True)

            worst_cases = (
                test_pred.nlargest(8, "abs_error")[
                    ["datetime", "day_type", "weather_label", "temp_c", "cnt", "pred_rf_split", "abs_error"]
                ]
                .copy()
            )
            worst_cases["temp_c"] = worst_cases["temp_c"].round(1)
            worst_cases["pred_rf_split"] = worst_cases["pred_rf_split"].round(1)
            worst_cases["abs_error"] = worst_cases["abs_error"].round(1)
            worst_cases.columns = ["Thời điểm", "Loại ngày", "Thời tiết", "Nhiệt độ (°C)", "Thực tế", "Dự báo", "Sai số |e|"]
            st.markdown("**Top 8 khung giờ mô hình sai lệch lớn nhất (thường rơi vào sự kiện đột xuất / bão Sandy)**")
            st.markdown(render_html_table(worst_cases), unsafe_allow_html=True)

        with mt3:
            fi_top = fi_df.head(12).copy().sort_values("importance", ascending=True)
            fi_top["importance_pct"] = fi_top["importance"] * 100.0
            fig_fi = px.bar(
                fi_top,
                x="importance_pct",
                y="feature",
                orientation="h",
                text=fi_top["importance_pct"].map(lambda v: f"{v:.1f}%"),
                title="Top 12 đặc trưng quan trọng nhất: Giờ (hr, hr_sin/cos) & Nhiệt độ quyết định >75% dự báo",
                labels={"importance_pct": "Tỉ trọng quan trọng (%)", "feature": "Đặc trưng"},
                color="importance_pct",
                color_continuous_scale="Blues",
            )
            fig_fi.update_traces(textposition="outside")
            st.plotly_chart(style_plotly(fig_fi, t, height=430), use_container_width=True)

        with mt4:
            cl1, cl2 = st.columns(2)
            with cl1:
                fig_roc = go.Figure()
                roc_colors = ["#94a3b8", "#f59e0b", "#8b5cf6", "#10b981", "#3b82f6"]
                for idx_m, (m_name, m_data) in enumerate(mod_sum["roc_curves"].items()):
                    dash_st = "dash" if "scikit-learn" in m_name else "solid"
                    fig_roc.add_trace(
                        go.Scatter(
                            x=m_data["fpr"],
                            y=m_data["tpr"],
                            mode="lines",
                            name=f"{m_name} (AUC={m_data['auc']:.3f})",
                            line=dict(color=roc_colors[idx_m % len(roc_colors)], width=2.4, dash=dash_st),
                        )
                    )
                fig_roc.add_trace(
                    go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ngẫu nhiên", line=dict(color="#64748b", dash="dot"))
                )
                fig_roc.update_layout(
                    title="Đường cong ROC (k-NN tự cài trùng khít 100% k-NN sklearn; RF đạt 0.972)",
                    xaxis_title="False Positive Rate (FPR)",
                    yaxis_title="True Positive Rate (TPR)",
                )
                st.plotly_chart(style_plotly(fig_roc, t, height=380), use_container_width=True)
            with cl2:
                fig_pr = go.Figure()
                for idx_m, (m_name, m_data) in enumerate(mod_sum["pr_curves"].items()):
                    dash_st = "dash" if "scikit-learn" in m_name else "solid"
                    fig_pr.add_trace(
                        go.Scatter(
                            x=m_data["recall"],
                            y=m_data["precision"],
                            mode="lines",
                            name=f"{m_name} (AP={m_data['ap']:.3f})",
                            line=dict(color=roc_colors[idx_m % len(roc_colors)], width=2.4, dash=dash_st),
                        )
                    )
                fig_pr.update_layout(
                    title="Đường cong Precision–Recall phân lớp giờ cao điểm (Q75 ≥ 258 lượt/h)",
                    xaxis_title="Recall",
                    yaxis_title="Precision",
                )
                st.plotly_chart(style_plotly(fig_pr, t, height=380), use_container_width=True)

            cm = np.array(mod_sum["best_confusion_matrix_rf"])
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Dự báo: Bình thường (0)", "Dự báo: Cao điểm (1)"],
                y=["Thực tế: Bình thường (0)", "Thực tế: Cao điểm (1)"],
                color_continuous_scale="Blues",
                title="Ma trận nhầm lẫn Random Forest (Precision = 94.8%, rất ít báo động giả FP = 54)",
            )
            st.plotly_chart(style_plotly(fig_cm, t, height=330), use_container_width=True)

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

        a1, a2, a3, a4 = st.columns(4)
        user_sup = a1.slider("Ngưỡng min_support", 0.03, 0.12, 0.05, 0.01)
        user_conf = a2.slider("Ngưỡng min_confidence", 0.45, 0.85, 0.60, 0.05)
        user_lift = a3.slider("Lọc tối thiểu Lift", 1.0, 3.0, 1.2, 0.1)
        target_filter = a4.selectbox(
            "Lọc vế phải (Consequent)",
            options=["Tất cả mức nhu cầu (Cao/Thấp)", "Nhu_cau_Cao", "Nhu_cau_Thap", "Tất cả luật"],
        )

        txs = get_transactions(df)
        freq_live = apriori_from_scratch(txs, min_support=user_sup, max_len=4)
        rules_live = generate_rules_from_scratch(freq_live, min_confidence=user_conf)
        rules_live = rules_live.drop(columns=["antecedents_set", "consequents_set"], errors="ignore")
        rules_live = rules_live[rules_live["lift"] >= user_lift]

        if target_filter == "Tất cả mức nhu cầu (Cao/Thấp)":
            rules_show = rules_live[rules_live["consequents"].isin(["Nhu_cau_Cao", "Nhu_cau_Thap"])]
        elif target_filter in ("Nhu_cau_Cao", "Nhu_cau_Thap"):
            rules_show = rules_live[rules_live["consequents"] == target_filter]
        else:
            rules_show = rules_live

        hdr_l, hdr_r = st.columns([3, 1])
        hdr_l.write(
            f"Tìm thấy **{len(freq_live)}** tập mục phổ biến và **{len(rules_show)}** luật thỏa điều kiện "
            f"(Lift ≥ {user_lift:.1f})."
        )
        if not rules_show.empty:
            hdr_r.download_button(
                "Tải bảng luật (.csv)",
                data=rules_show.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"apriori_rules_sup{user_sup:.2f}_conf{user_conf:.2f}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown(render_html_table(rules_show.head(15)), unsafe_allow_html=True)

        if not rules_show.empty:
            rt1, rt2 = st.tabs(["Đồ thị Mạng Luật kết hợp (Network Graph)", "Biểu đồ Phân bố Support–Confidence–Lift"])
            with rt1:
                top_net = rules_show.sort_values("lift", ascending=False).head(18)
                nodes = list(
                    dict.fromkeys(list(top_net["antecedents"]) + list(top_net["consequents"]))
                )
                n_nodes = len(nodes)
                angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
                pos = {node: (np.cos(ang), np.sin(ang)) for node, ang in zip(nodes, angles)}

                edge_x, edge_y = [], []
                mid_x, mid_y, mid_txt = [], [], []
                for _, rr in top_net.iterrows():
                    x0, y0 = pos[rr["antecedents"]]
                    x1, y1 = pos[rr["consequents"]]
                    edge_x += [x0, x1, None]
                    edge_y += [y0, y1, None]
                    mid_x.append((x0 + x1) / 2)
                    mid_y.append((y0 + y1) / 2)
                    mid_txt.append(
                        f"{rr['antecedents']} → {rr['consequents']}<br>"
                        f"Conf={rr['confidence']:.2f} | Lift={rr['lift']:.2f} | Kulc={rr['kulczynski']:.2f}"
                    )

                fig_net = go.Figure()
                fig_net.add_trace(
                    go.Scatter(
                        x=edge_x,
                        y=edge_y,
                        mode="lines",
                        line=dict(width=1.8, color="rgba(59,130,246,0.45)"),
                        hoverinfo="none",
                        showlegend=False,
                    )
                )
                fig_net.add_trace(
                    go.Scatter(
                        x=mid_x,
                        y=mid_y,
                        mode="markers",
                        marker=dict(size=7, color="#f59e0b", opacity=0.75),
                        text=mid_txt,
                        hoverinfo="text",
                        name="Quan hệ luật (rê chuột để xem)",
                    )
                )
                node_colors = [
                    "#ef4444"
                    if nd == "Nhu_cau_Cao"
                    else ("#10b981" if nd == "Nhu_cau_Thap" else "#3b82f6")
                    for nd in nodes
                ]
                node_sizes = [26 if nd in ("Nhu_cau_Cao", "Nhu_cau_Thap") else 16 for nd in nodes]
                fig_net.add_trace(
                    go.Scatter(
                        x=[pos[nd][0] for nd in nodes],
                        y=[pos[nd][1] for nd in nodes],
                        mode="markers+text",
                        text=nodes,
                        textposition="top center",
                        textfont=dict(size=11.5),
                        marker=dict(size=node_sizes, color=node_colors, line=dict(width=1.5, color="#ffffff")),
                        hoverinfo="text",
                        name="Mục điều kiện / Mức nhu cầu",
                    )
                )
                fig_net.update_layout(
                    title="Đồ thị mạng Top 18 luật kết hợp mạnh nhất theo Lift (Đỏ = Cao điểm, Xanh lá = Thấp điểm)",
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                )
                st.plotly_chart(style_plotly(fig_net, t, height=450), use_container_width=True)

            with rt2:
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
        cl_ctl1, cl_ctl2, cl_ctl3 = st.columns([1.4, 1.2, 1.2])
        algo_choice = cl_ctl1.selectbox(
            "Thuật toán phân cụm chạy trực tiếp (Live)",
            options=["K-Means", "Phân cụm phân cấp (Ward)", "DBSCAN (Phát hiện nhiễu)"],
        )

        hour_cols = [f"hr_{h:02d}" for h in range(24)]
        X_day = StandardScaler().fit_transform(daily_clust[hour_cols])

        if algo_choice in ("K-Means", "Phân cụm phân cấp (Ward)"):
            k_live = cl_ctl2.slider("Chọn số cụm k", 2, 6, 3)
            cl_ctl3.caption("Đề xuất tối ưu từ Elbow & Silhouette: **k = 3**.")
            if algo_choice == "K-Means":
                labels_live = KMeans(n_clusters=k_live, n_init=20, random_state=42).fit_predict(X_day)
            else:
                labels_live = AgglomerativeClustering(n_clusters=k_live, linkage="ward").fit_predict(X_day)
            sil_live = silhouette_score(X_day, labels_live)
            db_live = davies_bouldin_score(X_day, labels_live)
            st.success(
                f"**{algo_choice} (k = {k_live})** đạt **Silhouette = {sil_live:.4f}** · "
                f"**Davies-Bouldin = {db_live:.4f}** trên {len(daily_clust)} ngày."
            )
            cluster_names = [f"Cụm {c + 1}" for c in labels_live]
        else:
            eps_live = cl_ctl2.slider("Bán kính eps", 2.0, 5.0, 3.2, 0.2)
            ms_live = cl_ctl3.slider("Số điểm tối thiểu (min_samples)", 4, 15, 8, 1)
            labels_live = DBSCAN(eps=eps_live, min_samples=ms_live).fit_predict(X_day)
            n_noise = int((labels_live == -1).sum())
            n_cl = len(set(labels_live) - {-1})
            st.info(
                f"**DBSCAN (eps={eps_live:.1f}, min_samples={ms_live})** tìm thấy **{n_cl}** cụm chính "
                f"và tách ra **{n_noise}** ngày nhiễu / bất thường."
            )
            cluster_names = ["Nhiễu / Ngoại lệ" if c == -1 else f"Cụm {c + 1}" for c in labels_live]

        tmp_day = daily_clust.copy()
        tmp_day["cluster_live"] = cluster_names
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
                title=f"Biểu đồ phụ tải 24 giờ đại diện ({algo_choice})",
                labels={"hr": "Giờ (0–23h)", "cnt_mean": "Lượt thuê TB/giờ", "cluster_live": "Nhóm"},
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

        ct1, ct2 = st.tabs(["Chân dung Cụm & So sánh 3 Thuật toán", "Đồ thị Chọn k tối ưu (Elbow & Silhouette)"])
        with ct1:
            prof_tbl = (
                tmp_day.groupby("cluster_live")
                .agg(
                    so_ngay=("dteday", "count"),
                    luot_tb=("cnt_total", "mean"),
                    nhiet_do_tb=("temp_c_mean", "mean"),
                    ti_le_ngay_lam=("workingday", lambda s: s.mean() * 100.0),
                )
                .reset_index()
            )
            prof_tbl["luot_tb"] = prof_tbl["luot_tb"].round(0).astype(int)
            prof_tbl["nhiet_do_tb"] = prof_tbl["nhiet_do_tb"].round(1)
            prof_tbl["ti_le_ngay_lam"] = prof_tbl["ti_le_ngay_lam"].map(lambda v: f"{v:.1f}%")
            prof_tbl.columns = ["Nhóm / Cụm", "Số ngày", "Lượt thuê TB/ngày", "Nhiệt độ TB (°C)", "% Ngày làm việc"]

            cc1, cc2 = st.columns(2)
            with cc1:
                st.markdown(f"**Chân dung cụm trực tiếp ({algo_choice})**")
                st.markdown(render_html_table(prof_tbl), unsafe_allow_html=True)
            with cc2:
                st.markdown("**Đối chiếu chuẩn 3 thuật toán phân cụm (Báo cáo D4c)**")
                st.markdown(render_html_table(cl_cmp.fillna("—")), unsafe_allow_html=True)

        with ct2:
            fig_ks = make_subplots(specs=[[{"secondary_y": True}]])
            fig_ks.add_trace(
                go.Scatter(
                    x=k_sel["k"],
                    y=k_sel["inertia_wcss"],
                    mode="lines+markers",
                    name="Elbow (WCSS)",
                    line=dict(color="#3b82f6", width=2.5),
                ),
                secondary_y=False,
            )
            fig_ks.add_trace(
                go.Scatter(
                    x=k_sel["k"],
                    y=k_sel["silhouette"],
                    mode="lines+markers",
                    name="Silhouette Score",
                    line=dict(color="#10b981", width=2.5),
                ),
                secondary_y=True,
            )
            fig_ks.add_vline(x=3, line_dash="dash", line_color="#ef4444", annotation_text="k = 3 tối ưu")
            fig_ks.update_layout(title="Chọn số cụm k = 3: Điểm gập khuỷu Elbow & Silhouette đạt đỉnh (0.3816)")
            fig_ks.update_xaxes(title_text="Số cụm k")
            fig_ks.update_yaxes(title_text="Inertia (WCSS)", secondary_y=False)
            fig_ks.update_yaxes(title_text="Silhouette Score", secondary_y=True)
            st.plotly_chart(style_plotly(fig_ks, t, height=340), use_container_width=True)

        ts_t1, ts_t2 = st.tabs(["Xu hướng & Phát hiện Bất thường (Rolling Z-Score)", "Phân rã Chuỗi thời gian (Trend / Seasonal / Residual)"])
        with ts_t1:
            z_thr = st.slider("Ngưỡng phát hiện bất thường |Rolling Z-Score|", 1.5, 3.5, 2.5, 0.1)
            anom_pts = ts_daily[ts_daily["rolling_zscore"].abs() >= z_thr]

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
            fig_ts.add_trace(
                go.Scatter(
                    x=anom_pts["dteday"],
                    y=anom_pts["cnt"],
                    mode="markers",
                    name=f"Ngày bất thường (|Z| ≥ {z_thr:.1f})",
                    marker=dict(color="#ef4444", size=9),
                )
            )
            fig_ts.update_layout(
                title=f"Tăng trưởng +{d4c_sum['time_series']['yoy_growth_pct']:.1f}% (2011→2012) & phát hiện {len(anom_pts)} ngày bất thường",
                xaxis_title="Ngày",
                yaxis_title="Tổng lượt thuê/ngày",
            )
            st.plotly_chart(style_plotly(fig_ts, t, height=380), use_container_width=True)
            with st.expander(f"Xem bảng chi tiết {len(anom_pts)} ngày bất thường (|Z| ≥ {z_thr:.1f})"):
                anom_disp = anom_pts[["dteday", "cnt", "temp_c", "weathersit_max", "rolling_zscore"]].copy()
                anom_disp["dteday"] = anom_disp["dteday"].dt.strftime("%Y-%m-%d")
                anom_disp["temp_c"] = anom_disp["temp_c"].round(1)
                anom_disp["rolling_zscore"] = anom_disp["rolling_zscore"].round(2)
                st.markdown(render_html_table(anom_disp), unsafe_allow_html=True)

        with ts_t2:
            fig_dec = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.08,
                subplot_titles=("Xu hướng dài hạn (Trend)", "Mùa vụ tuần hoàn (Seasonal)", "Phần dư nhiễu (Residual)"),
            )
            fig_dec.add_trace(go.Scatter(x=ts_daily["dteday"], y=ts_daily["trend"], line=dict(color="#3b82f6", width=2.2), name="Trend"), row=1, col=1)
            fig_dec.add_trace(go.Scatter(x=ts_daily["dteday"], y=ts_daily["seasonal"], line=dict(color="#10b981", width=1.6), name="Seasonal"), row=2, col=1)
            fig_dec.add_trace(go.Scatter(x=ts_daily["dteday"], y=ts_daily["resid"], line=dict(color="#f59e0b", width=1.2), name="Residual"), row=3, col=1)
            fig_dec.update_layout(showlegend=False, title="Phân rã chuỗi thời gian cộng tính (Additive Decomposition)")
            st.plotly_chart(style_plotly(fig_dec, t, height=480), use_container_width=True)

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

        p1, p2 = st.columns(2)
        with p1:
            pca_info = ha["pca_summary"]
            pcs = [f"PC{i+1}" for i in range(len(pca_info["explained_variance_ratio"]))]
            evr = [v * 100.0 for v in pca_info["explained_variance_ratio"]]
            cum = [v * 100.0 for v in pca_info["cumulative_variance_ratio"]]
            fig_pca_scree = go.Figure()
            fig_pca_scree.add_trace(go.Bar(x=pcs, y=evr, name="Phương sai từng PC (%)", marker_color="#3b82f6"))
            fig_pca_scree.add_trace(
                go.Scatter(x=pcs, y=cum, mode="lines+markers", name="Phương sai tích lũy (%)", line=dict(color="#10b981", width=2.6))
            )
            fig_pca_scree.add_hline(y=85, line_dash="dash", line_color="#ef4444", annotation_text="Ngưỡng 85%")
            fig_pca_scree.update_layout(
                title="PCA Scree Plot: 4 thành phần chính giữ lại 91.08% thông tin",
                xaxis_title="Thành phần chính",
                yaxis_title="Tỉ lệ phương sai (%)",
            )
            st.plotly_chart(style_plotly(fig_pca_scree, t, height=360), use_container_width=True)

        with p2:
            imp_df = pd.DataFrame(
                [
                    ("Nội suy tuyến tính theo thời gian", imp["method_1_linear_interpolation"]["MAE_kmh"], imp["method_1_linear_interpolation"]["RMSE_kmh"]),
                    ("Trung vị theo nhóm (Tháng × Giờ)", imp["method_2_group_median_mnth_hr"]["MAE_kmh"], imp["method_2_group_median_mnth_hr"]["RMSE_kmh"]),
                ],
                columns=["Phương pháp điền windspeed=0", "MAE (km/h)", "RMSE (km/h)"],
            )
            imp_melt = imp_df.melt(id_vars="Phương pháp điền windspeed=0", var_name="Độ đo", value_name="Sai số (km/h)")
            fig_imp = px.bar(
                imp_melt,
                x="Phương pháp điền windspeed=0",
                y="Sai số (km/h)",
                color="Độ đo",
                barmode="group",
                text_auto=".2f",
                title="Nội suy tuyến tính giảm 40% RMSE so với điền trung vị (1.519 mẫu che ẩn)",
                color_discrete_sequence=["#3b82f6", "#f59e0b"],
            )
            st.plotly_chart(style_plotly(fig_imp, t, height=360), use_container_width=True)

        ex_l, ex_r = st.columns([3, 1])
        ex_l.markdown(f"**Xem trước dữ liệu sạch theo bộ lọc hiện tại ({len(df_f):,} bản ghi)**")
        ex_r.download_button(
            "Tải dữ liệu đã lọc (.csv)",
            data=df_f.to_csv(index=False).encode("utf-8-sig"),
            file_name="bike_sharing_filtered_clean.csv",
            mime="text/csv",
            use_container_width=True,
        )
        preview_cols = ["datetime", "season_label", "day_type", "weather_label", "temp_c", "hum_pct", "windspeed_kmh", "casual", "registered", "cnt"]
        prev_df = df_f[preview_cols].head(12).copy()
        prev_df["datetime"] = prev_df["datetime"].dt.strftime("%Y-%m-%d %H:%M")
        prev_df["temp_c"] = prev_df["temp_c"].round(1)
        prev_df["windspeed_kmh"] = prev_df["windspeed_kmh"].round(1)
        st.markdown(render_html_table(prev_df), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
