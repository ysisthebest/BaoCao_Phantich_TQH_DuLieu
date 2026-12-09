"""
Demo Tiến độ Tuần 2 (Prototype EDA sơ bộ) - Nhóm 02 (Lớp D18CNPM5) - Đề tài PT05.
Chạy: python -m streamlit run tien_do_tuan2/demo_tuan2.py
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RAW_HOUR = ROOT / "data" / "raw" / "hour.csv"

st.set_page_config(
    page_title="PT05 - Demo Tiến độ Tuần 2 (Nhóm 02)",
    page_icon="🚲",
    layout="wide",
)

st.title("🚲 PT05: Phân tích & Dự báo Nhu cầu Xe đạp Công cộng")
st.caption("Bản Demo Tiến độ Tuần 2 (Giai đoạn D1–D2 sơ bộ) · Nhóm 02 – Lớp D18CNPM5 · GVHD: TS. Đặng Hoàng Anh")

if not RAW_HOUR.exists():
    st.error("Chưa tìm thấy file data/raw/hour.csv. Vui lòng chạy `python scripts/download_data.py` trước.")
    st.stop()


@st.cache_data
def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_HOUR)
    df["datetime"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df["day_type"] = df["workingday"].map({1: "Ngày làm việc", 0: "Cuối tuần / Lễ"})
    return df


df = load_raw()

# 4 KPI kiểm tra nhanh dữ liệu gốc
full_idx = pd.date_range(df["datetime"].min(), df["datetime"].max(), freq="h")
missing_hrs = len(full_idx) - df["datetime"].nunique()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Số bản ghi (hour.csv)", f"{len(df):,} dòng", f"{df.shape[1] - 2} cột gốc")
k2.metric("Tổng lượt thuê (2011–2012)", f"{int(df['cnt'].sum()):,}", f"TB {df['cnt'].mean():.1f} lượt/h")
k3.metric("Giờ bị thiếu trong 2 năm", f"{missing_hrs} giờ", "Trong tổng 17.544 giờ")
k4.metric("Lỗi cảm biến (= 0)", f"{int((df['windspeed'] == 0).sum()):,}", f"windspeed=0 | hum=0: {int((df['hum'] == 0).sum())}")

st.divider()

tab1, tab2, tab3 = st.tabs(
    [
        "📋 1. Dữ liệu gốc & Kiểm tra sơ bộ (Tuần 2)",
        "📊 2. Khám phá trực quan ban đầu (D2)",
        "🚧 3. Lộ trình các module tiếp theo (Tuần 4–14)",
    ]
)

with tab1:
    st.subheader("Xem nhanh 20 dòng đầu của bộ dữ liệu gốc UCI (hour.csv)")
    st.dataframe(df.drop(columns=["datetime", "day_type"]).head(20), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Kiểm tra chất lượng sơ bộ (Tuần 2)**")
        health_tbl = pd.DataFrame(
            [
                ("Giá trị thiếu (NaN tường minh)", int(df.isna().sum().sum())),
                ("Số dòng trùng lặp", int(df.duplicated().sum())),
                ("Sai lệch công thức cnt = casual + registered", int((df["cnt"] != df["casual"] + df["registered"]).sum())),
                ("Số giờ có độ ẩm hum = 0 (bất hợp lý)", int((df["hum"] == 0).sum())),
                ("Số giờ có tốc độ gió windspeed = 0", int((df["windspeed"] == 0).sum())),
                ("Tương quan temp và atemp (nghi dư thừa)", round(float(df["temp"].corr(df["atemp"])), 4)),
            ],
            columns=["Hạng mục kiểm tra", "Kết quả sơ bộ"],
        )
        st.table(health_tbl)

    with c2:
        st.markdown("**Thống kê mô tả nhanh các biến chính**")
        st.dataframe(df[["temp", "hum", "windspeed", "casual", "registered", "cnt"]].describe().round(2), use_container_width=True)

with tab2:
    st.subheader("Khám phá bước đầu: Phân phối lượt thuê & Biến động theo giờ")
    col_a, col_b = st.columns(2)
    with col_a:
        fig1 = px.histogram(
            df,
            x="cnt",
            nbins=35,
            title="Phân phối số lượt thuê theo giờ (lệch phải mạnh)",
            labels={"cnt": "Số lượt thuê (lượt/giờ)", "count": "Số giờ"},
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col_b:
        hr_avg = df.groupby(["hr", "day_type"])["cnt"].mean().reset_index()
        fig2 = px.line(
            hr_avg,
            x="hr",
            y="cnt",
            color="day_type",
            markers=True,
            title="So sánh nhu cầu theo giờ: Ngày làm việc (2 đỉnh) vs Cuối tuần (1 đỉnh)",
            labels={"hr": "Giờ trong ngày (0–23h)", "cnt": "Lượt thuê TB/giờ", "day_type": "Loại ngày"},
        )
        fig2.update_xaxes(dtick=2)
        st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.info("Các module phân tích chuyên sâu đang trong kế hoạch triển khai theo đúng tiến độ đề cương học phần:")
    roadmap = pd.DataFrame(
        [
            ("Tuần 3–4", "Hoàn thiện Phiếu đăng ký (Phụ lục A) & Đề cương D1 (2 trang)", "Đang thực hiện (85%)"),
            ("Tuần 5–7", "Tiền xử lý dữ liệu D3: nội suy thiếu, mã hóa tuần hoàn, PCA (Mốc 1)", "Chưa bắt đầu"),
            ("Tuần 8–10", "Tự cài thuật toán Apriori, đối chiếu mlxtend, lọc luật bằng Lift/Kulc/IR (Mốc 2)", "Chưa bắt đầu"),
            ("Tuần 11–13", "Dự báo hồi quy (RF, Tree, k-NN, Ridge) & Tự cài phân lớp k-NN (Mốc 3)", "Chưa bắt đầu"),
            ("Tuần 14–15", "Phân cụm 24h, Chuỗi thời gian, hoàn thiện Dashboard & Báo cáo 25–35 trang", "Chưa bắt đầu"),
        ],
        columns=["Mốc thời gian", "Nội dung triển khai", "Trạng thái hiện tại"],
    )
    st.table(roadmap)
