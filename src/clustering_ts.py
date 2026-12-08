"""
Giai đoạn D4c: Phân cụm và Khai phá Chuỗi thời gian (Chương 5).
1. Phân cụm ngày theo biểu đồ 24 giờ (mỗi ngày = vector 24 chiều):
   - Chuẩn hóa StandardScaler trước khi phân cụm.
   - Chọn số cụm k có căn cứ bằng Elbow (WCSS) và Silhouette Score.
   - So sánh 3 thuật toán: K-Means, Phân cụm phân cấp (Agglomerative - Ward), và DBSCAN.
   - Mô tả chân dung từng cụm (ngày làm việc cao điểm, ngày làm việc thấp điểm, cuối tuần/lễ...).
2. Khai phá chuỗi thời gian (Tổng lượt thuê theo ngày):
   - Phân rã chuỗi thời gian (Seasonal Decomposition: Trend + Seasonal chu kỳ 7 ngày + Residual).
   - Phân tích xu hướng tăng trưởng 2011 -> 2012 và tính mùa vụ.
   - Phát hiện ngày bất thường bằng Z-score cửa sổ trượt (rolling 30 ngày) & phần dư,
     nhận diện các sự kiện thực tế (ví dụ Bão Sandy ngày 29-30/10/2012).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose

RANDOM_STATE = 42


def build_daily_24h_profiles(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Tạo bảng hồ sơ 24 giờ cho từng ngày (chỉ giữ các ngày đủ >= 20 giờ, nội suy giờ thiếu nếu có)."""
    piv = df_clean.pivot_table(index="dteday", columns="hr", values="cnt", aggfunc="mean")
    # Chỉ giữ các ngày có ít nhất 20 giờ dữ liệu để đảm bảo hình dạng biểu đồ 24h đáng tin cậy
    valid_days = piv.dropna(thresh=20).copy()
    valid_days = valid_days.interpolate(axis=1, limit_direction="both")
    valid_days.columns = [f"hr_{int(c):02d}" for c in valid_days.columns]

    meta = (
        df_clean.groupby("dteday")
        .agg(
            yr=("yr", "first"),
            season=("season", "first"),
            season_label=("season_label", "first"),
            workingday=("workingday", "first"),
            holiday=("holiday", "first"),
            day_type=("day_type", "first"),
            temp_c_mean=("temp_c", "mean"),
            hum_pct_mean=("hum_pct", "mean"),
            cnt_total=("cnt", "sum"),
            casual_total=("casual", "sum"),
            registered_total=("registered", "sum"),
        )
        .loc[valid_days.index]
    )
    return pd.concat([meta, valid_days], axis=1).reset_index()


def run_clustering_and_timeseries(
    df_clean: pd.DataFrame, processed_dir: Path, reports_dir: Path
) -> Dict[str, Any]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PHẦN 1: PHÂN CỤM NGÀY THEO BIỂU ĐỒ 24 GIỜ
    # =========================================================================
    daily_df = build_daily_24h_profiles(df_clean)
    hour_cols = [f"hr_{h:02d}" for h in range(24)]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(daily_df[hour_cols])

    # Khảo sát k từ 2 đến 8 bằng Elbow (inertia) và Silhouette
    k_eval = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        k_eval.append(
            {
                "k": k,
                "inertia_wcss": round(float(km.inertia_), 2),
                "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
            }
        )
    k_eval_df = pd.DataFrame(k_eval)
    k_eval_df.to_csv(reports_dir / "d4c_kmeans_k_selection.csv", index=False)

    # Chọn k=3 (tách rõ: Ngày làm việc nhu cầu cao 2 đỉnh, Ngày làm việc nhu cầu thấp 2 đỉnh, Ngày cuối tuần/lễ 1 đỉnh)
    k_opt = 3
    km_opt = KMeans(n_clusters=k_opt, n_init=30, random_state=RANDOM_STATE)
    daily_df["cluster_kmeans"] = km_opt.fit_predict(X_scaled)

    # Đặt tên cụm có ý nghĩa tự động dựa trên đặc trưng (workingday ratio & tổng cnt)
    cluster_stats = (
        daily_df.groupby("cluster_kmeans")
        .agg(
            n_days=("dteday", "count"),
            workingday_ratio=("workingday", "mean"),
            cnt_total_mean=("cnt_total", "mean"),
            casual_share=("casual_total", lambda s: s.sum()),
            registered_share=("registered_total", lambda s: s.sum()),
            temp_c_mean=("temp_c_mean", "mean"),
        )
        .reset_index()
    )
    cluster_stats["casual_ratio"] = cluster_stats["casual_share"] / (
        cluster_stats["casual_share"] + cluster_stats["registered_share"]
    )

    # Gán nhãn chân dung cụm
    weekend_cid = int(cluster_stats.sort_values("workingday_ratio").iloc[0]["cluster_kmeans"])
    rem = cluster_stats[cluster_stats["cluster_kmeans"] != weekend_cid].sort_values("cnt_total_mean")
    low_work_cid = int(rem.iloc[0]["cluster_kmeans"])
    high_work_cid = int(rem.iloc[1]["cluster_kmeans"])

    cluster_name_map = {
        weekend_cid: "Cụm Cuối tuần / Giải trí (1 đỉnh trưa)",
        low_work_cid: "Cụm Ngày đi làm - Mùa thấp điểm (2 đỉnh vừa)",
        high_work_cid: "Cụm Ngày đi làm - Mùa cao điểm (2 đỉnh mạnh)",
    }
    daily_df["cluster_name"] = daily_df["cluster_kmeans"].map(cluster_name_map)

    # So sánh với Phân cụm phân cấp (Agglomerative - Ward) và DBSCAN
    agg = AgglomerativeClustering(n_clusters=k_opt, linkage="ward")
    daily_df["cluster_hierarchical"] = agg.fit_predict(X_scaled)

    dbscan = DBSCAN(eps=3.2, min_samples=8)
    daily_df["cluster_dbscan"] = dbscan.fit_predict(X_scaled)

    # Tính PCA 2D để vẽ scatter các cụm
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca2.fit_transform(X_scaled)
    daily_df["pc1"] = coords[:, 0]
    daily_df["pc2"] = coords[:, 1]

    # So sánh độ đo nội bộ giữa 3 thuật toán
    db_mask = daily_df["cluster_dbscan"] != -1
    db_n_clusters = len(set(daily_df["cluster_dbscan"])) - (1 if -1 in daily_df["cluster_dbscan"].values else 0)
    db_sil = (
        round(float(silhouette_score(X_scaled[db_mask], daily_df.loc[db_mask, "cluster_dbscan"])), 4)
        if db_n_clusters >= 2 and db_mask.sum() > db_n_clusters
        else None
    )

    algo_comparison = [
        {
            "algorithm": "K-Means (k=3)",
            "n_clusters": k_opt,
            "noise_points": 0,
            "silhouette": round(float(silhouette_score(X_scaled, daily_df["cluster_kmeans"])), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X_scaled, daily_df["cluster_kmeans"])), 4),
        },
        {
            "algorithm": "Phân cụm phân cấp - Ward (k=3)",
            "n_clusters": k_opt,
            "noise_points": 0,
            "silhouette": round(float(silhouette_score(X_scaled, daily_df["cluster_hierarchical"])), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X_scaled, daily_df["cluster_hierarchical"])), 4),
        },
        {
            "algorithm": "DBSCAN (eps=3.2, min_samples=8)",
            "n_clusters": int(db_n_clusters),
            "noise_points": int((daily_df["cluster_dbscan"] == -1).sum()),
            "silhouette": db_sil,
            "davies_bouldin": None,
        },
    ]
    pd.DataFrame(algo_comparison).to_csv(reports_dir / "d4c_clustering_comparison.csv", index=False)

    # Chân dung cụm chi tiết
    profiles = (
        daily_df.groupby("cluster_name")
        .agg(
            so_ngay=("dteday", "count"),
            ti_le_ngay_lam_viec=("workingday", lambda s: round(float(s.mean() * 100), 1)),
            luot_thue_TB_ngay=("cnt_total", lambda s: round(float(s.mean()), 1)),
            ti_le_khach_vang_lai=("casual_total", lambda s: 0.0),  # tính bên dưới
            nhiet_do_TB_C=("temp_c_mean", lambda s: round(float(s.mean()), 1)),
            gio_8h_TB=("hr_08", lambda s: round(float(s.mean()), 1)),
            gio_13h_TB=("hr_13", lambda s: round(float(s.mean()), 1)),
            gio_17h_TB=("hr_17", lambda s: round(float(s.mean()), 1)),
        )
        .reset_index()
    )
    for idx, row in profiles.iterrows():
        sub = daily_df[daily_df["cluster_name"] == row["cluster_name"]]
        profiles.loc[idx, "ti_le_khach_vang_lai"] = round(
            float(sub["casual_total"].sum() / sub["cnt_total"].sum() * 100), 1
        )
    profiles.to_csv(reports_dir / "d4c_cluster_profiles.csv", index=False)
    daily_df.to_csv(processed_dir / "daily_profiles_clustered.csv", index=False)

    # =========================================================================
    # PHẦN 2: CHUỖI THỜI GIAN (PHÂN RÃ XU HƯỚNG - MÙA VỤ & PHÁT HIỆN BẤT THƯỜNG)
    # =========================================================================
    ts_daily = (
        df_clean.groupby("dteday")
        .agg(
            cnt=("cnt", "sum"),
            casual=("casual", "sum"),
            registered=("registered", "sum"),
            temp_c=("temp_c", "mean"),
            weathersit_max=("weathersit", "max"),
        )
        .reset_index()
    )
    ts_daily["dteday"] = pd.to_datetime(ts_daily["dteday"])
    ts_daily = ts_daily.set_index("dteday").asfreq("D")
    ts_daily["cnt"] = ts_daily["cnt"].interpolate(method="linear")

    # Phân rã chuỗi thời gian (chu kỳ tuần = 7 ngày)
    decomp = seasonal_decompose(ts_daily["cnt"], model="additive", period=7)
    ts_daily["trend"] = decomp.trend
    ts_daily["seasonal"] = decomp.seasonal
    ts_daily["resid"] = decomp.resid

    # Phát hiện ngày bất thường bằng Z-score cửa sổ trượt 30 ngày
    roll_mean = ts_daily["cnt"].rolling(window=30, center=True, min_periods=10).mean()
    roll_std = ts_daily["cnt"].rolling(window=30, center=True, min_periods=10).std()
    ts_daily["rolling_zscore"] = (ts_daily["cnt"] - roll_mean) / roll_std
    ts_daily["is_anomaly"] = ts_daily["rolling_zscore"].abs() >= 2.5

    anomalies = ts_daily[ts_daily["is_anomaly"]].reset_index()[
        ["dteday", "cnt", "temp_c", "weathersit_max", "rolling_zscore"]
    ]
    anomalies["dteday"] = anomalies["dteday"].dt.strftime("%Y-%m-%d")
    anomalies["rolling_zscore"] = anomalies["rolling_zscore"].round(2)
    anomalies.to_csv(reports_dir / "d4c_ts_anomalies.csv", index=False)

    ts_out = ts_daily.reset_index()
    ts_out["dteday"] = ts_out["dteday"].dt.strftime("%Y-%m-%d")
    ts_out.to_csv(processed_dir / "daily_timeseries.csv", index=False)

    # Tăng trưởng năm 2011 -> 2012
    cnt_2011 = float(df_clean[df_clean["yr"] == 0]["cnt"].sum())
    cnt_2012 = float(df_clean[df_clean["yr"] == 1]["cnt"].sum())
    yoy_growth_pct = round((cnt_2012 - cnt_2011) / cnt_2011 * 100.0, 2)

    summary = {
        "clustering": {
            "n_days_clustered": int(len(daily_df)),
            "chosen_k": k_opt,
            "pca_2d_explained_variance": [round(float(x), 4) for x in pca2.explained_variance_ratio_],
            "algorithm_comparison": algo_comparison,
        },
        "time_series": {
            "total_rentals_2011": int(cnt_2011),
            "total_rentals_2012": int(cnt_2012),
            "yoy_growth_pct": yoy_growth_pct,
            "n_anomalies_detected": int(len(anomalies)),
            "top_anomalies": anomalies.sort_values("rolling_zscore").head(5).to_dict(orient="records"),
        },
    }

    with open(reports_dir / "d4c_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary
