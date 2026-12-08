"""
Tạo 12 biểu đồ trực quan hóa chất lượng cao (300 DPI) tuân thủ Mục 3.3:
- Mỗi biểu đồ trả lời 1 câu hỏi nghiệp vụ cụ thể.
- Tiêu đề nêu rõ kết luận (insight-driven title).
- Đầy đủ nhãn trục, đơn vị, chú giải; bảng màu thân thiện, không dùng biểu đồ 3D.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["figure.dpi"] = 150


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(processed_dir: Path, reports_dir: Path, figures_dir: Path) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    df = pd.read_csv(processed_dir / "hour_clean.csv", parse_dates=["datetime"])
    daily_clust = pd.read_csv(processed_dir / "daily_profiles_clustered.csv")
    ts_daily = pd.read_csv(processed_dir / "daily_timeseries.csv", parse_dates=["dteday"])

    with open(reports_dir / "d2_d3_health_report.json", encoding="utf-8") as f:
        health_report = json.load(f)
    demand_rules = pd.read_csv(reports_dir / "d4a_demand_rules.csv")
    reg_res = pd.read_csv(reports_dir / "d4b_regression_results.csv")
    test_pred = pd.read_csv(reports_dir / "d4b_test_predictions.csv", parse_dates=["datetime"])
    fi_df = pd.read_csv(reports_dir / "d4b_feature_importance.csv")
    with open(reports_dir / "d4b_modeling_summary.json", encoding="utf-8") as f:
        mod_summary = json.load(f)
    k_eval = pd.read_csv(reports_dir / "d4c_kmeans_k_selection.csv")
    with open(reports_dir / "d4c_summary.json", encoding="utf-8") as f:
        d4c_summary = json.load(f)

    # -------------------------------------------------------------------------
    # Hình 1: Phân phối lượt thuê (Histogram + Cơ cấu nhóm khách)
    # -------------------------------------------------------------------------
    reg_pct = df["registered"].sum() / df["cnt"].sum() * 100
    cas_pct = df["casual"].sum() / df["cnt"].sum() * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df["cnt"], bins=40, kde=True, color="#1f77b4", ax=axes[0])
    axes[0].axvline(df["cnt"].mean(), color="#d62728", linestyle="--", label=f"Trung bình: {df['cnt'].mean():.1f}")
    axes[0].axvline(df["cnt"].median(), color="#2ca02c", linestyle="-.", label=f"Trung vị: {df['cnt'].median():.1f}")
    axes[0].set_title("Phân phối số lượt thuê theo giờ (lệch phải mạnh)")
    axes[0].set_xlabel("Số lượt thuê mỗi giờ (lượt/giờ)")
    axes[0].set_ylabel("Tần suất (số giờ)")
    axes[0].legend()

    axes[1].pie(
        [reg_pct, cas_pct],
        labels=[f"Khách đăng ký\n({reg_pct:.1f}%)", f"Khách vãng lai\n({cas_pct:.1f}%)"],
        colors=["#1f77b4", "#ff7f0e"],
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    axes[1].set_title("Cơ cấu tổng lượt thuê theo nhóm khách hàng (2011–2012)")
    fig.suptitle(
        f"Nhu cầu thuê xe lệch phải mạnh và khách đăng ký chiếm {reg_pct:.1f}% tổng lượt thuê",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    p = figures_dir / "fig01_distribution_cnt.png"
    _save(fig, p)
    saved.append(p.name)

    # -------------------------------------------------------------------------
    # Hình 2: Đường nhu cầu theo giờ tách theo Loại ngày & Nhóm khách
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, dtype in zip(axes, ["Ngày làm việc", "Cuối tuần / Lễ"]):
        sub = df[df["day_type"] == dtype].groupby("hr")[["cnt", "registered", "casual"]].mean()
        ax.plot(sub.index, sub["cnt"], marker="o", lw=2.2, color="#1f77b4", label="Tổng lượt thuê (cnt)")
        ax.plot(sub.index, sub["registered"], marker="s", lw=1.8, color="#2ca02c", linestyle="--", label="Khách đăng ký")
        ax.plot(sub.index, sub["casual"], marker="^", lw=1.8, color="#ff7f0e", linestyle=":", label="Khách vãng lai")
        ax.set_title(dtype)
        ax.set_xlabel("Giờ trong ngày (0–23h)")
        ax.set_xticks(range(0, 24, 2))
        ax.legend()
    axes[0].set_ylabel("Số lượt thuê trung bình (lượt/giờ)")
    fig.suptitle(
        "Ngày đi làm tạo 2 đỉnh đi làm (8h, 17–18h); cuối tuần tập trung 1 đỉnh giải trí (12–16h)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    p = figures_dir / "fig02_hourly_by_daytype.png"
    _save(fig, p)
    saved.append(p.name)

    # -------------------------------------------------------------------------
    # Hình 3: Heatmap Giờ × Thứ trong tuần
    # -------------------------------------------------------------------------
    weekday_order = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]
    hm_data = df.pivot_table(index="weekday_label", columns="hr", values="cnt", aggfunc="mean").reindex(weekday_order)
    fig, ax = plt.subplots(figsize=(13, 4.8))
    sns.heatmap(hm_data, cmap="YlOrRd", linewidths=0.3, cbar_kws={"label": "Lượt thuê TB (lượt/giờ)"}, ax=ax)
    ax.set_title("Khung 17–18h các ngày Thứ 2–Thứ 6 đạt mật độ thuê cao nhất tuần (>450 lượt/giờ)")
    ax.set_xlabel("Giờ trong ngày (0–23h)")
    ax.set_ylabel("Thứ trong tuần")
    p = figures_dir / "fig03_heatmap_hour_weekday.png"
    _save(fig, p)
    saved.append(p.name)

    # -------------------------------------------------------------------------
    # Hình 4: Ảnh hưởng của Nhiệt độ và Thời tiết tới nhu cầu
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sample_df = df.sample(n=min(4000, len(df)), random_state=42)
    sns.scatterplot(
        data=sample_df, x="temp_c", y="cnt", hue="season_label", alpha=0.35, s=18, ax=axes[0]
    )
    # Đường trung bình trượt theo khoảng nhiệt độ
    temp_bins = pd.cut(df["temp_c"], bins=15)
    temp_trend = df.groupby(temp_bins, observed=True).agg(temp_mid=("temp_c", "mean"), cnt_mean=("cnt", "mean"))
    axes[0].plot(temp_trend["temp_mid"], temp_trend["cnt_mean"], color="black", lw=2.5, label="Trung bình theo nhiệt độ")
    axes[0].set_title("Quan hệ nhiệt độ thực (°C) và nhu cầu thuê xe")
    axes[0].set_xlabel("Nhiệt độ (°C)")
    axes[0].set_ylabel("Số lượt thuê (lượt/giờ)")
    axes[0].legend(fontsize=8)

    w_order = ["Quang đãng / Ít mây", "Sương mù / Nhiều mây", "Mưa nhẹ / Tuyết nhẹ"]
    sns.boxplot(data=df, x="weather_label", y="cnt", order=w_order, palette="Set2", hue="weather_label", legend=False, ax=axes[1])
    axes[1].set_title("Phân phối lượt thuê theo tình trạng thời tiết")
    axes[1].set_xlabel("Tình trạng thời tiết")
    axes[1].set_ylabel("Số lượt thuê (lượt/giờ)")
    axes[1].tick_params(axis="x", rotation=10)
    fig.suptitle(
        "Nhu cầu tăng mạnh theo nhiệt độ đến ngưỡng ~30°C và giảm sâu khi có mưa hoặc tuyết",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    p = figures_dir / "fig04_temp_weather_impact.png"
    _save(fig, p)
    saved.append(p.name)

    # -------------------------------------------------------------------------
    # Hình 5: Ma trận tương quan & Scree Plot PCA (D3)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    corr_cols = ["temp_c", "atemp_c", "hum_pct", "windspeed_kmh", "casual", "registered", "cnt"]
    corr_mat = df[corr_cols].corr()
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
    axes[0].set_title("Ma trận tương quan Pearson giữa các biến số")

    evr = health_report["health_after"]["pca_summary"]["explained_variance_ratio"]
    cum_evr = health_report["health_after"]["pca_summary"]["cumulative_variance_ratio"]
    comps = np.arange(1, len(evr) + 1)
    axes[1].bar(comps, [v * 100 for v in evr], color="#4c72b0", alpha=0.8, label="Phương sai từng thành phần")
    axes[1].plot(comps, [v * 100 for v in cum_evr], color="#d62728", marker="o", lw=2, label="Phương sai tích lũy (%)")
    axes[1].axhline(85, color="gray", linestyle="--", label="Ngưỡng 85%")
    axes[1].set_title("Biểu đồ Scree Plot PCA (6 đặc trưng khí tượng & giờ)")
    axes[1].set_xlabel("Thành phần chính (PC)")
    axes[1].set_ylabel("Tỷ lệ phương sai giải thích (%)")
    axes[1].set_xticks(comps)
    axes[1].set_ylim(0, 105)
    axes[1].legend()

    fig.suptitle(
        "Nhiệt độ & nhiệt độ cảm nhận dư thừa (r = 0.99); 4 thành phần PCA giữ lại >92% thông tin",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    p = figures_dir / "fig05_correlation_pca.png"
    _save(fig, p)
    saved.append(p.name)

    # -------------------------------------------------------------------------
    # Hình 6: Luật kết hợp mạnh dẫn tới Nhu cầu Cao / Thấp (D4a)
    # -------------------------------------------------------------------------
    top_rules = demand_rules.head(10).copy()
    top_rules["rule_str"] = top_rules["antecedents"] + " → " + top_rules["consequents"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    sc = axes[0].scatter(
        demand_rules["support"],
        demand_rules["confidence"],
        c=demand_rules["lift"],
        s=demand_rules["kulczynski"] * 220,
        cmap="viridis",
        alpha=0.8,
        edgecolors="black",
        linewidth=0.5,
    )
    plt.colorbar(sc, ax=axes[0], label="Lift")
    axes[0].set_title("Phân bố luật kết hợp theo Support, Confidence và Lift")
    axes[0].set_xlabel("Support")
    axes[0].set_ylabel("Confidence")

    y_pos = np.arange(len(top_rules))
    colors = ["#d62728" if "Cao" in c else "#1f77b4" for c in top_rules["consequents"]]
    axes[1].barh(y_pos, top_rules["lift"], color=colors)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(top_rules["rule_str"], fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].axvline(1.0, color="gray", linestyle="--")
    axes[1].set_title("Top 10 luật kết hợp mạnh nhất theo Lift (Đỏ: Cao, Xanh: Thấp)")
    axes[1].set_xlabel("Lift")

    fig.suptitle(
        "Luật kết hợp xác nhận Cao điểm chiều + Thời tiết tốt đẩy nhu cầu tăng cao gấp >2 lần",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    p = figures_dir / "fig06_association_rules.png"
    _save(fig, p)
    saved.append(p.name)

    # -------------------------------------------------------------------------
    # Hình 7: So sánh hiệu năng các mô hình hồi quy (D4b)
    # -------------------------------------------------------------------------
    reg_sorted = reg_res.sort_values("RMSE", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    y_pos = np.arange(len(reg_sorted))
    axes[0].barh(y_pos - 0.18, reg_sorted["RMSE"], height=0.35, color="#d62728", label="RMSE (lượt/giờ)")
    axes[0].barh(y_pos + 0.18, reg_sorted["MAE"], height=0.35, color="#ff7f0e", label="MAE (lượt/giờ)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(reg_sorted["model"], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Sai số (lượt thuê/giờ, càng thấp càng tốt)")
    axes[0].set_title("So sánh sai số RMSE & MAE trên tập kiểm thử (20% cuối)")
    axes[0].legend()

    axes[1].barh(y_pos, reg_sorted["R2"], color="#2ca02c")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(reg_sorted["model"], fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("Hệ số xác định R² (càng gần 1 càng tốt)")
    axes[1].set_title("So sánh R² trên tập kiểm thử")
    for i, v in enumerate(reg_sorted["R2"]):
        axes[1].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")

    best_row = reg_sorted.iloc[0]
    fig.suptitle(
        f"{best_row['model']} đạt hiệu năng tốt nhất (RMSE = {best_row['RMSE']:.1f}, R² = {best_row['R2']:.3f})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    p = figures_dir / "fig07_regression_comparison.png"
    _save(fig, p)
    saved.append(p.name)

    # -------------------------------------------------------------------------
    # Hình 8: Dự báo thực tế 7 ngày mẫu & Phân tích lỗi theo giờ (D4b)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    sample_7d = test_pred.iloc[: 24 * 7]
    axes[0].plot(sample_7d["datetime"], sample_7d["cnt"], color="#1f77b4", lw=1.8, label="Thực tế (cnt)")
    axes[0].plot(sample_7d["datetime"], sample_7d["pred_rf_split"], color="#d62728", lw=1.5, linestyle="--", label="Dự báo (RF tách Casual+Reg)")
    axes[0].set_title("Thực tế vs Dự báo trong 7 ngày đầu tập kiểm thử")
    axes[0].set_xlabel("Thời gian")
    axes[0].set_ylabel("Số lượt thuê (lượt/giờ)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend()

    err_by_hr = test_pred.groupby("hr")["abs_error"].mean()
    axes[1].bar(err_by_hr.index, err_by_hr.values, color="#ff7f0e")
    axes[1].set_title("Sai số tuyệt đối trung bình (MAE) theo từng giờ trong ngày")
    axes[1].set_xlabel("Giờ trong ngày (0–23h)")
    axes[1].set_ylabel("MAE (lượt/giờ)")
    axes[1].set_xticks(range(0, 24, 2))

    fig.suptitle(
        "Mô hình bám sát nhịp 2 đỉnh theo giờ; sai số tập trung chủ yếu ở khung cao điểm 17–18h",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    p = figures_dir / "fig08_actual_vs_pred_residuals.png"
    _save(fig, p)
    saved.append(p.name)

    # -------------------------------------------------------------------------
    # Hình 9: Phân lớp giờ cao điểm - Confusion Matrix & ROC/PR Curves (D4b)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    cm = np.array(mod_summary["best_confusion_matrix_rf"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Bình thường (0)", "Cao điểm (1)"],
        yticklabels=["Bình thường (0)", "Cao điểm (1)"],
        ax=axes[0],
    )
    axes[0].set_title("Ma trận nhầm lẫn - Random Forest (Phân lớp giờ cao điểm)")
    axes[0].set_xlabel("Nhãn dự đoán")
    axes[0].set_ylabel("Nhãn thực tế")

    for name, rdata in mod_summary["roc_curves"].items():
        if "scikit-learn" in name:
            continue
        axes[1].plot(rdata["fpr"], rdata["tpr"], lw=2, label=f"{name} (AUC = {rdata['auc']:.3f})")
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", label="Ngẫu nhiên (AUC = 0.500)")
    axes[1].set_title("Đường cong ROC so sánh các họ thuật toán phân lớp")
    axes[1].set_xlabel("False Positive Rate (FPR)")
    axes[1].set_ylabel("True Positive Rate (TPR / Recall)")
    axes[1].legend(fontsize=8.5)

    match_pct = mod_summary["scratch_knn_verification"]["prediction_match_rate"] * 100
    fig.suptitle(
        f"Phân lớp giờ cao điểm đạt ROC-AUC > 0.96; k-NN tự lập trình khớp {match_pct:.1f}% với scikit-learn",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    p = figures_dir / "fig09_classification_roc_cm.png"
    _save(fig, p)
    saved.append(p.name)

    # -------------------------------------------------------------------------
    # Hình 10: Tầm quan trọng thuộc tính (Feature Importance)
    # -------------------------------------------------------------------------
    top_fi = fi_df.head(10).copy()
    top_fi["clean_name"] = (
        top_fi["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(data=top_fi, x="importance", y="clean_name", palette="viridis", hue="clean_name", legend=False, ax=ax)
    ax.set_title("Giờ trong ngày, nhiệt độ, năm và trạng thái ngày làm việc chi phối >80% nhu cầu thuê xe")
    ax.set_xlabel("Mức độ quan trọng (Feature Importance - Random Forest)")
    ax.set_ylabel("Đặc trưng đầu vào")
    for i, v in enumerate(top_fi["importance"]):
        ax.text(v + 0.005, i, f"{v*100:.1f}%", va="center", fontsize=9)
    p = figures_dir / "fig10_feature_importance.png"
    _save(fig, p)
    saved.append(p.name)

    # -------------------------------------------------------------------------
    # Hình 11: Phân cụm ngày theo biểu đồ 24 giờ (Elbow/Silhouette + Hồ sơ cụm)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ax1 = axes[0]
    ax1.plot(k_eval["k"], k_eval["inertia_wcss"], marker="o", color="#1f77b4", lw=2, label="WCSS (Elbow)")
    ax1.set_xlabel("Số cụm k")
    ax1.set_ylabel("WCSS (Inertia)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.axvline(3, color="gray", linestyle="--", label="Chọn k = 3")

    ax2 = ax1.twinx()
    ax2.plot(k_eval["k"], k_eval["silhouette"], marker="s", color="#d62728", lw=2, linestyle="--", label="Silhouette Score")
    ax2.set_ylabel("Silhouette Score", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax1.set_title("Chọn số cụm k bằng phương pháp Elbow và Silhouette")

    hour_cols = [f"hr_{h:02d}" for h in range(24)]
    palette = ["#d62728", "#1f77b4", "#2ca02c"]
    for idx, (cname, grp) in enumerate(daily_clust.groupby("cluster_name")):
        mean_prof = grp[hour_cols].mean().values
        axes[1].plot(range(24), mean_prof, marker="o", lw=2.2, color=palette[idx % len(palette)], label=f"{cname} (n={len(grp)})")
    axes[1].set_title("Biểu đồ phụ tải 24 giờ đại diện của 3 cụm ngày")
    axes[1].set_xlabel("Giờ trong ngày (0–23h)")
    axes[1].set_ylabel("Số lượt thuê trung bình (lượt/giờ)")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend(fontsize=8)

    fig.suptitle(
        "Phân cụm K-Means (k=3) tách rõ 3 kiểu ngày vận hành: Đi làm cao điểm, Đi làm thấp điểm và Cuối tuần",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    p = figures_dir / "fig11_clustering_profiles.png"
    _save(fig, p)
    saved.append(p.name)

    # -------------------------------------------------------------------------
    # Hình 12: Chuỗi thời gian nhu cầu theo ngày, Xu hướng & Bất thường (Bão Sandy)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13.5, 5.0))
    ax.plot(ts_daily["dteday"], ts_daily["cnt"], color="#aec7e8", lw=1.1, label="Tổng lượt thuê theo ngày")
    ax.plot(ts_daily["dteday"], ts_daily["trend"], color="#1f77b4", lw=2.5, label="Xu hướng (Trend)")

    anom = ts_daily[ts_daily["is_anomaly"]]
    ax.scatter(anom["dteday"], anom["cnt"], color="#d62728", s=45, zorder=5, label=f"Ngày bất thường (|Z| ≥ 2.5, n={len(anom)})")

    # Chú thích sự kiện Bão Sandy (29-30/10/2012) nếu có trong tập bất thường
    sandy = anom[anom["dteday"].dt.strftime("%Y-%m-%d").isin(["2012-10-29", "2012-10-30"])]
    if not sandy.empty:
        row_s = sandy.iloc[0]
        ax.annotate(
            f"Bão Sandy ({row_s['dteday'].strftime('%d/%m/%Y')}: {int(row_s['cnt'])} lượt)",
            xy=(row_s["dteday"], row_s["cnt"]),
            xytext=(row_s["dteday"] - pd.Timedelta(days=110), row_s["cnt"] + 1200),
            arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.5},
            fontsize=9.5,
            fontweight="bold",
            color="#d62728",
        )

    yoy = d4c_summary["time_series"]["yoy_growth_pct"]
    ax.set_title(
        f"Nhu cầu tăng trưởng +{yoy:.1f}% từ 2011 sang 2012; phát hiện rõ cú sụt giảm đột ngột do Bão Sandy (10/2012)"
    )
    ax.set_xlabel("Ngày (01/2011 – 12/2012)")
    ax.set_ylabel("Tổng lượt thuê trong ngày (lượt/ngày)")
    ax.legend()
    p = figures_dir / "fig12_timeseries_anomalies.png"
    _save(fig, p)
    saved.append(p.name)

    return saved
