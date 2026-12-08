"""
Script chạy toàn bộ hoặc từng giai đoạn pipeline PT05 (cố định random_state=42).

Ví dụ sử dụng:
  - Chạy toàn bộ pipeline:
      python run_all.py
  - Chạy riêng 1 giai đoạn:
      python run_all.py --stage preprocess
      python run_all.py --stage rules
      python run_all.py --stage model
      python run_all.py --stage cluster
      python run_all.py --stage visualize
  - Demo đổi tham số trực tiếp lúc thi (ghi ra file tiền tố demo_ để KHÔNG ghi đè kết quả chốt):
      python run_all.py --stage rules --min-sup 0.08 --min-conf 0.65
      python run_all.py --stage cluster --k 4
"""

from __future__ import annotations

import argparse
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
from pathlib import Path
import time

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.preprocessing import run_preprocessing
from src.apriori_scratch import (
    apriori_from_scratch,
    build_transactions,
    generate_rules_from_scratch,
    run_association_mining,
)
from src.modeling import run_modeling
from src.clustering_ts import build_daily_24h_profiles, run_clustering_and_timeseries
from src.visualize import generate_all_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PT05 Bike Sharing Analysis Pipeline")
    parser.add_argument(
        "--stage",
        choices=["all", "preprocess", "rules", "model", "cluster", "visualize"],
        default="all",
        help="Chọn giai đoạn cần chạy (mặc định: all)",
    )
    parser.add_argument(
        "--min-sup",
        type=float,
        default=None,
        help="Thử nghiệm min_support cho Apriori (ghi ra outputs/reports/demo_rules.csv, không ghi đè file chốt)",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=None,
        help="Thử nghiệm min_confidence cho Apriori (dùng cùng --stage rules)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Thử nghiệm số cụm k cho K-Means (ghi ra outputs/reports/demo_clusters.csv, không ghi đè file chốt)",
    )
    return parser.parse_args()


def _load_clean_df(processed_dir: Path, raw_dir: Path, reports_dir: Path) -> pd.DataFrame:
    clean_path = processed_dir / "hour_clean.csv"
    if not clean_path.exists():
        return run_preprocessing(raw_dir, processed_dir, reports_dir)
    return pd.read_csv(clean_path, parse_dates=["datetime"])


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    reports_dir = root / "outputs" / "reports"
    figures_dir = root / "outputs" / "figures"
    models_dir = root / "outputs" / "models"

    # Chế độ chạy thử tham số riêng lúc demo (KHÔNG ghi đè kết quả báo cáo)
    if args.stage == "rules" and (args.min_sup is not None or args.min_conf is not None):
        min_sup = args.min_sup if args.min_sup is not None else 0.05
        min_conf = args.min_conf if args.min_conf is not None else 0.60
        df_clean = _load_clean_df(processed_dir, raw_dir, reports_dir)
        txs = build_transactions(df_clean)
        freq = apriori_from_scratch(txs, min_support=min_sup, max_len=4)
        rules = generate_rules_from_scratch(freq, min_confidence=min_conf).drop(
            columns=["antecedents_set", "consequents_set"], errors="ignore"
        )
        demand_rules = rules[rules["consequents"].isin(["Nhu_cau_Cao", "Nhu_cau_Thap"])]
        out_path = reports_dir / f"demo_rules_sup{min_sup}_conf{min_conf}.csv"
        demand_rules.to_csv(out_path, index=False)
        print(f"=== [DEMO RULES] min_sup={min_sup}, min_conf={min_conf} ===")
        print(f"  -> Tập mục phổ biến: {len(freq)} | Tổng luật: {len(rules)} | Luật mục tiêu nhu cầu: {len(demand_rules)}")
        print(f"  -> Đã lưu file thử nghiệm (không ghi đè file chốt): {out_path.name}")
        if not demand_rules.empty:
            print(demand_rules.head(5).to_string(index=False))
        print(f"Hoàn tất trong {time.perf_counter() - t0:.2f}s.")
        return

    if args.stage == "cluster" and args.k is not None:
        k_val = args.k
        df_clean = _load_clean_df(processed_dir, raw_dir, reports_dir)
        daily_df = build_daily_24h_profiles(df_clean)
        hour_cols = [f"hr_{h:02d}" for h in range(24)]
        X_scaled = StandardScaler().fit_transform(daily_df[hour_cols])
        km = KMeans(n_clusters=k_val, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        daily_df["demo_cluster"] = labels
        summary = (
            daily_df.groupby("demo_cluster")
            .agg(
                so_ngay=("dteday", "count"),
                ti_le_ngay_lam_viec=("workingday", lambda s: round(float(s.mean() * 100), 1)),
                luot_thue_TB_ngay=("cnt_total", lambda s: round(float(s.mean()), 1)),
                gio_8h_TB=("hr_08", lambda s: round(float(s.mean()), 1)),
                gio_13h_TB=("hr_13", lambda s: round(float(s.mean()), 1)),
                gio_17h_TB=("hr_17", lambda s: round(float(s.mean()), 1)),
            )
            .reset_index()
        )
        out_path = reports_dir / f"demo_clusters_k{k_val}.csv"
        summary.to_csv(out_path, index=False)
        print(f"=== [DEMO CLUSTER] K-Means k={k_val} ===")
        print(f"  -> Silhouette Score = {sil:.4f} trên {len(daily_df)} ngày")
        print(f"  -> Đã lưu file thử nghiệm (không ghi đè file chốt): {out_path.name}")
        print(summary.to_string(index=False))
        print(f"Hoàn tất trong {time.perf_counter() - t0:.2f}s.")
        return

    # Chạy pipeline chuẩn (toàn bộ hoặc từng stage)
    df_clean = None
    if args.stage in ("all", "preprocess"):
        print("=== [1/5] Tiền xử lý & Báo cáo sức khỏe dữ liệu (D2-D3) ===")
        df_clean = run_preprocessing(raw_dir, processed_dir, reports_dir)
        print(f"  -> Đã lưu hour_clean.csv ({len(df_clean):,} dòng, {df_clean.shape[1]} cột)")

    if args.stage in ("all", "rules"):
        print("=== [2/5] Khai phá mẫu & Luật kết hợp - Apriori tự cài vs mlxtend (D4a) ===")
        df_clean = df_clean if df_clean is not None else _load_clean_df(processed_dir, raw_dir, reports_dir)
        demand_rules, ver = run_association_mining(df_clean, reports_dir)
        print(
            f"  -> Tập phổ biến khớp 100%: {ver['freq_itemsets_exact_match']} "
            f"({ver['n_freq_itemsets_scratch']} tập), Luật khớp 100%: {ver['rules_exact_match']} "
            f"({len(demand_rules)} luật mục tiêu nhu cầu)"
        )

    if args.stage in ("all", "model"):
        print("=== [3/5] Dự đoán số lượt thuê & Phân lớp giờ cao điểm (D4b) ===")
        df_clean = df_clean if df_clean is not None else _load_clean_df(processed_dir, raw_dir, reports_dir)
        mod_sum = run_modeling(df_clean, reports_dir, models_dir)
        print(
            f"  -> k-NN tự cài khớp scikit-learn: "
            f"{mod_sum['scratch_knn_verification']['prediction_match_rate']*100:.2f}%"
        )
        comb = mod_sum["separate_user_models"]["combined_cnt_metrics"]
        print(
            f"  -> RF tách Casual + Registered: MAE={comb['MAE']}, RMSE={comb['RMSE']}, R2={comb['R2']}"
        )

    if args.stage in ("all", "cluster"):
        print("=== [4/5] Phân cụm 24h & Phân tích chuỗi thời gian (D4c) ===")
        df_clean = df_clean if df_clean is not None else _load_clean_df(processed_dir, raw_dir, reports_dir)
        d4c_sum = run_clustering_and_timeseries(df_clean, processed_dir, reports_dir)
        print(
            f"  -> Đã phân cụm {d4c_sum['clustering']['n_days_clustered']} ngày (k={d4c_sum['clustering']['chosen_k']}); "
            f"Phát hiện {d4c_sum['time_series']['n_anomalies_detected']} ngày bất thường; "
            f"Tăng trưởng 2011->2012: +{d4c_sum['time_series']['yoy_growth_pct']}%"
        )

    if args.stage in ("all", "visualize"):
        print("=== [5/5] Sinh 12 biểu đồ trực quan hóa (300 DPI) ===")
        figs = generate_all_figures(processed_dir, reports_dir, figures_dir)
        print(f"  -> Đã tạo thành công {len(figs)} biểu đồ trong outputs/figures/")

    print(f"\nHOÀN TẤT ({args.stage}) TRONG {time.perf_counter() - t0:.1f} GIÂY!")


if __name__ == "__main__":
    main()
