"""
Bộ kiểm thử tự động (pytest) cho PT05:
- Kiểm tra hợp đồng dữ liệu trước & sau tiền xử lý (không thiếu, không âm, cnt = casual + registered).
- Kiểm tra thuật toán Apriori tự lập trình khớp 100% với mlxtend.
- Kiểm tra thuật toán k-NN tự lập trình khớp 100% với scikit-learn.
- Kiểm tra không rò rỉ dữ liệu thời gian ở bước chia tập train/test (D4b).
- Kiểm tra đầy đủ sản phẩm đầu ra (12 biểu đồ, bảng kết quả, mô hình đã lưu).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from src.apriori_scratch import build_transactions, verify_against_mlxtend
from src.classifier_scratch import ScratchKNNClassifier

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "outputs" / "reports"
FIGURES_DIR = ROOT / "outputs" / "figures"
MODELS_DIR = ROOT / "outputs" / "models"


def test_processed_data_contract():
    df = pd.read_csv(PROCESSED_DIR / "hour_clean.csv")
    assert len(df) == 17379
    assert df.isna().sum().sum() == 0
    assert (df["cnt"] == df["casual"] + df["registered"]).all()
    assert (df["hum_pct"] > 0).all()
    assert (df["windspeed_kmh"] > 0).all()
    assert set(df["weathersit_clean"].unique()).issubset({1, 2, 3})


def test_apriori_scratch_matches_mlxtend_exactly():
    df = pd.read_csv(PROCESSED_DIR / "hour_clean.csv").head(3000)
    txs = build_transactions(df)
    _, ver = verify_against_mlxtend(txs, min_support=0.08, min_confidence=0.60, max_len=3)
    assert ver["freq_itemsets_exact_match"] is True
    assert ver["rules_exact_match"] is True
    assert ver["max_support_abs_diff"] == 0.0


def test_knn_scratch_matches_sklearn_exactly():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(300, 6))
    y_train = (X_train[:, 0] + X_train[:, 1] > 0).astype(int)
    X_test = rng.normal(size=(100, 6))

    scratch = ScratchKNNClassifier(n_neighbors=7).fit(X_train, y_train)
    sk = KNeighborsClassifier(n_neighbors=7, weights="uniform", metric="euclidean").fit(X_train, y_train)

    assert np.array_equal(scratch.predict(X_test), sk.predict(X_test))
    assert np.allclose(scratch.predict_proba(X_test), sk.predict_proba(X_test), atol=1e-8)


def test_chronological_split_no_future_leakage():
    with open(REPORTS_DIR / "d4b_modeling_summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    train_end = summary["split_info"]["train_period"].split(" -> ")[1]
    test_start = summary["split_info"]["test_period"].split(" -> ")[0]
    assert train_end <= test_start
    assert summary["scratch_knn_verification"]["prediction_match_rate"] == 1.0


def test_all_deliverables_exist():
    figs = list(FIGURES_DIR.glob("fig*.png"))
    assert len(figs) >= 12
    assert (MODELS_DIR / "rf_casual.pkl").exists()
    assert (MODELS_DIR / "rf_registered.pkl").exists()
    for fname in [
        "d2_d3_health_report.json",
        "d4a_verification.json",
        "d4b_regression_results.csv",
        "d4b_classification_results.csv",
        "d4c_cluster_profiles.csv",
        "d4c_summary.json",
    ]:
        assert (REPORTS_DIR / fname).exists(), f"Thiếu file {fname}"


if __name__ == "__main__":
    tests = [
        test_processed_data_contract,
        test_apriori_scratch_matches_mlxtend_exactly,
        test_knn_scratch_matches_sklearn_exactly,
        test_chronological_split_no_future_leakage,
        test_all_deliverables_exist,
    ]
    for fn in tests:
        fn()
        print(f"PASSED: {fn.__name__}")
    print(f"\nALL {len(tests)} TESTS PASSED!")
