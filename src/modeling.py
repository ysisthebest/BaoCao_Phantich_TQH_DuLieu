"""
Giai đoạn D4b: Phân lớp và Dự đoán (Chương 4 - Trọng tâm PT05).
- Chia tập train/test theo trình tự thời gian (80% đầu làm train, 20% cuối làm test)
  TRƯỚC mọi bước tiền xử lý có học (StandardScaler, OneHotEncoder) để chống rò rỉ dữ liệu.
- Sử dụng Pipeline + K-Fold CV (k=5) trên tập train để chọn tham số.
- Dự đoán số lượt thuê (Hồi quy): Ridge, DecisionTree, k-NN, RandomForest
  + Mô hình tách riêng khách vãng lai (casual) và khách đăng ký (registered).
- Phân lớp giờ cao điểm (is_peak): k-NN tự lập trình (đối chiếu 1-1 với scikit-learn),
  DecisionTreeClassifier, RandomForestClassifier.
- Lưu toàn bộ kết quả đánh giá, dự báo, ROC/PR curve, feature importance và phân tích lỗi.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.classifier_scratch import ScratchKNNClassifier

RANDOM_STATE = 42

NUM_FEATURES = [
    "yr",
    "temp_c",
    "hum_pct",
    "windspeed_kmh",
    "hr_sin",
    "hr_cos",
    "mnth_sin",
    "mnth_cos",
    "weekday_sin",
    "weekday_cos",
    "hr",
]
CAT_FEATURES = ["season", "holiday", "workingday", "weathersit_clean"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_pred_clipped = np.clip(y_pred, 0, None)
    mae = float(mean_absolute_error(y_true, y_pred_clipped))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred_clipped)))
    r2 = float(r2_score(y_true, y_pred_clipped))
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)}


def run_modeling(df_clean: pd.DataFrame, reports_dir: Path, models_dir: Path) -> Dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = df_clean.sort_values("datetime").reset_index(drop=True)

    # 1. Chia tập train/test theo thời gian (80% / 20%) TRƯỚC mọi tiền xử lý có học
    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train = train_df[ALL_FEATURES]
    X_test = test_df[ALL_FEATURES]
    y_train_cnt = train_df["cnt"].to_numpy()
    y_test_cnt = test_df["cnt"].to_numpy()

    # Ngưỡng giờ cao điểm (Q75) tính CHỈ trên tập train để tránh rò rỉ dữ liệu
    peak_threshold = float(train_df["cnt"].quantile(0.75))
    y_train_peak = (train_df["cnt"] >= peak_threshold).astype(int).to_numpy()
    y_test_peak = (test_df["cnt"] >= peak_threshold).astype(int).to_numpy()

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # =========================================================================
    # PHẦN A: DỰ ĐOÁN SỐ LƯỢT THUÊ THEO GIỜ (HỒI QUY)
    # =========================================================================
    reg_specs = {
        "Hồi quy tuyến tính (Ridge)": (
            Ridge(random_state=RANDOM_STATE),
            {"model__alpha": [0.1, 1.0, 10.0]},
        ),
        "Cây hồi quy (Decision Tree)": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {"model__max_depth": [8, 12, 16], "model__min_samples_leaf": [3, 5]},
        ),
        "k-NN hồi quy": (
            KNeighborsRegressor(),
            {"model__n_neighbors": [5, 9, 15], "model__weights": ["uniform", "distance"]},
        ),
        "Rừng ngẫu nhiên (Random Forest)": (
            RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1),
            {"model__max_depth": [14, 20], "model__min_samples_leaf": [1, 3]},
        ),
    }

    reg_results = []
    reg_predictions: Dict[str, np.ndarray] = {}
    best_rf_pipeline = None

    # Mô hình cơ sở (Baseline): dự đoán bằng trung bình tập train
    dummy_reg = DummyRegressor(strategy="mean")
    dummy_reg.fit(X_train, y_train_cnt)
    y_pred_dummy = dummy_reg.predict(X_test)
    reg_results.append(
        {
            "model": "Baseline (Trung bình tập train)",
            "best_params": {"strategy": "mean"},
            "cv_rmse": None,
            **_regression_metrics(y_test_cnt, y_pred_dummy),
        }
    )

    for name, (estimator, param_grid) in reg_specs.items():
        pipe = Pipeline([("prep", _build_preprocessor()), ("model", estimator)])
        gs = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        gs.fit(X_train, y_train_cnt)
        y_pred = np.clip(gs.predict(X_test), 0, None)
        metrics = _regression_metrics(y_test_cnt, y_pred)
        reg_predictions[name] = y_pred
        reg_results.append(
            {
                "model": name,
                "best_params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
                "cv_rmse": round(float(-gs.best_score_), 2),
                **metrics,
            }
        )
        if name == "Rừng ngẫu nhiên (Random Forest)":
            best_rf_pipeline = gs.best_estimator_

    # Mô hình tách riêng khách vãng lai (casual) & khách đăng ký (registered)
    best_rf_params = best_rf_pipeline.named_steps["model"].get_params()
    rf_casual = Pipeline(
        [
            ("prep", _build_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=120,
                    max_depth=best_rf_params["max_depth"],
                    min_samples_leaf=best_rf_params["min_samples_leaf"],
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )
    rf_registered = Pipeline(
        [
            ("prep", _build_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=120,
                    max_depth=best_rf_params["max_depth"],
                    min_samples_leaf=best_rf_params["min_samples_leaf"],
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )

    rf_casual.fit(X_train, train_df["casual"].to_numpy())
    rf_registered.fit(X_train, train_df["registered"].to_numpy())

    pred_casual = np.clip(rf_casual.predict(X_test), 0, None)
    pred_registered = np.clip(rf_registered.predict(X_test), 0, None)
    pred_combined = pred_casual + pred_registered

    metrics_casual = _regression_metrics(test_df["casual"].to_numpy(), pred_casual)
    metrics_registered = _regression_metrics(test_df["registered"].to_numpy(), pred_registered)
    metrics_combined = _regression_metrics(y_test_cnt, pred_combined)

    reg_results.append(
        {
            "model": "RF Tách riêng (Casual + Registered)",
            "best_params": {
                "max_depth": best_rf_params["max_depth"],
                "min_samples_leaf": best_rf_params["min_samples_leaf"],
            },
            "cv_rmse": None,
            **metrics_combined,
        }
    )

    reg_df = pd.DataFrame(reg_results).sort_values("RMSE").reset_index(drop=True)
    reg_df.to_csv(reports_dir / "d4b_regression_results.csv", index=False)

    # Lưu dự báo test để trực quan hóa & phân tích lỗi
    test_pred_df = test_df[["datetime", "dteday", "hr", "day_type", "season_label", "weather_label", "temp_c", "casual", "registered", "cnt"]].copy()
    test_pred_df["pred_rf_direct"] = reg_predictions["Rừng ngẫu nhiên (Random Forest)"]
    test_pred_df["pred_casual"] = pred_casual
    test_pred_df["pred_registered"] = pred_registered
    test_pred_df["pred_rf_split"] = pred_combined
    test_pred_df["pred_ridge"] = reg_predictions["Hồi quy tuyến tính (Ridge)"]
    test_pred_df["residual"] = test_pred_df["cnt"] - test_pred_df["pred_rf_split"]
    test_pred_df["abs_error"] = test_pred_df["residual"].abs()
    test_pred_df.to_csv(reports_dir / "d4b_test_predictions.csv", index=False)

    # Tầm quan trọng thuộc tính từ Random Forest
    prep_fitted = best_rf_pipeline.named_steps["prep"]
    feature_names = list(prep_fitted.get_feature_names_out())
    importances = best_rf_pipeline.named_steps["model"].feature_importances_
    fi_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    fi_df.to_csv(reports_dir / "d4b_feature_importance.csv", index=False)

    # Lưu mô hình cho Dashboard Streamlit (what-if simulator)
    with open(models_dir / "rf_casual.pkl", "wb") as f:
        pickle.dump(rf_casual, f)
    with open(models_dir / "rf_registered.pkl", "wb") as f:
        pickle.dump(rf_registered, f)

    # =========================================================================
    # PHẦN B: PHÂN LỚP GIỜ CAO ĐIỂM (is_peak) + ĐỐI CHIẾU k-NN TỰ CÀI
    # =========================================================================
    # Fit preprocessor CHỈ trên X_train cho k-NN tự cài & sklearn k-NN
    prep_cls = _build_preprocessor()
    X_train_proc = prep_cls.fit_transform(X_train)
    X_test_proc = prep_cls.transform(X_test)

    # 1. k-NN tự lập trình (k=7)
    knn_scratch = ScratchKNNClassifier(n_neighbors=7)
    knn_scratch.fit(X_train_proc, y_train_peak)
    y_pred_knn_scratch = knn_scratch.predict(X_test_proc)
    y_prob_knn_scratch = knn_scratch.predict_proba(X_test_proc)[:, 1]

    # 2. k-NN thư viện scikit-learn (k=7) để đối chiếu 1-1
    knn_sklearn = KNeighborsClassifier(n_neighbors=7, weights="uniform", metric="euclidean")
    knn_sklearn.fit(X_train_proc, y_train_peak)
    y_pred_knn_sklearn = knn_sklearn.predict(X_test_proc)
    y_prob_knn_sklearn = knn_sklearn.predict_proba(X_test_proc)[:, 1]

    knn_match_rate = float(np.mean(y_pred_knn_scratch == y_pred_knn_sklearn))
    knn_prob_max_diff = float(np.max(np.abs(y_prob_knn_scratch - y_prob_knn_sklearn)))

    # 3. Cây quyết định (Decision Tree) với CV
    dt_pipe = Pipeline(
        [("prep", _build_preprocessor()), ("model", DecisionTreeClassifier(random_state=RANDOM_STATE))]
    )
    dt_gs = GridSearchCV(
        dt_pipe,
        param_grid={"model__max_depth": [5, 8, 12], "model__min_samples_leaf": [5, 10]},
        cv=cv,
        scoring="f1",
        n_jobs=1,
    )
    dt_gs.fit(X_train, y_train_peak)
    y_pred_dt = dt_gs.predict(X_test)
    y_prob_dt = dt_gs.predict_proba(X_test)[:, 1]

    # 4. Rừng ngẫu nhiên (Random Forest Classifier) với CV
    rf_cls_pipe = Pipeline(
        [
            ("prep", _build_preprocessor()),
            ("model", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1)),
        ]
    )
    rf_cls_gs = GridSearchCV(
        rf_cls_pipe,
        param_grid={"model__max_depth": [10, 16], "model__min_samples_leaf": [1, 3]},
        cv=cv,
        scoring="f1",
        n_jobs=1,
    )
    rf_cls_gs.fit(X_train, y_train_peak)
    y_pred_rf_cls = rf_cls_gs.predict(X_test)
    y_prob_rf_cls = rf_cls_gs.predict_proba(X_test)[:, 1]

    # 0. Baseline (Lớp phổ biến nhất trên tập train)
    dummy_cls = DummyClassifier(strategy="most_frequent")
    dummy_cls.fit(X_train_proc, y_train_peak)
    y_pred_dummy_cls = dummy_cls.predict(X_test_proc)
    y_prob_dummy_cls = dummy_cls.predict_proba(X_test_proc)[:, 1]

    cls_models = {
        "Baseline (Lớp phổ biến)": (y_pred_dummy_cls, y_prob_dummy_cls),
        "k-NN tự cài (k=7)": (y_pred_knn_scratch, y_prob_knn_scratch),
        "k-NN scikit-learn (k=7)": (y_pred_knn_sklearn, y_prob_knn_sklearn),
        "Cây quyết định (Decision Tree)": (y_pred_dt, y_prob_dt),
        "Rừng ngẫu nhiên (Random Forest)": (y_pred_rf_cls, y_prob_rf_cls),
    }

    cls_results = []
    roc_data = {}
    pr_data = {}
    cm_best = None

    for name, (yp, yprob) in cls_models.items():
        cm = confusion_matrix(y_test_peak, yp)
        fpr, tpr, _ = roc_curve(y_test_peak, yprob)
        prec_c, rec_c, _ = precision_recall_curve(y_test_peak, yprob)
        roc_auc = float(roc_auc_score(y_test_peak, yprob))
        pr_auc = float(average_precision_score(y_test_peak, yprob))

        cls_results.append(
            {
                "model": name,
                "precision": round(float(precision_score(y_test_peak, yp, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test_peak, yp, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test_peak, yp, zero_division=0)), 4),
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            }
        )
        roc_data[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": roc_auc}
        pr_data[name] = {"precision": prec_c.tolist(), "recall": rec_c.tolist(), "ap": pr_auc}
        if name == "Rừng ngẫu nhiên (Random Forest)":
            cm_best = cm.tolist()

    cls_df = pd.DataFrame(cls_results)
    cls_df.to_csv(reports_dir / "d4b_classification_results.csv", index=False)

    summary = {
        "split_info": {
            "method": "Chronological 80/20 split (không rò rỉ tương lai)",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_period": f"{train_df['dteday'].min()} -> {train_df['dteday'].max()}",
            "test_period": f"{test_df['dteday'].min()} -> {test_df['dteday'].max()}",
            "peak_threshold_train_q75": peak_threshold,
            "test_peak_ratio": round(float(y_test_peak.mean()), 4),
        },
        "separate_user_models": {
            "casual_metrics": metrics_casual,
            "registered_metrics": metrics_registered,
            "combined_cnt_metrics": metrics_combined,
        },
        "scratch_knn_verification": {
            "k": 7,
            "prediction_match_rate": round(knn_match_rate, 6),
            "max_proba_abs_diff": round(knn_prob_max_diff, 8),
        },
        "best_confusion_matrix_rf": cm_best,
        "roc_curves": roc_data,
        "pr_curves": pr_data,
    }

    with open(reports_dir / "d4b_modeling_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary
