"""
Thuật toán phân lớp k-NN tự lập trình từ đầu (Mục 3.1 - CLO4).
Sử dụng khoảng cách Euclid (vector hóa với NumPy để chạy nhanh trên 17.379 bản ghi)
và đối chiếu trực tiếp với sklearn.neighbors.KNeighborsClassifier.
"""

from __future__ import annotations

import numpy as np


class ScratchKNNClassifier:
    """
    Cài đặt k-Nearest Neighbors (k-NN) phân lớp nhị phân/đa lớp từ đầu bằng NumPy.
    Hỗ trợ trọng số 'uniform' (bỏ phiếu đa số) và dự đoán xác suất (predict_proba)
    để tính đường ROC-AUC và Precision-Recall.
    """

    def __init__(self, n_neighbors: int = 7, batch_size: int = 512):
        self.n_neighbors = n_neighbors
        self.batch_size = batch_size
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ScratchKNNClassifier":
        self.X_train_ = np.asarray(X, dtype=np.float64)
        self.y_train_ = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(self.y_train_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_ is None or self.y_train_ is None or self.classes_ is None:
            raise RuntimeError("Mô hình chưa được gọi fit().")

        X_test = np.asarray(X, dtype=np.float64)
        n_test = X_test.shape[0]
        n_classes = len(self.classes_)
        probs = np.zeros((n_test, n_classes), dtype=np.float64)

        train_sq = np.sum(self.X_train_ ** 2, axis=1)

        # Tính theo batch để tiết kiệm bộ nhớ RAM
        for start in range(0, n_test, self.batch_size):
            end = min(start + self.batch_size, n_test)
            X_batch = X_test[start:end]
            test_sq = np.sum(X_batch ** 2, axis=1, keepdims=True)
            # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
            dists_sq = np.maximum(test_sq + train_sq - 2.0 * (X_batch @ self.X_train_.T), 0.0)
            nn_idx = np.argpartition(dists_sq, kth=self.n_neighbors - 1, axis=1)[:, : self.n_neighbors]
            nn_labels = self.y_train_[nn_idx]

            for c_idx, cls in enumerate(self.classes_):
                probs[start:end, c_idx] = np.mean(nn_labels == cls, axis=1)

        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
