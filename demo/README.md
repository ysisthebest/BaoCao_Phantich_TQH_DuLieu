# Kịch bản Chạy Minh họa 5 Phút & Chuẩn bị Vấn đáp (PT05)

## 1. Mở nhanh Dashboard
Nhấp đúp **`run_demo.cmd`** tại thư mục gốc, hoặc chạy trong PowerShell:
```powershell
python -m streamlit run app.py
```
Truy cập **http://localhost:8501** (Dashboard nạp sẵn dữ liệu và mô hình đã huấn luyện, mở lên ngay lập tức).

---

## 2. Kịch bản chạy minh họa 5 phút (theo Mục 7 đề cương)

| Thời gian | Thao tác trực tiếp | Ý chính cần trình bày |
|---|---|---|
| **0:00 – 0:50** | Mở trang **Dashboard** (bật thử Dark/Light Mode) | Giới thiệu 4 KPI chính (3,29M lượt thuê, tăng trưởng +64,9% năm 2012, khách đăng ký 81,2%, đỉnh 17h), cơ cấu 4 mùa và 3 vòng tròn độ tin cậy (`R²`, `ROC-AUC`). |
| **0:50 – 1:40** | Dùng **Bộ lọc nghiệp vụ** ở sidebar: chọn `Ngày làm việc` vs `Cuối tuần / Lễ`, chọn mùa `Hè` vs `Đông` | Chỉ ra biểu đồ nhu cầu theo giờ biến đổi tức thì: ngày đi làm có **2 đỉnh 8h & 17–18h**, cuối tuần có **1 đỉnh 12–16h** với tỉ lệ khách vãng lai tăng mạnh. |
| **1:40 – 2:40** | Chuyển sang trang **Dự báo What-If** | Kéo thanh trượt mô phỏng 2 tình huống (ví dụ 17h trời quang 25°C ngày đi làm → báo **CAO ĐIỂM**, so với 3h sáng mưa nhẹ → báo **BÌNH THƯỜNG**). Nêu mô hình RF tách riêng `Casual + Registered` đạt `RMSE = 80.76, R² = 0.8658` (vượt xa Baseline) và k-NN tự cài khớp **100%** `scikit-learn`. |
| **2:40 – 3:45** | Chuyển sang trang **Luật kết hợp (Apriori)** & **Phân cụm & Chuỗi thời gian** | Kéo slider đổi `min_sup` / `min_conf` và đổi số cụm `k` ngay trên web; chỉ ra **Bão Sandy (29/10/2012: 22 lượt, Z = -3.34)** trên biểu đồ chuỗi thời gian. |
| **3:45 – 5:00** | Chạy lệnh đổi tham số trên terminal theo yêu cầu giảng viên | Chạy 2 lệnh demo bên dưới (ghi ra file `demo_*.csv` riêng, **không ghi đè** kết quả chốt của báo cáo). |

### Lệnh chạy đổi tham số tại chỗ (theo yêu cầu giảng viên)
```powershell
python run_all.py --stage rules --min-sup 0.08 --min-conf 0.65
python run_all.py --stage cluster --k 4
```
Kiểm chứng nhanh toàn bộ hệ thống bằng kiểm thử tự động:
```powershell
python -m pytest -q
```

---

## 3. Ảnh chụp bằng chứng giao diện (nộp kèm Mục 3.4)
Trước khi nén nộp, chụp 3 ảnh màn hình Dashboard lưu vào thư mục `demo/`:
- `demo/01_dashboard_overview.png` (Tổng quan 1 màn hình)
- `demo/02_dashboard_whatif.png` (Mô phỏng dự báo What-If & bảng so sánh mô hình)
- `demo/03_dashboard_cluster_ts.png` (Phân cụm 24h & Chuỗi thời gian phát hiện Bão Sandy)

---

## 4. Câu hỏi vấn đáp trọng tâm cho PT05 (Phụ lục D & Phần phụ trách)
1. **D2–D3:** Tại sao phải kiểm tra chuỗi giờ liên tục? (Phát hiện 165 giờ thiếu). Vì sao chọn nội suy tuyến tính thay vì trung vị tháng-giờ cho `windspeed = 0`? (`RMSE = 4.08` so với `6.80 km/h`). Vì sao loại `atemp`? (Tương quan `r = 0.9877` gây đa cộng tuyến).
2. **D4a:** Tính chất Apriori giúp tỉa ứng viên thế nào? Vì sao không chỉ dùng Support & Confidence mà cần thêm Lift, Kulczynski (bất biến null) và IR?
3. **D4b:** Thế nào là rò rỉ dữ liệu và nhóm đã tránh ra sao? (Chia 80/20 theo thời gian **trước** khi fit `StandardScaler`/`OneHotEncoder` và tính ngưỡng `Q75` giờ cao điểm **chỉ trên tập train**). Vì sao tách riêng 2 mô hình cho `casual` và `registered` lại giảm sai số?
4. **D4c:** Vì sao phải chuẩn hóa 24 cột giờ trước khi chạy K-Means? So sánh K-Means, Ward và DBSCAN trên dữ liệu 723 ngày. Phát hiện Bão Sandy bằng Z-score cửa sổ trượt hoạt động như thế nào?
