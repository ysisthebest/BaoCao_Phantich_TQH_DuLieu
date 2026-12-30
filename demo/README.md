# 🎬 Kịch bản Chạy Minh họa 5 Phút & Ảnh Chụp Giao diện (PT05)

**Hệ thống:** Dashboard Điều phối **Thuê Xe Đạp TVT (Nhóm 02 – Lớp D18CNPM5)**  
**Học phần:** Phân tích và Trực quan hóa Dữ liệu (004759)

---

## 1. Mở nhanh Dashboard khi thuyết trình
Tại thư mục gốc dự án, nhấp đúp **[`run_demo.cmd`](../run_demo.cmd)** hoặc chạy trong PowerShell:

```powershell
python -m streamlit run app.py
```
Truy cập **http://localhost:8501** *(ứng dụng nạp sẵn dữ liệu & mô hình, chạy 100% offline không phụ thuộc Wi-Fi phòng thi)*.

---

## 2. Kịch bản chạy minh họa 5 phút (theo Mục 7 đề cương)

| Thời gian | Thao tác trực tiếp | Ý chính cần trình bày |
|---|---|---|
| **0:00 – 0:45** | Mở trang **Dashboard** (chuyển thử Dark/Light Mode) | Giới thiệu 4 KPI chính (3,29M lượt, tăng +64,9%, khách đăng ký 81,2%, đỉnh 17:00), cơ cấu 4 mùa, 3 vòng tròn độ tin cậy (`R² = 87%`, `ROC-AUC = 97%`) và bộ lọc nghiệp vụ `st.pills`. |
| **0:45 – 1:45** | Mở trang **Realtime Hà Nội (Live)** | Chọn khu vực **Cầu Giấy – ĐH Điện Lực** hoặc **Toàn TP. Hà Nội**; xem trực tiếp nhiệt độ, xác suất mưa, chỉ số bụi mịn **PM2.5 / US AQI** hiện tại, biểu đồ dự báo 48h quy đổi theo quy mô đội xe TNGo Hà Nội và bản tin khuyến nghị phân bổ theo khu vực trọng điểm. |
| **1:45 – 2:45** | Mở trang **Dự báo What-If** | Kéo thanh trượt thời tiết & **Công suất đội xe** để xem đường cong dự báo 24h và cảnh báo thiếu xe; bật nhanh tab **ROC / PR / Confusion Matrix** chứng minh `k-NN` tự cài khớp **100%** `scikit-learn` và RF tách đạt `R² = 0,8658`. |
| **2:45 – 3:45** | Mở trang **Luật kết hợp (Apriori)** & **Phân cụm & Chuỗi thời gian** | Kéo slider đổi `min_sup`/`min_conf`/`min_lift` xem **Đồ thị Mạng Luật**; đổi trực tiếp thuật toán `K-Means / Ward / DBSCAN` và kéo ngưỡng `|Z-Score|` chỉ ra **Bão Sandy (29/10/2012: 22 lượt, Z = -3,34)**. |
| **3:45 – 5:00** | Chạy lệnh đổi tham số trên Terminal theo yêu cầu giảng viên | Chạy các lệnh CLI bên dưới (xuất file `demo_*.csv` riêng, **không ghi đè** số liệu chốt của báo cáo) và chạy bộ kiểm thử tự động `5/5 PASSED`. |

### Lệnh chạy minh họa trên Terminal (~1–2 giây/lệnh)
```powershell
# Đổi ngưỡng Apriori (không ghi đè file chốt)
python run_all.py --stage rules --min-sup 0.08 --min-conf 0.65

# Đổi số cụm K-Means (không ghi đè file chốt)
python run_all.py --stage cluster --k 4

# Kiểm chứng nhanh 5/5 test tự động (dữ liệu, Apriori/k-NN khớp 100%, không rò rỉ)
python -B -m tests.test_pipeline
```

---

## 3. Bằng chứng giao diện Dashboard (Mục 3.4)

### 3.1. Màn hình tổng quan 1 màn hình (`01_dashboard_overview.png`)
![Dashboard Tổng quan](01_dashboard_overview.png)

### 3.2. Công cụ mô phỏng dự báo What-If & So sánh mô hình (`02_dashboard_whatif.png`)
![Dự báo What-If](02_dashboard_whatif.png)

### 3.3. Phân cụm 24 giờ & Chuỗi thời gian phát hiện Bão Sandy (`03_dashboard_cluster_ts.png`)
![Phân cụm và Chuỗi thời gian](03_dashboard_cluster_ts.png)

---

## 4. Câu hỏi vấn đáp trọng tâm cần nắm chắc (4/10 điểm)

1. **Tiền xử lý (D2–D3)**: Vì sao phát hiện 165 giờ thiếu? Tại sao chọn **nội suy tuyến tính** (`RMSE = 4,08`) thay vì **trung vị tháng–giờ** (`RMSE = 6,80`) cho `windspeed = 0`? Tại sao giữ nguyên 505 giờ cao điểm thay vì xóa ngoại lệ IQR? Tại sao loại `atemp` (`r = 0,9877`)?
2. **Luật kết hợp (D4a)**: Tính chất Apriori giúp tỉa ứng viên trong `_generate_candidates` thế nào? Vì sao Support/Confidence cao vẫn có thể là luật giả, cần thêm **Lift**, **Kulczynski (bất biến null)** và **IR**? Nếu tăng `min_sup` từ `0,05` lên `0,08` thì kết quả đổi ra sao?
3. **Dự đoán & Phân lớp (D4b)**: Làm sao chứng minh **không rò rỉ dữ liệu**? *(Chia 80/20 theo thời gian trước mọi bước chuẩn hóa/mã hóa trong `Pipeline`, 5-fold CV trên train, ngưỡng `Q75 = 258` tính duy nhất trên train)*. Vì sao tách riêng 2 mô hình `casual` & `registered` lại giảm sai số? Vì sao không chỉ báo Accuracy?
4. **Phân cụm & Chuỗi thời gian (D4c)**: Vì sao phải chuẩn hóa 24 cột giờ trước khi chạy K-Means? So sánh K-Means (`0,3816`), Ward (`0,3852`) và DBSCAN (13 ngày nhiễu). Công thức Rolling Z-score 30 ngày phát hiện Bão Sandy như thế nào?
