# 🚲 Thuê Xe Đạp TVT (Nhóm 02) — Phân tích & Dự báo Nhu cầu Xe đạp Công cộng (PT05)

Dự án Báo cáo chuyên đề học phần **Phân tích và Trực quan hóa Dữ liệu (004759)** — **Trường Đại học Điện lực (Khoa Công nghệ Thông tin)**, thực hiện trọn vẹn theo quy trình **CRISP-DM** trên bộ dữ liệu thực tế **UCI Bike Sharing Dataset** (Capital Bikeshare, Washington D.C., 2011–2012 · 17.379 giờ vận hành · 3,29 triệu lượt thuê).

![Giao diện tổng quan Dashboard Thuê Xe Đạp TVT](demo/01_dashboard_overview.png)

## Thông tin nhóm thực hiện

| Hạng mục | Chi tiết |
|---|---|
| **Học phần** | Phân tích và Trực quan hóa Dữ liệu (004759) |
| **Đề tài** | PT05 — Phân tích và dự báo nhu cầu xe đạp công cộng |
| **Giảng viên hướng dẫn** | TS. Đặng Hoàng Anh |
| **Lớp / Nhóm** | `D18CNPM5` — Nhóm 02 (**Thuê Xe Đạp TVT**) |
| **Thành viên** | 1. **Nguyễn Thanh Tịnh** – `23810310439` *(Nhóm trưởng)*<br>2. **Ngô Xuân Trường** – `23810310345`<br>3. **Nguyễn Hoàng Việt** – `23810310438` |

---

## Tính năng chính của hệ thống

- **Dashboard điều phối 1 màn hình (`app.py` — 7 trang tương tác)**: Giao diện phong cách Adminator hỗ trợ hoàn chỉnh **Chế độ Tối (Dark Mode)** và **Chế độ Sáng (Light Mode)**, hiển thị 4 chỉ số KPI, cơ cấu 4 mùa, 3 vòng tròn độ tin cậy (`Khách đăng ký`, `R²`, `ROC-AUC`), bộ lọc `st.pills` tương tác (`Năm`, `Loại ngày`, `Mùa`, `Thời tiết`) và bảng kế hoạch điều phối ưu tiên.
- **Ứng dụng Realtime Hà Nội (`src/realtime_ops.py`)**: Kết nối trực tiếp 2 nguồn dữ liệu thực tế miễn phí không cần API key tại **5 khu vực Hà Nội** (Toàn TP, Cầu Giấy – ĐH Điện Lực, Hoàn Kiếm, Tây Hồ, Đống Đa – Hai Bà Trưng): **Open-Meteo Weather API** (nhiệt độ, độ ẩm, gió, xác suất mưa 48h) và **Open-Meteo Air Quality API** (bụi mịn **PM2.5** & chỉ số **US AQI** 48h). Áp dụng học chuyển giao từ mô hình Random Forest đã huấn luyện (quy đổi quy mô đội xe TNGo Hà Nội ~1.000 xe + hiệu chỉnh suy giảm cầu theo AQI) để xuất **Lịch điều phối & phân bổ khu vực trọng điểm 48h tới (.csv)**, tự động dự phòng Offline khi mất mạng.
- **Công cụ mô phỏng What-If, Điều phối đội xe & Phân tích mô hình**: Mô phỏng đường cong dự báo 24 giờ đầy đủ kèm cảnh báo thiếu xe theo công suất đội xe (Prescriptive D6); bộ 4 tab chuyên sâu gồm **Thực tế vs Dự báo đa mô hình**, **Phân tích lỗi (Residual)**, **Feature Importance Top 12**, đường cong **ROC / Precision–Recall** và **Ma trận nhầm lẫn**.
- **Luật kết hợp Apriori tự lập trình (`src/apriori_scratch.py`)**: Cài đặt từ đầu theo tính chất tỉa ứng viên Apriori, tính đủ `Support`, `Confidence`, `Lift`, `Kulczynski` (bất biến null) và `IR`, đối chiếu khớp **100%** với `mlxtend`; hỗ trợ chỉnh trực tiếp `min_sup`/`min_conf`/`min_lift`, vẽ **Đồ thị Mạng Luật (Network Graph)** và tải `.csv` ngay trên giao diện.
- **Phân lớp giờ cao điểm & k-NN tự lập trình (`src/classifier_scratch.py`, `src/modeling.py`)**: Chia tập **80/20 theo trình tự thời gian** trước mọi bước tiền xử lý có học (0% rò rỉ dữ liệu), tự cài thuật toán `k-NN` đối chiếu khớp **100%** với `scikit-learn`.
- **Phân cụm 24h & Khai phá chuỗi thời gian (`src/clustering_ts.py`)**: Chạy trực tiếp `K-Means`, `Agglomerative (Ward)` và `DBSCAN` ngay trên giao diện; đồ thị **Elbow + Silhouette**; phân rã xu hướng – mùa vụ – phần dư và kéo trực tiếp ngưỡng `|Rolling Z-Score|` phát hiện **Bão Sandy (29/10/2012)**.
- **Sức khỏe dữ liệu & Kiểm thử tự động (`tests/test_pipeline.py`)**: Đối chiếu Trước/Sau xử lý, **PCA Scree Plot**, so sánh 2 cách điền `windspeed=0`, xuất dữ liệu sạch `.csv` và bộ kiểm thử **5/5 PASSED**.

---

## Kết quả thực nghiệm nổi bật

| Giai đoạn | Kỹ thuật / Mô hình | Kết quả kiểm chứng |
|---|---|---|
| **D2–D3 (Tiền xử lý)** | Nội suy tuyến tính vs Trung vị nhóm (1.519 mẫu ẩn `windspeed`) | Nội suy tuyến tính thắng rõ rệt (**RMSE 4,08** vs 6,80 km/h); PCA 4 thành phần giữ **91,08%** phương sai |
| **D4a (Luật kết hợp)** | Apriori tự cài vs `mlxtend` (`min_sup=0,05`, `min_conf=0,60`) | **Khớp 100%** (461 tập phổ biến, 425 luật, sai lệch = 0,0); 38 luật mục tiêu nhu cầu (Conf tới **98,8%**, Lift tới **3,00**) |
| **D4b (Hồi quy — Test 20%)** | Random Forest tách riêng `Casual + Registered` | **MAE = 53,43 · RMSE = 80,76 · R² = 0,8658** *(giảm **65,3%** RMSE so với Baseline 232,61)* |
| **D4b (Phân lớp — Test 20%)** | `k-NN` tự cài (`k=7`) & Random Forest (`is_peak ≥ 258`) | `k-NN` tự cài **khớp 100%** `scikit-learn`; Random Forest đạt **Precision = 94,8% · F1 = 0,8044 · ROC-AUC = 0,9721** |
| **D4c (Phân cụm & Chuỗi TG)** | K-Means (`k=3`), Ward, DBSCAN & Rolling Z-score 30 ngày | Tách rõ **3 kiểu ngày** (Silhouette **0,3816**); tăng trưởng **+64,88%** (2011→2012); bắt đúng **Bão Sandy (29/10/2012: 22 lượt, Z = -3,34)** |

---

## Cài đặt và chạy dự án

### 1. Clone repo và cài đặt thư viện (Windows PowerShell)
Yêu cầu **Python 3.10+** (đã kiểm chứng trên **Python 3.12.5**):

```powershell
git clone https://github.com/ysisthebest/BaoCao_Phantich_TQH_DuLieu.git
Set-Location BaoCao_Phantich_TQH_DuLieu
pip install -r requirements.txt
```

### 2. Mở nhanh Dashboard Demo (1-click)
Dữ liệu đã xử lý, 12 biểu đồ và mô hình huấn luyện sẵn đã có trong dự án. Tại thư mục gốc, nhấp đúp **[`run_demo.cmd`](run_demo.cmd)** hoặc chạy:

```powershell
python -m streamlit run app.py
```
Truy cập **http://localhost:8501** trên trình duyệt (chạy 100% offline, không cần Wi-Fi).

### 3. Tải lại dữ liệu và tái lập toàn bộ kết quả từ đầu
```powershell
# Tải dữ liệu gốc từ UCI & kiểm chứng SHA-256
python scripts/download_data.py

# Chạy toàn bộ pipeline 5 bước (cố định random_state=42)
python run_all.py

# Chạy bộ kiểm thử tự động (5/5 PASSED)
python -B -m tests.test_pipeline
```

### 4. Chạy thử đổi tham số phục vụ 5 phút minh họa
Các lệnh dưới đây chạy riêng từng bước (~1–2 giây) và xuất tệp tiền tố `demo_*.csv`, **không ghi đè** số liệu chốt của báo cáo:

```powershell
python run_all.py --stage rules --min-sup 0.08 --min-conf 0.65
python run_all.py --stage cluster --k 4
```

Xem kịch bản trình bày 5 phút, ảnh chụp giao diện và bộ câu hỏi vấn đáp tại **[`demo/README.md`](demo/README.md)**.

---

## Cấu trúc thư mục

```text
TQHvaPTDL/
├── .streamlit/                     # Cấu hình giao diện Streamlit
├── data/
│   ├── raw/                        # Dữ liệu gốc UCI (hour.csv, day.csv, Readme.txt, source_manifest.json)
│   └── processed/                  # Dữ liệu đã làm sạch, hồ sơ phân cụm 24h & chuỗi thời gian
├── src/
│   ├── assets/logo.png             # Logo nhóm Thuê Xe Đạp TVT
│   ├── preprocessing.py            # D2-D3: Sức khỏe dữ liệu, nội suy, mã hóa tuần hoàn, PCA
│   ├── apriori_scratch.py          # D4a: Apriori tự lập trình + Lift/Kulczynski/IR đối chiếu mlxtend
│   ├── classifier_scratch.py       # D4b: k-NN phân lớp tự lập trình đối chiếu scikit-learn
│   ├── modeling.py                 # D4b: Hồi quy (Baseline + 5 mô hình) & Phân lớp (Baseline + 4 mô hình)
│   ├── clustering_ts.py            # D4c: Phân cụm 24h (K-Means, Ward, DBSCAN) & Chuỗi thời gian + Bất thường
│   ├── realtime_ops.py             # Realtime Hà Nội: Open-Meteo Thời tiết + PM2.5/AQI 48h & quy đổi điều phối TNGo
│   └── visualize.py                # Sinh 12 biểu đồ chất lượng cao (300 DPI) có tiêu đề nêu kết luận
├── scripts/
│   └── download_data.py            # Script tải dữ liệu gốc UCI & kiểm chứng SHA-256
├── tests/
│   └── test_pipeline.py            # Bộ kiểm thử tự động (5/5 test)
├── outputs/
│   ├── figures/                    # 12 biểu đồ PNG (300 DPI)
│   ├── reports/                    # Bảng CSV & báo cáo JSON thực nghiệm
│   └── models/                     # Mô hình Random Forest tách Casual & Registered cho Dashboard
├── demo/
│   ├── 01_dashboard_overview.png   # Ảnh chụp màn hình tổng quan Dashboard
│   ├── 02_dashboard_whatif.png     # Ảnh chụp màn hình dự báo What-If & so sánh mô hình
│   ├── 03_dashboard_cluster_ts.png # Ảnh chụp màn hình phân cụm 24h & chuỗi thời gian
│   └── README.md                   # Kịch bản demo 5 phút & ôn tập vấn đáp PT05
├── docs/
│   ├── BaoCao_TQH&PTDL(final).docx # Báo cáo chuyên đề hoàn chỉnh (Word)
│   └── final.pptx                  # Slide thuyết trình (14 slide)
├── app.py                          # Dashboard điều phối tương tác Streamlit (Dark/Light Mode)
├── run_all.py                      # Chạy toàn bộ hoặc từng giai đoạn pipeline (random_state=42)
├── run_demo.cmd                    # Mở nhanh Dashboard trên Windows
├── requirements.txt                # Danh sách thư viện Python
└── README.md
```

---

## Xử lý lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Báo thiếu thư viện (`ModuleNotFoundError`) | Chạy `pip install -r requirements.txt` đúng môi trường Python đang dùng |
| Cổng `8501` đang bị chiếm | Chạy `python -m streamlit run app.py --server.port=8502` |
| Dashboard báo chưa có dữ liệu xử lý | Chạy `python run_all.py` trước khi mở `app.py` |

---

## Nguồn dữ liệu và ghi nhận

- **Nguồn dữ liệu**: [Bike Sharing Dataset — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (giấy phép CC BY 4.0).
- **Trích dẫn khoa học**: H. Fanaee-T và J. Gama (2013), *"Event labeling combining ensemble detectors and background knowledge"*, Progress in Artificial Intelligence, vol. 2, pp. 113–127.
- **Khai báo sử dụng công cụ AI (Mục 3.5)**: Dự án có sử dụng trợ lý AI để hỗ trợ gỡ lỗi thư viện, tối ưu giao diện Dashboard, viết kiểm thử tự động và rà soát trình bày; toàn bộ thuật toán tự lập trình (`Apriori`, `k-NN`) và kết quả thực nghiệm đã được nhóm đọc hiểu, kiểm chứng 100% đối chiếu với thư viện chuẩn và ghi nhận đầy đủ trong Phụ lục báo cáo.
