# PT05: Phân tích và Dự báo Nhu cầu Xe đạp Công cộng
**Thuê Xe Đạp TVT · Nhóm 02 – Lớp D18CNPM5** (GVHD: TS. Đặng Hoàng Anh)

Dự án báo cáo chuyên đề học phần **Phân tích và trực quan hóa dữ liệu (004759)** — thực hiện trọn vẹn theo quy trình **CRISP-DM** trên bộ dữ liệu **UCI Bike Sharing Dataset** (Capital Bikeshare, Washington D.C., 2011–2012, 17.379 bản ghi theo giờ).

## Thành viên nhóm
1. **Nguyễn Thanh Tịnh** – `23810310439` (Nhóm trưởng)
2. **Ngô Xuân Trường** – `23810310345`
3. **Nguyễn Hoàng Việt** – `23810310438`

## Cấu trúc thư mục

```text
TQHvaPTDL/
├── .streamlit/               # Cấu hình giao diện Streamlit
├── data/
│   ├── raw/                  # Dữ liệu gốc UCI (hour.csv, day.csv, Readme.txt, source_manifest.json)
│   └── processed/            # Dữ liệu đã làm sạch, bảng phân cụm 24h & chuỗi thời gian
├── src/
│   ├── assets/logo.png       # Logo nhóm Thuê Xe Đạp TVT
│   ├── preprocessing.py      # D2-D3: Sức khỏe dữ liệu, nội suy, mã hóa tuần hoàn, PCA
│   ├── apriori_scratch.py    # D4a: Apriori tự lập trình + Lift/Kulczynski/IR đối chiếu mlxtend
│   ├── classifier_scratch.py # D4b: k-NN phân lớp tự lập trình đối chiếu scikit-learn
│   ├── modeling.py           # D4b: Hồi quy (Baseline + 5 mô hình) & Phân lớp (Baseline + 4 mô hình)
│   ├── clustering_ts.py      # D4c: Phân cụm 24h (K-Means, Ward, DBSCAN) & Chuỗi thời gian + Bão Sandy
│   └── visualize.py          # Sinh 12 biểu đồ chất lượng cao (300 DPI) có tiêu đề kết luận
├── scripts/
│   ├── download_data.py      # Tải dữ liệu gốc UCI & kiểm chứng SHA-256
│   ├── build_report.py       # Sinh báo cáo Word (.docx) chuẩn thể thức Mục 5.2
│   └── build_slides.py       # Sinh Slide thuyết trình (.pptx, 14 slide)
├── tests/
│   └── test_pipeline.py      # Bộ kiểm thử tự động (5/5 test đạt chuẩn)
├── outputs/
│   ├── figures/              # 12 biểu đồ PNG (300 DPI)
│   ├── reports/              # Các bảng CSV & báo cáo JSON thực nghiệm
│   └── models/               # Mô hình Random Forest đã huấn luyện cho Dashboard
├── demo/
│   └── README.md             # Kịch bản chạy minh họa 5 phút & lưu ảnh chụp Dashboard
├── docs/
│   ├── BCCD_004759_D18CNPM5_Nhom02_PT05.docx  # Báo cáo chuyên đề hoàn chỉnh
│   ├── Slide_D18CNPM5_Nhom02_PT05.pptx        # Slide thuyết trình (14 slide)
│   ├── ON_TAP_VAN_DAP_PT05.md                 # Đáp án ôn tập vấn đáp cá nhân (Phụ lục D)
│   └── AI_USAGE.md                            # Khai báo sử dụng công cụ AI (Mục 3.5)
├── app.py                    # Dashboard điều phối tương tác Streamlit (Dark/Light Mode)
├── run_all.py                # Chạy toàn bộ hoặc từng giai đoạn pipeline (random_state=42)
├── run_demo.cmd              # Nhấp đúp để mở nhanh Dashboard trên Windows
├── requirements.txt          # Danh sách thư viện Python
└── README.md
```

## Hướng dẫn chạy nhanh

1. **Mở Dashboard ngay (Windows)**: Nhấp đúp **`run_demo.cmd`** hoặc chạy:
   ```powershell
   python -m streamlit run app.py
   ```
2. **Chạy lại toàn bộ pipeline từ đầu đến cuối** (tái lập 100% số liệu & 12 biểu đồ):
   ```powershell
   python run_all.py
   ```
3. **Chạy thử tham số trực tiếp lúc thi 5 phút** (xuất file `demo_*.csv` riêng, không ghi đè file chốt):
   ```powershell
   python run_all.py --stage rules --min-sup 0.08 --min-conf 0.65
   python run_all.py --stage cluster --k 4
   ```
4. **Chạy kiểm thử tự động (5/5 PASSED)**:
   ```powershell
   python -m tests.test_pipeline
   ```
