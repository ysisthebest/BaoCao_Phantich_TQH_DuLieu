# PT05 – Phân tích và dự báo nhu cầu xe đạp công cộng (Tiến độ Tuần 2)

> **Trạng thái dự án:** `Tuần 2 / 15` — Giai đoạn **D1–D2** (Lập nhóm, chốt đề tài, tải dữ liệu UCI, khảo sát chất lượng & EDA sơ bộ).  
> **Học phần:** Phân tích và Trực quan hóa Dữ liệu (`004759`) – Trường Đại học Điện lực (Khoa Công nghệ Thông tin).

---

## 1. Thông tin nhóm thực hiện

| Thông tin | Chi tiết |
| :--- | :--- |
| **Tên nhóm** | Nhóm 02 – **Thuê Xe Đạp TVT** |
| **Lớp học phần** | `D18CNPM5` |
| **Đề tài đăng ký** | **PT05:** Phân tích và dự báo nhu cầu xe đạp công cộng |
| **Bộ dữ liệu** | UCI Bike Sharing Dataset (`hour.csv`, `day.csv` – Capital Bikeshare, 2011–2012) |
| **Giảng viên hướng dẫn** | **TS. Đặng Hoàng Anh** |

### Danh sách thành viên & phân công dự kiến

| STT | Họ và tên | MSSV | Vai trò | Mảng phụ trách chính (CRISP-DM) |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **Nguyễn Thanh Tịnh** | `23810310439` | Nhóm trưởng | Tổng hợp D1, Luật kết hợp (D4a), tích hợp Dashboard & quản lý Git |
| 2 | **Ngô Xuân Trường** | `23810310345` | Thành viên | Thu thập, kiểm tra & làm sạch dữ liệu (D2–D3), EDA sơ bộ |
| 3 | **Nguyễn Hoàng Việt** | `23810310438` | Thành viên | Phân lớp/Dự đoán (D4b), Phân cụm & Chuỗi thời gian (D4c) |

---

## 2. Kết quả hoàn thành đến hết Tuần 2

### 2.1. Công việc đã thực hiện
- [x] Thành lập nhóm, bầu nhóm trưởng, thiết lập kênh trao đổi và kho lưu trữ GitHub.
- [x] Nghiên cứu đề cương học phần (`004759`), chốt đề tài **PT05** và hoàn thiện dự thảo **Phụ lục A** (chuẩn bị nộp Tuần 3).
- [x] Thiết lập môi trường Python (`requirements.txt`), viết script tải dữ liệu tự động (`scripts/download_data.py`) từ kho UCI.
- [x] Khảo sát sơ bộ chất lượng dữ liệu thô `data/raw/hour.csv` và dựng **bản nháp Demo EDA Tuần 2** bằng Streamlit.
- [x] Tổng hợp **Báo cáo tiến độ Tuần 2** kèm biên bản 3 buổi họp nhóm chi tiết (`tien_do_tuan2/BaoCao_TienDo_Tuan2_D18CNPM5_Nhom02_PT05.docx`).

### 2.2. Phát hiện sơ bộ từ dữ liệu thô (`data/raw/hour.csv`)
- **Quy mô:** `17.379` bản ghi theo giờ × `17` thuộc tính (giai đoạn `01/01/2011` – `31/12/2012`), tổng `3.292.679` lượt thuê.
- **Tính toàn vẹn ban đầu:** Không có giá trị `NaN` tường minh, không có dòng sai công thức `cnt = casual + registered`.
- **Các vấn đề chất lượng dữ liệu phát hiện cần xử lý ở Tuần 3–5 (D3):**
  - Thiếu **165 khung giờ** so với chuỗi liên tục 2 năm (`17.544` giờ lý thuyết).
  - Có **22 dòng** độ ẩm bằng `0` (`hum = 0`) và **2.180 dòng** tốc độ gió bằng `0` (`windspeed = 0`) — nghi ngờ lỗi cảm biến/làm tròn.
  - Có **3 bản ghi** thời tiết cực đoan (`weathersit = 4`, mẫu quá nhỏ).
  - Đa cộng tuyến rất mạnh giữa nhiệt độ thực và nhiệt độ cảm nhận (`r(temp, atemp) = 0,9877`).

---

## 3. Lộ trình thực hiện theo đề cương 15 tuần

| Giai đoạn | Thời gian | Nội dung chính | Trạng thái |
| :--- | :---: | :--- | :---: |
| **D1 – Hiểu nghiệp vụ & lập kế hoạch** | Tuần 1–2 | Lập nhóm, chọn PT05, tải dữ liệu UCI, EDA sơ bộ, lập Phụ lục A | ✅ Đã hoàn thành |
| **Chốt Phụ lục A & Đề cương D1** | Tuần 3–4 | Nộp Phụ lục A (Tuần 3), nộp đề cương 2 trang D1 + dữ liệu (Tuần 4) | 🔄 Đang chuẩn bị |
| **D2–D3 – Làm sạch & Chuẩn bị dữ liệu** | Tuần 5–6 | Xử lý giờ khuyết, ngoại lệ, `windspeed=0`, chuẩn hóa, giảm chiều | ⏳ Chưa triển khai |
| **D4a – Luật kết hợp** | Tuần 7–8 | Rời rạc hóa giao dịch, tự cài Apriori/FP-growth & đối chiếu `mlxtend` | ⏳ Chưa triển khai |
| **D4b – Phân lớp & Dự đoán** | Tuần 9–10 | Chia train/test theo thời gian, tự cài thuật toán phân lớp & đối chiếu | ⏳ Chưa triển khai |
| **D4c – Phân cụm & Chuỗi thời gian** | Tuần 11–12 | K-Means/Hierarchical/DBSCAN, phân rã xu hướng – mùa vụ – bất thường | ⏳ Chưa triển khai |
| **D5–D6 – Dashboard, Báo cáo & Slide** | Tuần 13–15 | Hoàn thiện 10+ biểu đồ, Dashboard 1 màn hình, báo cáo 25–35 trang & slide | ⏳ Chưa triển khai |

---

## 4. Cấu trúc thư mục hiện tại (Nhánh `tien-do-tuan-2`)

```text
.
├── data/
│   └── raw/
│       ├── hour.csv                                      # Dữ liệu theo giờ (17.379 dòng)
│       ├── day.csv                                       # Dữ liệu theo ngày (731 dòng)
│       ├── Readme.txt                                    # Mô tả gốc từ UCI
│       └── source_manifest.json                          # Thông tin nguồn & checksum
├── scripts/
│   └── download_data.py                                  # Script tải dữ liệu tự động từ UCI
├── tien_do_tuan2/
│   ├── BaoCao_TienDo_Tuan2_D18CNPM5_Nhom02_PT05.docx     # Báo cáo tiến độ Tuần 2 (kèm biên bản họp)
│   ├── demo_tuan2.py                                     # Demo bản nháp EDA Tuần 2 (Streamlit)
│   └── run_demo_tuan2.cmd                                # File chạy nhanh Demo trên Windows
├── requirements.txt                                      # Danh sách thư viện Python
├── .gitignore
└── README.md
```

---

## 5. Hướng dẫn chạy nhanh Demo bản nháp Tuần 2

### Bước 1: Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### Bước 2: Chạy Demo EDA Tuần 2
- **Cách 1 (Windows 1-click):** Nháy đúp vào file `tien_do_tuan2/run_demo_tuan2.cmd`.
- **Cách 2 (Terminal):**
  ```powershell
  python -m streamlit run tien_do_tuan2/demo_tuan2.py
  ```

### Tài liệu báo cáo tiến độ
- Mở trực tiếp file Word tại: [`tien_do_tuan2/BaoCao_TienDo_Tuan2_D18CNPM5_Nhom02_PT05.docx`](tien_do_tuan2/BaoCao_TienDo_Tuan2_D18CNPM5_Nhom02_PT05.docx).
