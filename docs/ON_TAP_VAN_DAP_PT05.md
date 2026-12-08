# Bộ Câu Hỏi & Đáp Án Tủ Vấn Đáp Cá Nhân (4/10 Điểm) – Đề Tài PT05
**Nhóm 02 – Lớp D18CNPM5** (Nguyễn Thanh Tịnh · Ngô Xuân Trường · Nguyễn Hoàng Việt)

> Mỗi sinh viên trả lời **2 câu hỏi** trong ~6 phút:
> - **Câu 1**: Về phần mình phụ trách (giảng viên chỉ vào 1 quyết định xử lý, 1 đoạn code hoặc 1 biểu đồ yêu cầu giải thích + câu hỏi *"nếu thay đổi ... thì kết quả ra sao?"*).
> - **Câu 2**: Bốc thăm từ Ngân hàng câu hỏi **Phụ lục D (Chương 1–5)**, ưu tiên chương **không thuộc** phần mình phụ trách và **liên hệ trực tiếp ví dụ từ đề tài PT05**.

---

## CHƯƠNG 1. TỔNG QUAN PHÂN TÍCH & TRỰC QUAN HÓA (CLO1)
1. **Phân biệt Phân tích dữ liệu, Khai phá dữ liệu và Học máy?**
   - *Phân tích dữ liệu (Data Analysis)*: bao trùm toàn bộ quy trình từ câu hỏi nghiệp vụ, làm sạch, khám phá, mô hình hóa đến khuyến nghị.
   - *Khai phá dữ liệu (Data Mining)*: tập trung phát hiện mẫu ẩn, quy luật tiềm tàng từ dữ liệu lớn (như luật kết hợp Apriori, phân cụm 24h).
   - *Học máy (Machine Learning)*: xây dựng thuật toán tự học từ dữ liệu để dự đoán/phân lớp (như Random Forest dự báo lượt thuê, k-NN phân lớp giờ cao điểm).
2. **So sánh KDD, CRISP-DM và SEMMA? Vì sao nhóm chọn CRISP-DM?**
   - KDD thiên về học thuật/kỹ thuật; SEMMA (SAS) tập trung vào vòng lập mô hình (Sample–Explore–Modify–Model–Assess); **CRISP-DM** bắt đầu từ *Hiểu nghiệp vụ (D1)*, kết thúc ở *Triển khai (D6)* và cho phép **lặp lại** giữa các bước. Nhóm chọn CRISP-DM vì PT05 là dự án vận hành thực tế cần đi từ câu hỏi điều phối xe đến Dashboard & khuyến nghị.
3. **Mô hình DIKW & 4 loại phân tích (Mô tả, Chẩn đoán, Dự đoán, Đề xuất) trong PT05?**
   - DIKW: Data (17.379 bản ghi giờ) → Information (nhu cầu TB 189,5 lượt/h) → Knowledge (luật Apriori & 3 cụm ngày) → Wisdom (kế hoạch điều phối trước 7h & 16h).
   - 4 loại trong PT05: *Mô tả* (biểu đồ nhu cầu theo giờ), *Chẩn đoán* (luật Apriori & tương quan nhiệt độ/mưa), *Dự đoán* (RF dự báo `cnt`, phân lớp giờ cao điểm), *Đề xuất* (khuyến nghị điều phối & bảo dưỡng).
4. **Bốn thang đo (Định danh, Thứ bậc, Khoảng, Tỉ lệ) & vì sao không tính trung bình trên thang thứ bậc?**
   - *Định danh* (`season`, `weekday`): chỉ so sánh `=` / `≠`, đếm tần suất (mode).
   - *Thứ bậc* (`weathersit` 1→4): thêm so sánh `<` / `>`, trung vị. Không tính trung bình vì khoảng cách giữa các bậc không đều (chênh lệch giữa Quang đãng→Nhiều mây không bằng Mưa nhẹ→Bão tuyết).
   - *Khoảng* (`temp_c` °C): cộng/trừ, trung bình (không có điểm 0 tuyệt đối).
   - *Tỉ lệ* (`cnt`, `casual`, `registered`, `windspeed_kmh`): có điểm 0 tuyệt đối, cho phép chia tỉ số (ví dụ 2012 tăng +64,9% so với 2011).
5. **Tứ đồ Anscombe dạy bài học gì?**
   - Bốn bộ dữ liệu có cùng trung bình, phương sai và hệ số tương quan nhưng hình dạng phân bố hoàn toàn khác nhau → **không bao giờ chỉ nhìn thống kê tóm tắt mà phải trực quan hóa trước khi mô hình hóa** (ví dụ trong PT05, nếu chỉ nhìn trung bình `cnt = 189,5` sẽ bỏ sót hình thái 2 đỉnh ngày đi làm vs 1 đỉnh cuối tuần).

---

## CHƯƠNG 2. TIỀN XỬ LÝ DỮ LIỆU (CLO2)
1. **Tổng quát hóa dữ liệu & phân cấp khái niệm trong PT05?**
   - Là thay giá trị chi tiết bằng khái niệm mức cao hơn: `hr` (0–23) → 5 khung giờ vận hành (*Đêm khuya 0–5h, Cao điểm sáng 6–9h, Giữa ngày 10–15h, Cao điểm chiều 16–19h, Buổi tối 20–23h*); `cnt` → 3 mức (*Thấp / TB / Cao*).
2. **Tiêu chí chất lượng dữ liệu & phát hiện ở PT05?**
   - 5 tiêu chí: Đầy đủ, Chính xác, Nhất quán, Kịp thời, Không trùng lặp. Trong PT05: đủ 0 NaN nhưng **thiếu 165 giờ** trong chuỗi liên tục 2 năm; **22 `hum=0`** & **2.180 `windspeed=0`** bất hợp lý vật lý; **0 lỗi** nhất quán `cnt = casual + registered`.
3. **Dùng hệ số tương quan để phát hiện dư thừa thế nào?**
   - Tính Pearson `r(temp_c, atemp_c) = 0,9877` (~1) → hai biến chứa thông tin gần như giống hệt nhau (gây đa cộng tuyến ở hồi quy tuyến tính) → loại `atemp_c`.
4. **So sánh 2 cách xử lý thiếu & khi nào dùng Trung vị thay Trung bình?**
   - Trên 1.519 mẫu ẩn `windspeed_kmh`: **Nội suy tuyến tính theo thời gian** (`RMSE = 4,08`) thắng **Trung vị tháng–giờ** (`RMSE = 6,80`) vì thời tiết biến đổi liên tục theo giờ.
   - Báo cáo **trung vị** thay trung bình khi phân phối lệch mạnh hoặc có ngoại lệ (ví dụ `cnt` lệch phải: trung bình 189,5 > trung vị 142,0).
5. **PCA & lựa chọn đặc trưng khác nhau ra sao?**
   - *Lựa chọn đặc trưng*: giữ lại tập con biến gốc (ví dụ bỏ `atemp_c`), giữ nguyên ý nghĩa biến.
   - *Trích xuất đặc trưng (PCA)*: chiếu biến gốc sang trục thành phần chính trực giao tối đa hóa phương sai. Trong PT05, **4 PC đầu giữ 91,08% phương sai** (PC6 chỉ còn 0,19% do dư thừa `temp/atemp`).

---

## CHƯƠNG 3. MẪU THƯỜNG XUYÊN & LUẬT KẾT HỢP (CLO3)
1. **Tính chất Apriori là gì & dùng tỉa ứng viên thế nào?**
   - *"Mọi tập con không rỗng của một tập phổ biến đều phải là tập phổ biến"* (ngược lại: nếu 1 tập không phổ biến thì mọi tập cha chứa nó chắc chắn không phổ biến). Trong `_generate_candidates`, trước khi quét 17.379 giao dịch để đếm tập kích thước `k`, ta loại bỏ ngay ứng viên nào có ít nhất 1 tập con kích thước `k−1` không nằm trong `L_{k-1}`.
2. **Vì sao Support & Confidence cao vẫn có thể tạo luật giả? Vai trò của Lift, Kulczynski và IR?**
   - Nếu vế phải `B` quá phổ biến (ví dụ `Ngay_lam_viec` chiếm 68%), `Confidence(A→B)` dễ cao giả tạo dù `A` và `B` độc lập.
   - **Lift = P(B|A)/P(B)**: > 1 mới có tương quan dương; nhưng Lift bị ảnh hưởng bởi các giao dịch không chứa cả A lẫn B (*null transactions*).
   - **Kulczynski = 0,5·(P(B|A) + P(A|B))**: là độ đo **bất biến null** (null-invariant), kết hợp **IR (Imbalance Ratio)** để đánh giá mức độ lệch kích thước giữa A và B (ví dụ `{Gio_Dem_khuya, Ngay_lam_viec} → {Nhu_cau_Thap}` có `Lift = 2,99`, `Kulc = 0,744`, `IR = 0,49`).
3. **Nếu tăng `min_sup` từ 0,05 lên 0,08 thì sao?**
   - Số tập phổ biến giảm từ **461 xuống 214**, số luật mục tiêu giảm từ **38 xuống 12** — chỉ giữ lại những quy luật xảy ra thường xuyên nhất nhưng có thể bỏ sót các tổ hợp thời tiết hiếm hơn.

---

## CHƯƠNG 4. PHÂN LỚP & DỰ ĐOÁN (CLO4)
1. **Phân biệt Phân lớp (Classification) và Dự đoán số (Regression) trong PT05?**
   - *Dự đoán số*: biến mục tiêu liên tục `cnt` (lượt/giờ), đánh giá bằng `MAE`, `RMSE`, `R²`.
   - *Phân lớp*: biến mục tiêu rời rạc nhị phân `is_peak` (Giờ cao điểm `cnt ≥ 258` vs Bình thường), đánh giá bằng Confusion Matrix, `Precision`, `Recall`, `F1`, `ROC-AUC`, `PR-AUC`.
2. **Rò rỉ dữ liệu (Data Leakage) là gì và nhóm tránh bằng cách nào?**
   - Là việc thông tin từ tập kiểm thử (hoặc tương lai) lọt vào quá trình huấn luyện/tiền xử lý làm điểm đánh giá cao ảo.
   - Nhóm tránh triệt để bằng 3 bước: (1) Chia **80/20 theo trình tự thời gian** trước mọi xử lý có học; (2) Đóng gói `StandardScaler`/`OneHotEncoder` trong `Pipeline` + 5-fold CV chỉ trên `train`; (3) Tính ngưỡng `Q75 = 258` **duy nhất trên tập train**.
3. **Vì sao tách riêng 2 mô hình `casual` + `registered` lại tốt hơn dự báo trực tiếp `cnt`?**
   - Vì hành vi 2 nhóm đối lập hoàn toàn (khách đăng ký tạo 2 đỉnh ngày đi làm, khách vãng lai tạo 1 đỉnh cuối tuần & nhạy nhiệt độ hơn). Tách riêng giúp mỗi cây học quy luật thuần nhất hơn, giảm RMSE từ `81,21` xuống `80,76` (`R² = 0,8658`).
4. **Vì sao không chỉ báo Accuracy khi phân lớp?**
   - Khi dữ liệu mất cân bằng (ví dụ Baseline đoán tất cả là lớp `0` không bao giờ báo cao điểm vẫn có Accuracy = 59,4% nhưng `Recall = 0`, `F1 = 0`, `ROC-AUC = 0,5`, hoàn toàn vô dụng trong vận hành).

---

## CHƯƠNG 5. PHÂN CỤM & CHUỖI THỜI GIAN (CLO5)
1. **Phân cụm khác Phân lớp ở điểm nào? Đánh giá phân cụm không có nhãn ra sao?**
   - Phân lớp là *học có giám sát* (có nhãn `is_peak`); phân cụm là *học không giám sát* (tự nhóm 723 ngày dựa trên hình dạng 24h mà không dùng nhãn `workingday`).
   - Đánh giá không nhãn bằng độ đo nội bộ: **Elbow (WCSS)**, **Silhouette Score** (càng gần 1 càng tách biệt tốt, nhóm đạt `0,3816` tại `k=3`) và **Davies-Bouldin** (càng nhỏ càng tốt, `0,9156`).
2. **Vì sao phải chuẩn hóa trước khi chạy K-Means? So sánh K-Means, Ward và DBSCAN?**
   - K-Means dùng khoảng cách Euclid; nếu không chuẩn hóa thì khung giờ cao điểm (0–800 lượt) sẽ áp đảo hoàn toàn khung giờ đêm (0–30 lượt).
   - *K-Means* (`Sil = 0,3816`) nhanh, cụm dạng cầu; *Ward* (`Sil = 0,3852`) không cần chọn tâm ngẫu nhiên, cho kết quả tương đồng cao; *DBSCAN* tự phát hiện 13 ngày nhiễu thời tiết cực đoan nhưng khó tách 3 cụm khi mật độ dữ liệu 24 chiều biến thiên liên tục.
3. **Phân rã chuỗi thời gian và phát hiện Bão Sandy hoạt động thế nào?**
   - Dùng mô hình cộng tính `Y_t = Trend_t + Seasonal_t + Residual_t` (chu kỳ tuần = 7 ngày) để tách đà tăng trưởng `+64,88%` khỏi dao động cuối tuần.
   - Tính `Rolling Z-score` cửa sổ trượt 30 ngày: `Z_t = (Y_t − μ_30) / σ_30`. Các ngày có `|Z_t| ≥ 2,5` được gắn cờ bất thường (16 ngày), bắt chính xác **Bão Sandy ngày 29/10/2012** (chỉ 22 lượt, `Z = -3,34`).
