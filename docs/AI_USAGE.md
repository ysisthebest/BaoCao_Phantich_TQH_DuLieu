# Khai báo sử dụng công cụ AI (Mục 3.5 – Liêm chính học thuật)

Tài liệu này được đưa vào **Phụ lục Báo cáo chuyên đề** theo đúng yêu cầu Mục 3.5 của học phần *Phân tích và trực quan hóa dữ liệu (004759)*.

| Công cụ AI | Mục đích sử dụng | Phạm vi áp dụng | Xác nhận của nhóm |
|---|---|---|---|
| Trợ lý lập trình AI (Antigravity / Gemini) | Gợi ý cấu trúc mã nguồn mô-đun, hỗ trợ gỡ lỗi thư viện (`joblib`, `Streamlit CSS`, `Plotly`), thiết kế giao diện Dashboard và viết bộ kiểm thử tự động `pytest`. | Khung dự án (`app.py`, `src/visualize.py`, `tests/test_pipeline.py`, `scripts/download_data.py`). | Nhóm đã đọc hiểu, kiểm tra từng dòng mã, tự kiểm chứng các thuật toán tự cài (`src/apriori_scratch.py`, `src/classifier_scratch.py`) đối chiếu 100% với `mlxtend`/`scikit-learn` và tự diễn giải toàn bộ kết quả thực nghiệm trong báo cáo. |

**Lưu ý cho nhóm trước khi nộp:**
- Mỗi thành viên cần đọc kỹ phần mã nguồn và kết quả mình phụ trách (theo Phụ lục B) để tự tin trả lời vấn đáp cá nhân (chiếm 40% tổng điểm).
- Trích dẫn đầy đủ nguồn dữ liệu gốc: Fanaee-T, Hadi, and Joao Gama (2013), *Event labeling combining ensemble detectors and background knowledge*, Progress in Artificial Intelligence, UCI Bike Sharing Dataset.
