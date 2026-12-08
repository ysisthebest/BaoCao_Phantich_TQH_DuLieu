"""
Script sinh tự động Slide thuyết trình (.pptx, đúng 14 slide <= 15 slide theo Mục 3.4)
phục vụ 15 phút trình bày của Nhóm 02 (Lớp D18CNPM5) - Đề tài PT05.
Chèn trực tiếp logo và các biểu đồ thực nghiệm từ outputs/figures/.

Cách chạy: python scripts/build_slides.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "outputs" / "figures"
DOCS_DIR = ROOT / "docs"
LOGO_PATH = ROOT / "src" / "assets" / "logo.png"
OUT_PPTX = DOCS_DIR / "Slide_D18CNPM5_Nhom02_PT05.pptx"

# Bảng màu đồng bộ Adminator Light/Navy dễ nhìn trên máy chiếu
BG_LIGHT = RGBColor(0xF4, 0xF7, 0xFC)
NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x25, 0x63, 0xEB)
EMERALD = RGBColor(0x10, 0xB9, 0x81)
AMBER = RGBColor(0xD9, 0x77, 0x06)
RED = RGBColor(0xDC, 0x26, 0x26)
SLATE = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD_BORDER = RGBColor(0xE2, 0xE8, 0xF0)


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, eyebrow: str, title: str, slide_num: int, total: int = 14) -> None:
    _set_bg(slide, BG_LIGHT)
    # Thanh nhấn trên cùng
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    # Eyebrow
    tb1 = slide.shapes.add_textbox(Inches(0.6), Inches(0.24), Inches(10.5), Inches(0.32))
    p1 = tb1.text_frame.paragraphs[0]
    r1 = p1.add_run()
    r1.text = eyebrow.upper()
    r1.font.name = "Calibri"
    r1.font.size = Pt(11)
    r1.font.bold = True
    r1.font.color.rgb = BLUE

    # Title
    tb2 = slide.shapes.add_textbox(Inches(0.6), Inches(0.52), Inches(11.8), Inches(0.65))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    r2 = p2.add_run()
    r2.text = title
    r2.font.name = "Calibri"
    r2.font.size = Pt(24)
    r2.font.bold = True
    r2.font.color.rgb = NAVY

    # Footer
    tbf = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(12.1), Inches(0.3))
    pf = tbf.text_frame.paragraphs[0]
    pf.alignment = PP_ALIGN.RIGHT
    rf = pf.add_run()
    rf.text = f"PT05 · Thuê Xe Đạp TVT (Nhóm 02 – D18CNPM5)   |   Slide {slide_num}/{total}"
    rf.font.name = "Calibri"
    rf.font.size = Pt(10.5)
    rf.font.color.rgb = SLATE


def _add_card(slide, left: float, top: float, width: float, height: float, fill_color: RGBColor = WHITE):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    sh.adjustments[0] = 0.04
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    sh.line.color.rgb = CARD_BORDER
    sh.line.width = Pt(1)
    return sh


def _add_bullets(slide, left: float, top: float, width: float, height: float, items: Sequence[tuple[str, str]], font_size: int = 15) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        p.line_spacing = 1.2
        r0 = p.add_run()
        r0.text = "▸ " + lead
        r0.font.name = "Calibri"
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = NAVY
        r1 = p.add_run()
        r1.text = body
        r1.font.name = "Calibri"
        r1.font.size = Pt(font_size)
        r1.font.color.rgb = SLATE


def _add_kpi_box(slide, left: float, top: float, width: float, height: float, label: str, value: str, sub: str, accent: RGBColor) -> None:
    _add_card(slide, left, top, width, height)
    # Thanh accent trái
    acc = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.15), Inches(0.08), Inches(height - 0.3))
    acc.fill.solid()
    acc.fill.fore_color.rgb = accent
    acc.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.14), Inches(width - 0.32), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True

    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = label
    r1.font.name = "Calibri"
    r1.font.size = Pt(12)
    r1.font.bold = True
    r1.font.color.rgb = SLATE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(4)
    r2 = p2.add_run()
    r2.text = value
    r2.font.name = "Calibri"
    r2.font.size = Pt(28)
    r2.font.bold = True
    r2.font.color.rgb = accent

    p3 = tf.add_paragraph()
    p3.space_before = Pt(2)
    r3 = p3.add_run()
    r3.text = sub
    r3.font.name = "Calibri"
    r3.font.size = Pt(11.5)
    r3.font.color.rgb = SLATE


def _add_picture_fit(slide, filename: str, left: float, top: float, width: float, height: float) -> None:
    p = FIGURES_DIR / filename
    if not p.exists():
        return
    slide.shapes.add_picture(str(p), Inches(left), Inches(top), width=Inches(width))


def build_slides() -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TRANG BÌA (Dark Navy Hero)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.22), Inches(7.5))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = BLUE
    accent_bar.line.fill.background()

    if LOGO_PATH.exists():
        s1.shapes.add_picture(str(LOGO_PATH), Inches(0.85), Inches(0.75), width=Inches(1.1))

    tb_school = s1.shapes.add_textbox(Inches(2.15), Inches(0.82), Inches(9.5), Inches(0.9))
    p = tb_school.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "TRƯỜNG ĐẠI HỌC ĐIỆN LỰC · KHOA CÔNG NGHỆ THÔNG TIN\nHọc phần: Phân tích và Trực quan hóa Dữ liệu (004759)"
    r.font.name = "Calibri"
    r.font.size = Pt(14)
    r.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

    tb_title = s1.shapes.add_textbox(Inches(0.85), Inches(2.25), Inches(11.6), Inches(1.8))
    tf = tb_title.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "ĐỀ TÀI PT05:\nPHÂN TÍCH VÀ DỰ BÁO NHU CẦU XE ĐẠP CÔNG CỘNG"
    r.font.name = "Calibri"
    r.font.size = Pt(34)
    r.font.bold = True
    r.font.color.rgb = WHITE

    p_sub = tf.add_paragraph()
    p_sub.space_before = Pt(10)
    r_sub = p_sub.add_run()
    r_sub.text = "Hệ thống hỗ trợ điều phối & bảo dưỡng Thuê Xe Đạp TVT (Nhóm 02 – Lớp D18CNPM5)"
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(18)
    r_sub.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)

    tb_info = s1.shapes.add_textbox(Inches(0.85), Inches(4.85), Inches(11.5), Inches(2.0))
    tf_i = tb_info.text_frame
    tf_i.word_wrap = True
    lines = [
        "Giảng viên hướng dẫn: TS. Đặng Hoàng Anh",
        "Thành viên:  1. Nguyễn Thanh Tịnh (23810310439 – Nhóm trưởng)   |   2. Ngô Xuân Trường (23810310345)   |   3. Nguyễn Hoàng Việt (23810310438)",
        "Dữ liệu: UCI Bike Sharing Dataset (Capital Bikeshare, 2011–2012 · 17.379 giờ vận hành) · Hà Nội, 12/2026",
    ]
    for idx, line in enumerate(lines):
        pi = tf_i.paragraphs[0] if idx == 0 else tf_i.add_paragraph()
        pi.space_after = Pt(6)
        ri = pi.add_run()
        ri.text = line
        ri.font.name = "Calibri"
        ri.font.size = Pt(14)
        ri.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # =========================================================================
    # SLIDE 2: BỐI CẢNH & CÂU HỎI NGHIỆP VỤ (D1)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "Chương 1 · Hiểu nghiệp vụ (D1)", "Bài toán điều phối xe đạp công cộng & 3 câu hỏi nghiệp vụ", 2)
    _add_card(s2, 0.6, 1.35, 12.1, 1.25)
    _add_bullets(
        s2, 0.85, 1.48, 11.6, 1.0,
        [("Bối cảnh & Người dùng: ", "Đơn vị vận hành Capital Bikeshare đối mặt tình trạng cạn xe giờ cao điểm & tồn xe ban đêm/ngày mưa. Dự án áp dụng quy trình lặp CRISP-DM từ câu hỏi nghiệp vụ tới Dashboard điều phối.")],
        font_size=15,
    )
    _add_kpi_box(s2, 0.6, 2.85, 3.85, 3.8, "CÂU HỎI 1 (MÔ TẢ & CHẨN ĐOÁN)", "Yếu tố ảnh hưởng?", "Thời tiết, khung giờ, loại ngày ảnh hưởng nhu cầu khách đăng ký & vãng lai ra sao?\n\n→ Tiêu chí: Apriori khớp 100% mlxtend, ≥ 5 luật Lift > 1,5.", BLUE)
    _add_kpi_box(s2, 4.72, 2.85, 3.85, 3.8, "CÂU HỎI 2 (DỰ ĐOÁN – TRỌNG TÂM)", "Dự báo theo giờ?", "Có thể dự báo chính xác lượt thuê theo giờ & cảnh báo giờ cao điểm không?\n\n→ Tiêu chí: R² ≥ 0,85, giảm ≥ 60% RMSE; ROC-AUC ≥ 0,92; k-NN tự cài khớp 100%.", EMERALD)
    _add_kpi_box(s2, 8.85, 2.85, 3.85, 3.8, "CÂU HỎI 3 (PHÂN CỤM & ĐỀ XUẤT)", "Kiểu ngày & Xu hướng?", "Có bao nhiêu kiểu ngày 24h điển hình, tăng trưởng và ngày bất thường nào?\n\n→ Tiêu chí: Silhouette > 0,35; phát hiện đúng Bão Sandy; hoàn thiện Dashboard.", AMBER)

    # =========================================================================
    # SLIDE 3: SỨC KHỎE DỮ LIỆU & TIỀN XỬ LÝ (D2-D3)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "Chương 2 & 3 · Hiểu & Chuẩn bị dữ liệu (D2–D3)", "Làm sạch 2.202 giá trị bất hợp lý, nội suy tuyến tính & giảm chiều PCA", 3)
    _add_kpi_box(s3, 0.6, 1.35, 2.85, 1.45, "QUY MÔ DỮ LIỆU", "17.379 giờ", "3,29M lượt · 0 lỗi cnt = cas + reg", BLUE)
    _add_kpi_box(s3, 3.68, 1.35, 2.85, 1.45, "GIỜ THIẾU / BẤT HỢP LÝ", "165 / 2.202", "22 hum=0 & 2.180 windspeed=0", RED)
    _add_kpi_box(s3, 6.76, 1.35, 2.85, 1.45, "SO SÁNH NỘI SUY", "4,08 vs 6,80", "RMSE Nội suy tuyến tính thắng Trung vị", EMERALD)
    _add_kpi_box(s3, 9.84, 1.35, 2.85, 1.45, "PCA GIẢM CHIỀU", "91,08%", "4 PC giữ >91% phương sai (r temp=0,99)", AMBER)

    _add_card(s3, 0.6, 3.05, 12.1, 3.75)
    _add_picture_fit(s3, "fig05_correlation_pca.png", 0.95, 3.18, 11.4, 3.5)

    # =========================================================================
    # SLIDE 4: KHÁM PHÁ NHU CẦU THEO GIỜ & LOẠI NGÀY (Q1)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "Trả lời Câu hỏi 1 · Khám phá trực quan", "Ngày đi làm tạo 2 đỉnh (8h, 17–18h); cuối tuần tập trung 1 đỉnh (12–16h)", 4)
    _add_card(s4, 0.6, 1.32, 12.1, 4.3)
    _add_picture_fit(s4, "fig02_hourly_by_daytype.png", 0.9, 1.42, 11.5, 4.0)
    _add_card(s4, 0.6, 5.75, 12.1, 1.15)
    _add_bullets(
        s4, 0.85, 5.86, 11.6, 0.95,
        [
            ("Khách đăng ký (81,2%): ", "Chi phối tuyệt đối 2 đỉnh đi làm 08:00 và 17:00–18:00 các ngày Thứ 2–Thứ 6."),
            ("Khách vãng lai (18,8%): ", "Tăng vọt lên 33,7% vào Thứ 7 – Chủ nhật, tập trung giải trí khung 12:00–16:00."),
        ],
        font_size=14,
    )

    # =========================================================================
    # SLIDE 5: HEATMAP & ẢNH HƯỞNG THỜI TIẾT (Q1)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "Trả lời Câu hỏi 1 · Thời tiết & Mật độ tuần", "Nhiệt độ ấm 20–30°C kích cầu mạnh; mưa/tuyết kéo nhu cầu giảm sâu", 5)
    _add_card(s5, 0.6, 1.32, 12.1, 4.4)
    _add_picture_fit(s5, "fig04_temp_weather_impact.png", 0.9, 1.42, 11.5, 4.1)
    _add_card(s5, 0.6, 5.85, 12.1, 1.05)
    _add_bullets(
        s5, 0.85, 5.95, 11.6, 0.9,
        [("Phát hiện chính: ", "Nhiệt độ có tương quan dương mạnh nhất với nhu cầu (r = 0,40), đạt đỉnh ở 25–30°C rồi chững lại; trời mưa/tuyết khiến trung vị lượt thuê giảm hơn 50%.")],
        font_size=14.5,
    )

    # =========================================================================
    # SLIDE 6: LUẬT KẾT HỢP - APRIORI TỰ CÀI (D4a)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "Chương 4 · Luật kết hợp (D4a)", "Apriori tự cài khớp 100% mlxtend; phát hiện luật kích cầu & bảo dưỡng", 6)
    _add_card(s6, 0.6, 1.32, 7.6, 5.5)
    _add_picture_fit(s6, "fig06_association_rules.png", 0.72, 1.55, 7.35, 4.8)

    _add_card(s6, 8.4, 1.32, 4.3, 5.5)
    _add_bullets(
        s6, 8.6, 1.52, 3.9, 5.1,
        [
            ("Kiểm chứng tự cài: ", "Khớp 100% mlxtend (461 tập phổ biến, 425 luật tại min_sup=0,05, min_conf=0,60; sai lệch = 0,0)."),
            ("Luật Nhu cầu Cao: ", "{Cao điểm chiều, Nóng, Quang đãng} → Nhu_cau_Cao (Conf = 97,7%, Lift = 2,97, Kulc = 0,575)."),
            ("Luật Bảo dưỡng: ", "{Đêm khuya 0–5h, Ngày làm việc} → Nhu_cau_Thap (Conf = 98,8%, Lift = 2,99, Kulc = 0,744, IR = 0,49)."),
        ],
        font_size=14,
    )

    # =========================================================================
    # SLIDE 7: DỰ BÁO HỒI QUY (D4b - TRỌNG TÂM)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "Chương 5 · Dự đoán số lượt thuê (D4b – Trọng tâm PT05)", "RF tách riêng Casual + Registered giảm 65,3% RMSE so với Baseline", 7)
    _add_card(s7, 0.6, 1.32, 12.1, 4.25)
    _add_picture_fit(s7, "fig07_regression_comparison.png", 0.9, 1.42, 11.5, 4.0)
    _add_card(s7, 0.6, 5.7, 12.1, 1.2)
    _add_bullets(
        s7, 0.85, 5.8, 11.6, 1.0,
        [
            ("Chống rò rỉ dữ liệu: ", "Chia 80/20 theo trình tự thời gian (2011–08/2012 vs 08–12/2012) trước tiền xử lý; Pipeline + 5-fold CV chỉ trên tập train."),
            ("Hiệu năng vượt trội: ", "RF tách Casual + Registered đạt RMSE = 80,76; MAE = 53,43; R² = 0,8658 (vượt Baseline RMSE = 232,61 và Ridge = 164,02)."),
        ],
        font_size=14,
    )

    # =========================================================================
    # SLIDE 8: PHÂN TÍCH LỖI & TẦM QUAN TRỌNG ĐẶC TRƯNG (D4b)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "Chương 5 · Phân tích lỗi & Feature Importance (D4b)", "Mô hình bám sát nhịp 2 đỉnh; sai số tập trung ở cao điểm 17–18h", 8)
    _add_card(s8, 0.6, 1.32, 12.1, 4.3)
    _add_picture_fit(s8, "fig08_actual_vs_pred_residuals.png", 0.85, 1.45, 11.6, 4.0)
    _add_card(s8, 0.6, 5.75, 12.1, 1.15)
    _add_bullets(
        s8, 0.85, 5.85, 11.6, 0.95,
        [("Top đặc trưng chi phối >80% dự báo: ", "Giờ trong ngày (hr, hr_cos, hr_sin), nhiệt độ (temp_c), năm (yr) và trạng thái ngày làm việc (workingday). Sai số lớn nhất rơi vào khung 17–18h và ngày bão.")],
        font_size=14.5,
    )

    # =========================================================================
    # SLIDE 9: PHÂN LỚP GIỜ CAO ĐIỂM & k-NN TỰ CÀI (D4b)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "Chương 5 · Phân lớp giờ cao điểm (D4b)", "k-NN tự lập trình khớp 100% scikit-learn; Random Forest đạt ROC-AUC = 0,972", 9)
    _add_card(s9, 0.6, 1.32, 12.1, 4.3)
    _add_picture_fit(s9, "fig09_classification_roc_cm.png", 0.95, 1.42, 11.4, 4.05)
    _add_card(s9, 0.6, 5.75, 12.1, 1.15)
    _add_bullets(
        s9, 0.85, 5.85, 11.6, 0.95,
        [
            ("k-NN tự cài (k = 7): ", "Khớp 100,00% trên 3.476 mẫu test so với scikit-learn (Precision = 0,8782, F1 = 0,7189, ROC-AUC = 0,8962)."),
            ("Random Forest (tốt nhất): ", "Precision = 0,9480 (rất ít báo động giả), F1 = 0,8044, ROC-AUC = 0,9721, PR-AUC = 0,9583."),
        ],
        font_size=14,
    )

    # =========================================================================
    # SLIDE 10: PHÂN CỤM 24 GIỜ (D4c)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "Chương 6 · Phân cụm ngày theo biểu đồ 24 giờ (D4c)", "K-Means (k = 3) tách rõ 3 kiểu ngày vận hành (Silhouette = 0,3816)", 10)
    _add_card(s10, 0.6, 1.32, 12.1, 4.25)
    _add_picture_fit(s10, "fig11_clustering_profiles.png", 0.85, 1.42, 11.6, 4.0)
    _add_card(s10, 0.6, 5.7, 12.1, 1.2)
    _add_bullets(
        s10, 0.85, 5.8, 11.6, 1.0,
        [
            ("3 chân dung cụm rõ nét (723 ngày): ", "Đi làm mùa cao điểm (300 ngày, 5.835 lượt/ngày, 2 đỉnh 8h & 17h) · Đi làm mùa thấp điểm (281 ngày, 2.634 lượt/ngày) · Cuối tuần/Lễ (142 ngày, 1 đỉnh trưa 13h, vãng lai 33,7%)."),
            ("So sánh thuật toán: ", "K-Means (0,3816) tương đồng với Ward (0,3852); DBSCAN phát hiện 13 ngày ngoại lai thời tiết cực đoan."),
        ],
        font_size=13.5,
    )

    # =========================================================================
    # SLIDE 11: CHUỖI THỜI GIAN & BÃO SANDY (D4c)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "Chương 6 · Chuỗi thời gian & Bất thường (D4c)", "Tăng trưởng +64,88% (2011→2012) & phát hiện chính xác Bão Sandy (10/2012)", 11)
    _add_card(s11, 0.6, 1.32, 12.1, 4.35)
    _add_picture_fit(s11, "fig12_timeseries_anomalies.png", 0.85, 1.42, 11.6, 4.1)
    _add_card(s11, 0.6, 5.8, 12.1, 1.1)
    _add_bullets(
        s11, 0.85, 5.9, 11.6, 0.9,
        [("Phát hiện bất thường bằng Rolling Z-score (30 ngày, |Z| ≥ 2,5): ", "Phát hiện 16 ngày bất thường, nổi bật nhất là Bão Sandy ngày 29/10/2012 (tụt còn 22 lượt cả ngày, Z = -3,34) và bão tuyết sớm 29/10/2011 (627 lượt, Z = -3,72).")],
        font_size=14,
    )

    # =========================================================================
    # SLIDE 12: DASHBOARD ĐIỀU PHỐI & DEMO 5 PHÚT (D6)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "Chương 7 · Triển khai sản phẩm (D6)", "Dashboard Thuê Xe Đạp TVT (Nhóm 02) & Kịch bản chạy minh họa", 12)
    _add_kpi_box(s12, 0.6, 1.45, 5.85, 2.45, "TÍNH NĂNG DASHBOARD (STREAMLIT + PLOTLY)", "6 Trang · Dark/Light", "• 4 thẻ KPI tổng quan, cơ cấu 4 mùa & 3 vòng tròn độ tin cậy.\n• Bộ lọc tương tác: Năm, Loại ngày, Mùa, Thời tiết.\n• Chạy 100% offline qua 1-click run_demo.cmd.", BLUE)
    _add_kpi_box(s12, 6.85, 1.45, 5.85, 2.45, "CÔNG CỤ MÔ PHỎNG & THỬ NGHIỆM TRỰC TIẾP", "What-If + Live CLI", "• Mô phỏng dự báo What-If: nhập thời tiết ngày mai → báo số xe.\n• Kéo slider đổi min_sup/min_conf (Apriori) & số cụm k ngay trên web.\n• CLI: run_all.py --stage rules/cluster không ghi đè file chốt.", EMERALD)
    _add_card(s12, 0.6, 4.2, 12.1, 2.55)
    _add_bullets(
        s12, 0.85, 4.38, 11.6, 2.2,
        [
            ("0:00 – 1:40 | Tổng quan & Lọc: ", "Trình diễn 4 KPI, lọc Ngày làm việc vs Cuối tuần và Hè vs Đông trên màn hình chính."),
            ("1:40 – 3:45 | Dự báo What-If & Khai phá: ", "Thử tình huống cao điểm 17h trời nắng vs 3h sáng mưa; đổi min_sup & k trực tiếp."),
            ("3:45 – 5:00 | Kiểm chứng Terminal: ", "Chạy 5/5 pytest (python -m tests.test_pipeline) và lệnh đổi tham số theo yêu cầu giảng viên."),
        ],
        font_size=14.5,
    )

    # =========================================================================
    # SLIDE 13: KHUYẾN NGHỊ HÀNH ĐỘNG & HẠN CHẾ (D5-D6)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    _add_header(s13, "Chương 7 · Khuyến nghị hành động & Hạn chế (D5–D6)", "4 hành động cụ thể cho Ban điều hành & lộ trình mở rộng", 13)
    _add_kpi_box(s13, 0.6, 1.4, 5.85, 1.7, "1. ĐIỀU PHỐI NGÀY ĐI LÀM", "Trước 07h & 16h", "Bổ sung xe tại khu dân cư & văn phòng đón 2 đỉnh 584–670 lượt/h.", RED)
    _add_kpi_box(s13, 6.85, 1.4, 5.85, 1.7, "2. KHAI THÁC CUỐI TUẦN", "11h – 16h · 20–30°C", "Dồn xe về công viên/du lịch đón nhóm vãng lai tăng lên 33,7%.", EMERALD)
    _add_kpi_box(s13, 0.6, 3.3, 5.85, 1.7, "3. LẬP LỊCH BẢO DƯỠNG", "Khung 00h – 05h", "Tận dụng 98,8% giờ cầu thấp (Apriori) & ngày mưa lạnh mùa Đông.", BLUE)
    _add_kpi_box(s13, 6.85, 3.3, 5.85, 1.7, "4. CẢNH BÁO RỦI RO & MỞ RỘNG", "+64,9% / năm", "Tích hợp dự báo thời tiết cảnh báo bão & lập kế hoạch tăng đội xe.", AMBER)

    _add_card(s13, 0.6, 5.25, 12.1, 1.6)
    _add_bullets(
        s13, 0.85, 5.36, 11.6, 1.4,
        [
            ("Hạn chế: ", "Chưa có tọa độ trạm (station-to-station), dữ liệu 2011–2012 tại Washington D.C., chưa có lượng mưa định lượng (mm/h)."),
            ("Hướng phát triển: ", "Dựng đồ thị mạng trạm–trạm (PageRank), thử nghiệm LightGBM/XGBoost + lag features, triển khai API dự báo thời gian thực."),
        ],
        font_size=14,
    )

    # =========================================================================
    # SLIDE 14: KẾT LUẬN & CẢM ƠN
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    _set_bg(s14, NAVY)
    bar_end = s14.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.18))
    bar_end.fill.solid()
    bar_end.fill.fore_color.rgb = BLUE
    bar_end.line.fill.background()

    tb_end = s14.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(11.3), Inches(2.5))
    tf_e = tb_end.text_frame
    tf_e.word_wrap = True
    pe1 = tf_e.paragraphs[0]
    pe1.alignment = PP_ALIGN.CENTER
    re1 = pe1.add_run()
    re1.text = "TRÂN TRỌNG CẢM ƠN THẦY VÀ CÁC BẠN ĐÃ LẮNG NGHE!"
    re1.font.name = "Calibri"
    re1.font.size = Pt(32)
    re1.font.bold = True
    re1.font.color.rgb = WHITE

    pe2 = tf_e.add_paragraph()
    pe2.alignment = PP_ALIGN.CENTER
    pe2.space_before = Pt(16)
    re2 = pe2.add_run()
    re2.text = "Mời thầy đặt câu hỏi vấn đáp và yêu cầu chạy minh họa trực tiếp trên Dashboard\nThuê Xe Đạp TVT (Nhóm 02 – Lớp D18CNPM5)"
    re2.font.name = "Calibri"
    re2.font.size = Pt(18)
    re2.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    pe3 = tf_e.add_paragraph()
    pe3.alignment = PP_ALIGN.CENTER
    pe3.space_before = Pt(32)
    re3 = pe3.add_run()
    re3.text = "Nguyễn Thanh Tịnh (23810310439)   ·   Ngô Xuân Trường (23810310345)   ·   Nguyễn Hoàng Việt (23810310438)"
    re3.font.name = "Calibri"
    re3.font.size = Pt(14)
    re3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    prs.save(OUT_PPTX)
    return OUT_PPTX


if __name__ == "__main__":
    out = build_slides()
    print(f"Đã tạo thành công Slide thuyết trình (14 slide) tại: {out} ({out.stat().st_size:,} bytes)")
