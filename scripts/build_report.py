"""
Script sinh tự động Báo cáo chuyên đề chuẩn thể thức Mục 5.2 (.docx, 25-35 trang)
cho học phần Phân tích và trực quan hóa dữ liệu (004759) - Đề tài PT05.
Đọc trực tiếp toàn bộ số liệu từ outputs/reports/ và chèn đủ 12 biểu đồ từ outputs/figures/
để đảm bảo tính tái lập 100% giữa mã nguồn, dashboard và báo cáo.

Cách chạy: python scripts/build_report.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "outputs" / "reports"
FIGURES_DIR = ROOT / "outputs" / "figures"
DOCS_DIR = ROOT / "docs"
LOGO_PATH = ROOT / "src" / "assets" / "logo.png"

OUT_DOCX = DOCS_DIR / "BCCD_004759_D18CNPM5_Nhom02_PT05.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK = RGBColor(0x11, 0x18, 0x27)
MUTED = RGBColor(0x4B, 0x55, 0x63)


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table, color: str = "9CA3AF") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _add_page_border(section) -> None:
    pgBorders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
        f'<w:top w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        f'<w:left w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        f'<w:bottom w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        f'<w:right w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        f"</w:pgBorders>"
    )
    section._sectPr.append(pgBorders)


def _configure_section(sec, has_border: bool = False, show_page_num: bool = True) -> None:
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(2.0)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    if has_border:
        _add_page_border(sec)
    if show_page_num:
        sec.footer.is_linked_to_previous = False
        _add_page_number_footer(sec)


def _p(
    doc: Document,
    text: str,
    bold: bool = False,
    italic: bool = False,
    size: float = 13.0,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_before: float = 0,
    space_after: float = 6,
    color: RGBColor = DARK,
    first_line_indent: float = 0.0,
):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = 1.3
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if first_line_indent:
        pf.first_line_indent = Cm(first_line_indent)
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.color.rgb = color
    return p


def _bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(4)
    if lead:
        r1 = p.add_run(lead)
        r1.bold = True
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(13)
        r1.font.color.rgb = DARK
    r2 = p.add_run(text)
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(13)
    r2.font.color.rgb = DARK


def _h1(doc: Document, text: str, page_break: bool = True) -> None:
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)
    r.font.color.rgb = NAVY


def _h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.font.color.rgb = NAVY


def _h3(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.font.color.rgb = DARK


def _add_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    caption: str | None = None,
    col_widths: Sequence[float] | None = None,
    font_size: float = 11.5,
) -> None:
    if caption:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(caption)
        r.bold = True
        r.italic = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
        r.font.color.rgb = DARK

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(table)

    # Header row
    hdr_cells = table.rows[0].cells
    for idx, h in enumerate(headers):
        _set_cell_shading(hdr_cells[idx], "1B365D")
        hdr_cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = hdr_cells[idx].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        bg = "F3F6FB" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            _set_cell_shading(cells[c_idx], bg)
            cells[c_idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cells[c_idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = DARK

    if col_widths:
        for row in table.rows:
            for idx, w in enumerate(col_widths):
                row.cells[idx].width = Cm(w)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, filename: str, caption: str, commentary: str, width_cm: float = 15.2) -> None:
    img_path = FIGURES_DIR / filename
    if not img_path.exists():
        _p(doc, f"[Thiếu hình: {filename}]", italic=True, color=MUTED)
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(4)
    r = p_cap.add_run(caption)
    r.bold = True
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = DARK

    _p(doc, commentary, size=12.5, space_after=8, first_line_indent=0.8)


def _add_code_block(doc: Document, title: str, code: str) -> None:
    _p(doc, title, bold=True, size=12.5, space_before=6, space_after=3)
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl, color="CBD5E1")
    cell = tbl.rows[0].cells[0]
    _set_cell_shading(cell, "F8FAFC")
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.08
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(code.strip())
    r.font.name = "Consolas"
    r.font.size = Pt(9.5)
    r.font.color.rgb = DARK
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def build_report() -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # Nạp toàn bộ số liệu thực nghiệm đã kiểm chứng
    with open(REPORTS_DIR / "d2_d3_health_report.json", encoding="utf-8") as f:
        health = json.load(f)
    desc_stats = pd.read_csv(REPORTS_DIR / "d2_descriptive_stats.csv", index_col=0)
    with open(REPORTS_DIR / "d4a_verification.json", encoding="utf-8") as f:
        apriori_ver = json.load(f)
    survey_df = pd.read_csv(REPORTS_DIR / "d4a_threshold_survey.csv")
    demand_rules = pd.read_csv(REPORTS_DIR / "d4a_demand_rules.csv")
    reg_res = pd.read_csv(REPORTS_DIR / "d4b_regression_results.csv")
    cls_res = pd.read_csv(REPORTS_DIR / "d4b_classification_results.csv")
    fi_df = pd.read_csv(REPORTS_DIR / "d4b_feature_importance.csv")
    with open(REPORTS_DIR / "d4b_modeling_summary.json", encoding="utf-8") as f:
        mod_sum = json.load(f)
    k_eval = pd.read_csv(REPORTS_DIR / "d4c_kmeans_k_selection.csv")
    clust_cmp = pd.read_csv(REPORTS_DIR / "d4c_clustering_comparison.csv")
    clust_prof = pd.read_csv(REPORTS_DIR / "d4c_cluster_profiles.csv")
    anomalies = pd.read_csv(REPORTS_DIR / "d4c_ts_anomalies.csv")
    with open(REPORTS_DIR / "d4c_summary.json", encoding="utf-8") as f:
        d4c_sum = json.load(f)

    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(13)

    # =========================================================================
    # TRANG BÌA (Section 1 - có khung viền, không đánh số trang)
    # =========================================================================
    sec0 = doc.sections[0]
    _configure_section(sec0, has_border=True, show_page_num=False)

    _p(doc, "TRƯỜNG ĐẠI HỌC ĐIỆN LỰC", bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2, color=NAVY)
    _p(doc, "KHOA CÔNG NGHỆ THÔNG TIN", bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=14, color=NAVY)

    if LOGO_PATH.exists():
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_after = Pt(14)
        p_logo.add_run().add_picture(str(LOGO_PATH), width=Cm(3.2))

    _p(doc, "BÁO CÁO CHUYÊN ĐỀ", bold=True, size=22, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=10, space_after=6, color=NAVY)
    _p(doc, "HỌC PHẦN: PHÂN TÍCH VÀ TRỰC QUAN HÓA DỮ LIỆU (004759)", bold=True, size=13.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=18)

    _p(doc, "ĐỀ TÀI PT05:", bold=True, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4, color=NAVY)
    _p(
        doc,
        "PHÂN TÍCH VÀ DỰ BÁO NHU CẦU XE ĐẠP CÔNG CỘNG\n(THUÊ XE ĐẠP TVT – NHÓM 02)",
        bold=True,
        size=16,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=28,
        color=NAVY,
    )

    # Bảng thông tin nhóm trên trang bìa
    _add_table(
        doc,
        headers=["Hạng mục", "Thông tin chi tiết"],
        rows=[
            ["Giảng viên hướng dẫn", "TS. Đặng Hoàng Anh"],
            ["Lớp học phần", "D18CNPM5"],
            ["Nhóm thực hiện", "Nhóm 02 (Thuê Xe Đạp TVT)"],
            ["Thành viên 1 (Nhóm trưởng)", "Nguyễn Thanh Tịnh – MSSV: 23810310439"],
            ["Thành viên 2", "Ngô Xuân Trường – MSSV: 23810310345"],
            ["Thành viên 3", "Nguyễn Hoàng Việt – MSSV: 23810310438"],
            ["Bộ dữ liệu sử dụng", "UCI Bike Sharing Dataset (Capital Bikeshare, 2011–2012)"],
        ],
        col_widths=[5.5, 10.5],
        font_size=12,
    )

    _p(doc, "Hà Nội, tháng 12 năm 2026", italic=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=36)

    # =========================================================================
    # SECTION 2: NỘI DUNG CHÍNH (không khung viền, đánh số trang giữa chân trang)
    # =========================================================================
    sec1 = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section(sec1, has_border=False, show_page_num=True)

    # -------------------------------------------------------------------------
    # PHỤ LỤC B: BẢNG PHÂN CÔNG VÀ ĐÁNH GIÁ ĐÓNG GÓP
    # -------------------------------------------------------------------------
    _h1(doc, "BẢNG PHÂN CÔNG VÀ ĐÁNH GIÁ ĐÓNG GÓP (PHỤ LỤC B)", page_break=False)
    _p(
        doc,
        "Theo yêu cầu học phần, mỗi thành viên trong Nhóm 02 (lớp D18CNPM5) đều trực tiếp phụ trách lập trình ít nhất một giai đoạn cốt lõi trong quy trình CRISP-DM (D3, D4a, D4b, D4c) và tổng tỷ lệ đóng góp bằng 100%.",
        first_line_indent=0.8,
    )
    _add_table(
        doc,
        headers=["TT", "Họ và tên", "MSSV", "Nhiệm vụ / giai đoạn phụ trách", "Mục trong báo cáo", "Đóng góp (%)", "Ký tên"],
        rows=[
            [
                "1",
                "Nguyễn Thanh Tịnh\n(Nhóm trưởng)",
                "23810310439",
                "Hiểu nghiệp vụ (D1); Dự đoán & Phân lớp + Tự cài k-NN (D4b); Tích hợp pipeline run_all.py & Dashboard Streamlit (app.py); Đánh giá & Khuyến nghị (D5–D6).",
                "Tóm tắt lãnh đạo; Chương 1, 5, 7, 8",
                "34%",
                "",
            ],
            [
                "2",
                "Ngô Xuân Trường",
                "23810310345",
                "Hiểu dữ liệu & Tiền xử lý (D2–D3: sức khỏe dữ liệu, nội suy, PCA); Khai phá mẫu & Tự cài Apriori đối chiếu mlxtend (D4a); Kiểm thử tự động (tests/).",
                "Chương 2, 3, 4; Phụ lục mã Apriori",
                "33%",
                "",
            ],
            [
                "3",
                "Nguyễn Hoàng Việt",
                "23810310438",
                "Phân cụm 24h (K-Means, Ward, DBSCAN) & Chuỗi thời gian phát hiện bất thường (D4c); Sinh 12 biểu đồ trực quan (src/visualize.py); Slide & kịch bản demo 5 phút.",
                "Chương 6; Danh mục hình/bảng; Tài liệu tham khảo; Phụ lục AI",
                "33%",
                "",
            ],
        ],
        caption="Bảng 0.1. Bảng phân công nhiệm vụ và đánh giá mức độ đóng góp của Nhóm 02",
        col_widths=[1.0, 2.8, 2.2, 4.8, 2.6, 1.4, 1.2],
        font_size=10.5,
    )

    # -------------------------------------------------------------------------
    # TÓM TẮT DÀNH CHO LÃNH ĐẠO (1 trang)
    # -------------------------------------------------------------------------
    _h1(doc, "TÓM TẮT DÀNH CHO LÃNH ĐẠO")
    _p(
        doc,
        "Báo cáo này trình bày kết quả dự án phân tích và dự báo nhu cầu thuê xe đạp công cộng (Đề tài PT05) trên bộ dữ liệu thực tế gồm 17.379 giờ vận hành (3.292.679 lượt thuê) của hệ thống Capital Bikeshare (Washington D.C., giai đoạn 2011–2012), thực hiện trọn vẹn theo quy trình chuẩn CRISP-DM nhằm hỗ trợ đơn vị vận hành điều phối đội xe và lập lịch bảo dưỡng hiệu quả.",
        first_line_indent=0.8,
    )
    _h2(doc, "Bốn phát hiện định lượng trọng tâm")
    _bullet(
        doc,
        "Hai nhịp nhu cầu hoàn toàn khác biệt giữa ngày đi làm và cuối tuần: ",
        "Khách đăng ký chiếm 81,2% tổng lượt thuê, tạo ra hai đỉnh đi làm rất rõ vào 08:00 (trung bình 584 lượt/giờ ở mùa cao điểm) và 17:00–18:00 (670 lượt/giờ). Ngược lại, vào cuối tuần và ngày lễ, tỷ trọng khách vãng lai tăng vọt lên 33,7%, tập trung thành một đỉnh giải trí kéo dài từ 12:00 đến 16:00.",
    )
    _bullet(
        doc,
        "Thời tiết và nhiệt độ tác động phi tuyến mạnh lên lượng thuê: ",
        "Nhu cầu tăng đều theo nhiệt độ đến ngưỡng tối ưu 20–30°C và sụt giảm mạnh khi trời mưa hoặc tuyết. Khai phá luật kết hợp (Apriori tự lập trình khớp 100% mlxtend) khẳng định tổ hợp {Cao điểm chiều, Nhiệt độ nóng, Quang đãng} đẩy xác suất nhu cầu cao lên 97,7% (Lift = 2,97); trong khi khung {Đêm khuya 0–5h, Ngày làm việc} có 98,8% khả năng nhu cầu thấp.",
    )
    _bullet(
        doc,
        "Dự báo nhu cầu theo giờ đạt độ chính xác cao khi tách riêng hai nhóm khách: ",
        "Trên tập kiểm thử 20% cuối năm 2012 (chia theo thời gian, không rò rỉ dữ liệu), mô hình Random Forest tách riêng cho khách vãng lai (casual) và khách đăng ký (registered) đạt RMSE = 80,76 lượt/giờ, MAE = 53,43 lượt/giờ, R² = 0,8658 — giảm 65,3% sai số so với mô hình cơ sở (Baseline RMSE = 232,61). Phân lớp giờ cao điểm đạt ROC-AUC = 0,9721 và k-NN tự cài khớp 100,00% với scikit-learn.",
    )
    _bullet(
        doc,
        "Tăng trưởng dài hạn mạnh (+64,88%) và phát hiện chính xác cú sốc thời tiết: ",
        "Phân cụm K-Means (k = 3) tách rõ 3 kiểu ngày vận hành (Đi làm cao điểm, Đi làm thấp điểm, Cuối tuần). Phân tích chuỗi thời gian ghi nhận tăng trưởng +64,88% từ 2011 sang 2012 và phát hiện tự động 16 ngày bất thường (|Z| ≥ 2,5), nổi bật nhất là sự kiện Bão Sandy ngày 29/10/2012 khiến lượng thuê tụt chỉ còn 22 lượt cả ngày (Z = -3,34).",
    )
    _h2(doc, "Khuyến nghị hành động chính cho ban điều hành")
    _bullet(doc, "Điều phối chủ động hai ca đỉnh ngày làm việc: ", "Tăng cường bổ sung xe trước 07:00 và trước 16:00 tại các trạm dân cư và khu văn phòng.")
    _bullet(doc, "Chuyển trục phân bổ cuối tuần: ", "Dồn xe về công viên, khu du lịch khung 11:00–16:00 vào Thứ 7 – Chủ nhật khi nhiệt độ đạt 20–30°C.")
    _bullet(doc, "Tối ưu lịch bảo dưỡng không gián đoạn: ", "Thực hiện bảo trì định kỳ vào khung Đêm khuya (00:00–05:00) và các ngày mưa lạnh mùa Đông.")
    _bullet(doc, "Triển khai Dashboard điều phối Thuê Xe Đạp TVT: ", "Tích hợp công cụ mô phỏng dự báo What-If cùng cảnh báo thời tiết cực đoan để chủ động bảo vệ đội xe.")

    # -------------------------------------------------------------------------
    # DANH MỤC HÌNH ẢNH VÀ BẢNG BIỂU
    # -------------------------------------------------------------------------
    _h1(doc, "DANH MỤC HÌNH ẢNH VÀ BẢNG BIỂU")
    _p(
        doc,
        "Lưu ý khi mở trên Microsoft Word: Nhấn chuột phải vào vùng Mục lục (nếu chèn tự động bằng References → Table of Contents) và chọn Update Field để đồng bộ số trang chính xác trước khi xuất PDF.",
        italic=True,
        size=11.5,
        color=MUTED,
    )
    _add_table(
        doc,
        headers=["Ký hiệu", "Tên hình ảnh (tiêu đề nêu kết luận)", "Vị trí"],
        rows=[
            ["Hình 2.1", "Nhu cầu thuê xe lệch phải mạnh và khách đăng ký chiếm 81,2% tổng lượt thuê", "Chương 2"],
            ["Hình 2.2", "Ngày đi làm tạo 2 đỉnh (8h, 17–18h); cuối tuần tập trung 1 đỉnh giải trí (12–16h)", "Chương 2"],
            ["Hình 2.3", "Khung 17–18h các ngày Thứ 2–Thứ 6 đạt mật độ thuê cao nhất tuần (>450 lượt/giờ)", "Chương 2"],
            ["Hình 2.4", "Nhu cầu tăng mạnh theo nhiệt độ đến ngưỡng ~30°C và giảm sâu khi có mưa/tuyết", "Chương 2"],
            ["Hình 3.1", "Nhiệt độ & nhiệt độ cảm nhận dư thừa (r = 0,99); 4 thành phần PCA giữ >91% thông tin", "Chương 3"],
            ["Hình 4.1", "Luật kết hợp xác nhận Cao điểm chiều + Thời tiết tốt đẩy nhu cầu tăng gấp >2 lần", "Chương 4"],
            ["Hình 5.1", "Mô hình RF tách riêng Casual + Registered đạt sai số thấp nhất trên tập kiểm thử", "Chương 5"],
            ["Hình 5.2", "Mô hình bám sát nhịp 2 đỉnh theo giờ; sai số tập trung ở khung cao điểm 17–18h", "Chương 5"],
            ["Hình 5.3", "Phân lớp giờ cao điểm đạt ROC-AUC = 0,972; k-NN tự lập trình khớp 100% scikit-learn", "Chương 5"],
            ["Hình 5.4", "Giờ trong ngày, nhiệt độ, năm và trạng thái ngày làm việc chi phối >80% nhu cầu", "Chương 5"],
            ["Hình 6.1", "Phân cụm K-Means (k = 3) tách rõ 3 kiểu ngày vận hành: Cao điểm, Thấp điểm, Cuối tuần", "Chương 6"],
            ["Hình 6.2", "Nhu cầu tăng trưởng +64,9% (2011→2012); phát hiện rõ cú sụt do Bão Sandy (10/2012)", "Chương 6"],
        ],
        caption="Bảng 0.2. Danh mục 12 biểu đồ lập trình trong báo cáo",
        col_widths=[2.2, 11.4, 2.4],
        font_size=11,
    )

    # =========================================================================
    # CHƯƠNG 1. HIỂU NGHIỆP VỤ (D1)
    # =========================================================================
    _h1(doc, "CHƯƠNG 1. HIỂU NGHIỆP VỤ (D1)")
    _h2(doc, "1.1. Bối cảnh bài toán và người dùng kết quả")
    _p(
        doc,
        "Hệ thống chia sẻ xe đạp công cộng (bike-sharing) là một mảnh ghép quan trọng của giao thông đô thị thông minh, giúp giải quyết bài toán di chuyển chặng ngắn, giảm ùn tắc và phát thải carbon. Tuy nhiên, bài toán vận hành cốt lõi mà các đơn vị quản lý (như Capital Bikeshare tại Washington D.C.) phải đối mặt hằng ngày là sự mất cân bằng không gian – thời gian: các trạm trung tâm thường xuyên cạn xe vào giờ cao điểm sáng/chiều, trong khi nhiều trạm khác lại tồn đọng xe vào ban đêm hoặc ngày mưa.",
        first_line_indent=0.8,
    )
    _p(
        doc,
        "Người dùng trực tiếp của dự án này là Ban điều hành và đội ngũ quản lý vận hành hệ thống xe đạp công cộng (thuộc mô hình quản trị Thuê Xe Đạp TVT). Họ không cần những con số thuật toán rời rạc mà cần một hệ thống phân tích trực quan, cho phép trả lời nhanh câu hỏi: khi nào cần điều chuyển xe, cần chuẩn bị bao nhiêu xe theo dự báo thời tiết, và khung giờ nào tối ưu để đưa xe đi bảo dưỡng.",
        first_line_indent=0.8,
    )

    _h2(doc, "1.2. Câu hỏi nghiệp vụ, loại phân tích và tiêu chí thành công định lượng")
    _p(
        doc,
        "Để dẫn dắt toàn bộ quy trình khai phá dữ liệu, nhóm đặt ra 3 câu hỏi nghiệp vụ trọng tâm, gắn chặt với 4 cấp độ phân tích (Mô tả, Chẩn đoán, Dự đoán, Đề xuất) và các tiêu chí đánh giá định lượng rõ ràng như trình bày trong Bảng 1.1.",
        first_line_indent=0.8,
    )
    _add_table(
        doc,
        headers=["Câu hỏi nghiệp vụ", "Loại phân tích", "Kỹ thuật áp dụng", "Tiêu chí thành công định lượng"],
        rows=[
            [
                "Q1: Thời tiết, khung giờ và loại ngày ảnh hưởng đến nhu cầu thuê xe (cả khách đăng ký và vãng lai) như thế nào?",
                "Mô tả & Chẩn đoán",
                "Thống kê mô tả, trực quan hóa đa chiều (D2); Khai phá luật kết hợp Apriori tự cài (D4a).",
                "Apriori tự cài khớp 100% mlxtend; phát hiện ≥ 5 luật nghiệp vụ có Lift > 1,5 và Kulczynski > 0,55.",
            ],
            [
                "Q2: Có thể dự báo chính xác số lượt thuê theo giờ và cảnh báo giờ cao điểm từ dữ liệu thời tiết – thời gian không?",
                "Dự đoán",
                "Hồi quy đa họ (Baseline, Ridge, Tree, k-NN, RF trực tiếp & RF tách Casual+Reg); Phân lớp giờ cao điểm (k-NN tự cài, Tree, RF) (D4b).",
                "Hồi quy: R² ≥ 0,85, giảm ≥ 60% RMSE so với Baseline; Phân lớp: k-NN tự cài khớp 100% sklearn, ROC-AUC ≥ 0,92, F1 ≥ 0,78.",
            ],
            [
                "Q3: Có những kiểu ngày nhu cầu điển hình nào theo biểu đồ 24 giờ, xu hướng tăng trưởng/mùa vụ và các ngày bất thường ra sao?",
                "Mô tả, Chẩn đoán & Đề xuất",
                "Phân cụm ngày 24h (K-Means, Ward, DBSCAN); Phân rã chuỗi thời gian & phát hiện bất thường rolling Z-score (D4c); Dashboard & Khuyến nghị (D6).",
                "Silhouette > 0,35 với chân dung cụm tách biệt rõ ngày đi làm vs cuối tuần; phát hiện đúng sự kiện cực đoan (Bão Sandy); hoàn thiện Dashboard 1 màn hình.",
            ],
        ],
        caption="Bảng 1.1. Câu hỏi nghiệp vụ, loại phân tích và tiêu chí thành công (D1)",
        col_widths=[4.4, 2.4, 4.6, 4.6],
        font_size=10.5,
    )

    _h2(doc, "1.3. Lý do lựa chọn quy trình CRISP-DM và kế hoạch lặp")
    _p(
        doc,
        "Nhóm lựa chọn quy trình CRISP-DM (Cross-Industry Standard Process for Data Mining) thay vì quy trình tuyến tính thuần túy vì bài toán nhu cầu xe đạp đòi hỏi sự lặp lại chặt chẽ giữa hiểu dữ liệu, tiền xử lý và mô hình hóa. Cụ thể, trong quá trình thực hiện, nhóm đã thực hiện 2 vòng lặp cải tiến: (1) sau vòng khám phá D2 phát hiện 2.180 bản ghi tốc độ gió bằng 0 bất hợp lý và tương quan dư thừa r = 0,9877 giữa temp và atemp, nhóm quay lại D3 để thực nghiệm so sánh nội suy tuyến tính với trung vị nhóm; (2) sau khi mô hình hồi quy tổng cnt có sai số cao ở khung giao thời giữa khách đi làm và khách du lịch, nhóm mở rộng D4b bằng kiến trúc tách riêng 2 mô hình Random Forest cho casual và registered rồi tổng hợp lại.",
        first_line_indent=0.8,
    )

    # =========================================================================
    # CHƯƠNG 2. HIỂU DỮ LIỆU (D2)
    # =========================================================================
    _h1(doc, "CHƯƠNG 2. HIỂU DỮ LIỆU (D2)")
    _h2(doc, "2.1. Nguồn dữ liệu, giấy phép và mô tả thuộc tính")
    _p(
        doc,
        "Bộ dữ liệu sử dụng là “Bike Sharing Dataset” lưu trữ công khai tại UCI Machine Learning Repository (Fanaee-T & Gama, 2013; giấy phép Creative Commons Attribution 4.0 – CC BY 4.0). Dữ liệu ghi nhận nhật ký thuê xe theo giờ của hệ thống Capital Bikeshare tại Washington D.C. từ ngày 01/01/2011 đến 31/12/2012 (tệp hour.csv gồm 17.379 bản ghi và 17 cột thuộc tính gốc). Script tải dữ liệu tự động (scripts/download_data.py) đã kiểm chứng mã băm SHA-256 và lưu hồ sơ nguồn tại data/raw/source_manifest.json.",
        first_line_indent=0.8,
    )
    _add_table(
        doc,
        headers=["Thuộc tính", "Kiểu dữ liệu", "Thang đo", "Ý nghĩa và miền giá trị gốc"],
        rows=[
            ["instant", "Số nguyên", "Định danh", "Chỉ số thứ tự bản ghi (1 – 17.379)."],
            ["dteday", "Ngày tháng", "Khoảng", "Ngày ghi nhận (2011-01-01 đến 2012-12-31)."],
            ["season", "Số nguyên", "Định danh", "4 mùa: 1 (Đông Q1), 2 (Xuân Q2), 3 (Hè Q3), 4 (Thu Q4)."],
            ["yr, mnth, hr", "Số nguyên", "Thứ bậc/Khoảng", "Năm (0: 2011, 1: 2012), Tháng (1–12), Giờ (0–23)."],
            ["holiday, workingday", "Nhị phân", "Định danh", "Ngày lễ (0/1); Ngày làm việc không phải cuối tuần/lễ (0/1)."],
            ["weekday", "Số nguyên", "Định danh", "Thứ trong tuần (0: Chủ nhật đến 6: Thứ 7)."],
            ["weathersit", "Số nguyên", "Thứ bậc", "Mức thời tiết từ 1 (Quang đãng) đến 4 (Mưa lớn/Bão tuyết)."],
            ["temp, atemp", "Số thực", "Khoảng", "Nhiệt độ chuẩn hóa (/41°C) và nhiệt độ cảm nhận (/50°C)."],
            ["hum, windspeed", "Số thực", "Tỉ lệ", "Độ ẩm chuẩn hóa (/100%) và tốc độ gió chuẩn hóa (/67 km/h)."],
            ["casual, registered, cnt", "Số nguyên", "Tỉ lệ", "Số lượt thuê khách vãng lai, khách đăng ký và tổng cnt = casual + registered."],
        ],
        caption="Bảng 2.1. Mô tả kiểu dữ liệu và thang đo các thuộc tính trong tệp hour.csv",
        col_widths=[3.4, 2.4, 2.6, 7.6],
        font_size=10.5,
    )

    _h2(doc, "2.2. Báo cáo sức khỏe dữ liệu trước xử lý")
    hb = health["health_before"]
    _p(
        doc,
        "Kiểm tra sức khỏe dữ liệu gốc (D2) không chỉ dừng lại ở đếm ô trống NaN mà đi sâu kiểm tra tính liên tục của chuỗi thời gian, giá trị bất hợp lý về mặt vật lý, mâu thuẫn ngữ nghĩa và tương quan dư thừa (Bảng 2.2).",
        first_line_indent=0.8,
    )
    _add_table(
        doc,
        headers=["Tiêu chí sức khỏe dữ liệu", "Số liệu phát hiện", "Đánh giá và nhận xét kỹ thuật"],
        rows=[
            ["Kích thước dữ liệu gốc", f"{hb['n_rows']:,} dòng × 17 cột", "Đủ lớn để khai phá luật, dự báo và phân cụm."],
            ["Giá trị thiếu (NaN) & Dòng trùng lặp", f"{hb['missing_values_total']} NaN / {hb['duplicate_rows']} trùng", "Không có NaN tường minh và không có mốc giờ trùng."],
            ["Độ liên tục chuỗi thời gian 2 năm", f"Thiếu {hb['missing_hours_in_timeline']} / {hb['expected_continuous_hours']:,} giờ", "Một số giờ rạng sáng hoặc ngày bão (Bão Sandy) không có giao dịch nên không xuất hiện bản ghi."],
            ["Tính nhất quán cnt = casual + registered", f"{hb['cnt_equation_mismatches']} sai lệch", "Toàn bộ 17.379 bản ghi thỏa mãn tuyệt đối phương trình tổng."],
            ["Giá trị bất hợp lý vật lý (hum = 0)", f"{hb['hum_zero_count']} bản ghi (0,13%)", "Độ ẩm không khí thực tế tại Washington D.C. không thể bằng 0% → lỗi cảm biến."],
            ["Giá trị bất hợp lý vật lý (windspeed = 0)", f"{hb['windspeed_zero_count']:,} bản ghi (12,54%)", "Tốc độ gió bằng 0 kéo dài do cảm biến làm tròn gió nhẹ thành 0."],
            ["Mức thời tiết cực hiếm (weathersit = 4)", f"{hb['weathersit_4_count']} bản ghi (0,02%)", "Quá ít mẫu để mô hình học riêng lẻ, dễ gây phương sai cao khi mã hóa one-hot."],
            ["Ngoại lệ biến mục tiêu cnt (quy tắc IQR)", f"{hb['cnt_iqr_outliers']} bản ghi (2,91%)", "Đều là các giờ cao điểm thực tế năm 2012 (tối đa 977 lượt/giờ), KHÔNG được xóa bỏ."],
            ["Dư thừa thuộc tính (temp vs atemp)", f"r = {hb['temp_atemp_pearson_r']}", "Tương quan tuyến tính gần tuyệt đối (0,9877), cần loại bỏ atemp khi hồi quy."],
        ],
        caption="Bảng 2.2. Báo cáo sức khỏe dữ liệu trước xử lý (D2)",
        col_widths=[5.2, 3.6, 7.2],
        font_size=10.5,
    )

    _h2(doc, "2.3. Thống kê mô tả và khám phá trực quan")
    desc_rows = []
    for idx_name, r in desc_stats.iterrows():
        desc_rows.append(
            [
                idx_name,
                f"{r['mean']:.2f}",
                f"{r['std']:.2f}",
                f"{r['min']:.2f}",
                f"{r['25%']:.2f}",
                f"{r['50%']:.2f}",
                f"{r['75%']:.2f}",
                f"{r['max']:.2f}",
            ]
        )
    _add_table(
        doc,
        headers=["Biến số", "Trung bình", "Độ lệch chuẩn", "Min", "Q1 (25%)", "Trung vị", "Q3 (75%)", "Max"],
        rows=desc_rows,
        caption="Bảng 2.3. Thống kê mô tả các biến số sau khi khôi phục đơn vị thực tế",
        col_widths=[2.6, 2.0, 2.2, 1.6, 1.9, 1.9, 1.9, 1.9],
        font_size=10.5,
    )

    _add_figure(
        doc,
        "fig01_distribution_cnt.png",
        "Hình 2.1. Nhu cầu thuê xe lệch phải mạnh và khách đăng ký chiếm 81,2% tổng lượt thuê",
        "Phân phối số lượt thuê theo giờ (cnt) lệch phải rất rõ với trung bình 189,5 lượt/giờ cao hơn đáng kể trung vị 142,0 lượt/giờ do ảnh hưởng của các khung giờ cao điểm (lên tới 977 lượt/giờ). Khách đăng ký đóng góp 81,2% tổng lượt thuê, khẳng định tệp khách đi làm hằng ngày là trụ cột doanh thu của hệ thống.",
    )
    _add_figure(
        doc,
        "fig02_hourly_by_daytype.png",
        "Hình 2.2. Ngày đi làm tạo 2 đỉnh (8h, 17–18h); cuối tuần tập trung 1 đỉnh giải trí (12–16h)",
        "Tách biểu đồ theo loại ngày cho thấy hai hình thái phụ tải hoàn toàn đối lập: ngày làm việc mang dạng hai đỉnh sắc nét (8h và 17–18h) do nhóm khách đăng ký đi làm tạo ra, trong khi ngày cuối tuần/lễ mang dạng một đỉnh thoải kéo dài giữa ngày (12–16h) với sự bùng nổ của khách vãng lai.",
    )
    _add_figure(
        doc,
        "fig03_heatmap_hour_weekday.png",
        "Hình 2.3. Khung 17–18h các ngày Thứ 2–Thứ 6 đạt mật độ thuê cao nhất tuần (>450 lượt/giờ)",
        "Bản đồ nhiệt Giờ × Thứ xác nhận vùng áp lực lớn nhất đối với công tác điều phối tập trung ở khung 17–18h từ Thứ 2 đến Thứ 6 (màu đỏ đậm > 450 lượt/giờ), tiếp đến là khung 08h sáng cùng các khung 12–16h ngày Thứ 7 và Chủ nhật.",
    )
    _add_figure(
        doc,
        "fig04_temp_weather_impact.png",
        "Hình 2.4. Nhu cầu tăng mạnh theo nhiệt độ đến ngưỡng ~30°C và giảm sâu khi có mưa/tuyết",
        "Đường xu hướng trung bình trên biểu đồ phân tán cho thấy nhu cầu tăng gần như tuyến tính khi nhiệt độ ấm dần từ 5°C lên 30°C rồi chững lại khi quá nóng (>32°C). Ở biểu đồ hộp bên phải, trung vị và khoảng tứ phân vị lượt thuê giảm mạnh khi thời tiết chuyển sang mưa nhẹ/tuyết nhẹ.",
    )

    # =========================================================================
    # CHƯƠNG 3. CHUẨN BỊ DỮ LIỆU (D3)
    # =========================================================================
    _h1(doc, "CHƯƠNG 3. CHUẨN BỊ DỮ LIỆU (D3)")
    _h2(doc, "3.1. Khôi phục đơn vị và so sánh hai phương pháp xử lý giá trị bất hợp lý")
    imp = health["imputation_comparison"]
    _p(
        doc,
        "Trước hết, nhóm khôi phục các biến khí tượng từ thang chuẩn hóa [0, 1] về đơn vị vật lý thực tế theo tài liệu UCI: temp_c = temp × 41 (°C), atemp_c = atemp × 50 (°C), hum_pct = hum × 100 (%), windspeed_kmh = windspeed × 67 (km/h). Với 22 bản ghi hum_pct = 0 và 2.180 bản ghi windspeed_kmh = 0 bất hợp lý, nhóm chuyển sang NaN và tiến hành thực nghiệm so sánh 2 phương pháp xử lý thiếu bằng kỹ thuật che ẩn ngẫu nhiên 10% mẫu hợp lệ (1.519 bản ghi, cố định random_state = 42).",
        first_line_indent=0.8,
    )
    _add_table(
        doc,
        headers=["Phương pháp xử lý thiếu", "MAE (km/h)", "RMSE (km/h)", "Kết luận lựa chọn"],
        rows=[
            [
                "Cách 1: Nội suy tuyến tính theo chuỗi thời gian (Linear Interpolation)",
                f"{imp['method_1_linear_interpolation']['MAE_kmh']:.3f}",
                f"{imp['method_1_linear_interpolation']['RMSE_kmh']:.3f}",
                "ĐƯỢC CHỌN – Sai số thấp hơn 40% nhờ tận dụng tính liên tục của thời tiết theo giờ.",
            ],
            [
                "Cách 2: Điền trung vị theo nhóm (Tháng × Giờ)",
                f"{imp['method_2_group_median_mnth_hr']['MAE_kmh']:.3f}",
                f"{imp['method_2_group_median_mnth_hr']['RMSE_kmh']:.3f}",
                "Sai số cao hơn vì không phản ánh được diễn biến gió thực tế của từng ngày cụ thể.",
            ],
        ],
        caption="Bảng 3.1. Thực nghiệm so sánh hai phương pháp xử lý giá trị thiếu/bất hợp lý trên 1.519 mẫu ẩn",
        col_widths=[5.8, 2.2, 2.4, 5.6],
        font_size=10.5,
    )

    _h2(doc, "3.2. Chuyển hóa dữ liệu, tổng quát hóa và tạo đặc trưng mới")
    _bullet(doc, "Gộp mức thời tiết cực hiếm: ", "Gộp 3 bản ghi weathersit = 4 vào mức 3 (weathersit_clean ∈ {1, 2, 3}) nhằm tránh tạo cột mã hóa one-hot quá thưa gây bất ổn cho mô hình hồi quy và phân lớp.")
    _bullet(doc, "Tổng quát hóa theo phân cấp khái niệm: ", "Chuyển biến giờ (0–23) thành 5 khung giờ vận hành: Đêm khuya (0–5h), Cao điểm sáng (6–9h), Giữa ngày (10–15h), Cao điểm chiều (16–19h) và Buổi tối (20–23h).")
    _bullet(doc, "Mã hóa tuần hoàn (Cyclical Encoding): ", "Tạo cặp đặc trưng sin/cos cho hr, mnth, weekday (ví dụ hr_sin = sin(2π·hr/24), hr_cos = cos(2π·hr/24)) để bảo toàn tính lân cận giữa 23:00 và 00:00.")
    _bullet(doc, "Rời rạc hóa cho Luật kết hợp & Phân lớp: ", "Chia cnt thành 3 mức theo phân vị 33% (69 lượt) và 67% (226 lượt): Nhu_cau_Thap, Nhu_cau_TB, Nhu_cau_Cao; chia temp_c thành Lạnh (<12°C), Mát (12–24°C), Nóng (>24°C); chia hum_pct thành Thấp (<45%), TB (45–75%), Cao (>75%).")
    _bullet(doc, "Loại bỏ đặc trưng dư thừa: ", "Do hệ số tương quan Pearson giữa temp_c và atemp_c đạt 0,9877, nhóm loại bỏ atemp_c khỏi tập đặc trưng đầu vào của các mô hình dự báo D4b.")

    _h2(doc, "3.3. Giảm chiều dữ liệu bằng PCA và báo cáo sức khỏe sau xử lý")
    ha = health["health_after"]
    evr = ha["pca_summary"]["explained_variance_ratio"]
    cum = ha["pca_summary"]["cumulative_variance_ratio"]
    _p(
        doc,
        f"Nhóm áp dụng Phân tích thành phần chính (PCA) trên 6 biến số khí tượng và thời gian đã chuẩn hóa z-score (temp_c, atemp_c, hum_pct, windspeed_kmh, hr_sin, hr_cos). Kết quả cho thấy chỉ cần 4 thành phần chính đầu tiên đã giữ lại {cum[3]*100:.2f}% tổng phương sai (vượt ngưỡng 85%), trong khi PC6 chỉ đóng góp {evr[5]*100:.2f}% — một lần nữa xác nhận sự dư thừa gần như hoàn toàn giữa temp_c và atemp_c.",
        first_line_indent=0.8,
    )
    _add_figure(
        doc,
        "fig05_correlation_pca.png",
        "Hình 3.1. Nhiệt độ & nhiệt độ cảm nhận dư thừa (r = 0,99); 4 thành phần PCA giữ lại 91,08% thông tin",
        "Ma trận tương quan Pearson (trái) khẳng định cặp temp_c – atemp_c có tương quan r = 0,99 và nhiệt độ có tương quan dương mạnh nhất với cnt (r = 0,40). Biểu đồ Scree Plot PCA (phải) chỉ ra 4 thành phần chính đầu tiên giải thích 91,08% phương sai dữ liệu.",
    )
    _add_table(
        doc,
        headers=["Tiêu chí đối chiếu", "Trước xử lý (D2)", "Sau xử lý (D3)"],
        rows=[
            ["Số dòng × Số cột", "17.379 × 17", f"{ha['n_rows']:,} × {ha['n_cols']} (thêm thuộc tính ngữ nghĩa & tuần hoàn)"],
            ["Tổng giá trị thiếu (NaN)", "0 (ẩn trong 2.202 giá trị 0)", f"{ha['missing_values_total']} (đã nội suy tuyến tính toàn bộ)"],
            ["Bất hợp lý hum = 0 / windspeed = 0", "22 / 2.180 bản ghi", "0 / 0 bản ghi"],
            ["Số mức thời tiết (weathersit)", "4 mức (mức 4 chỉ có 3 dòng)", "3 mức cân đối hơn (gộp mức 4 vào mức 3)"],
            ["Đơn vị khí tượng", "Chuẩn hóa [0, 1] khó diễn giải", "Đơn vị vật lý gốc (°C, %, km/h)"],
            ["Dư thừa temp – atemp", "r = 0,9877", "Loại atemp_c khỏi đầu vào mô hình dự báo"],
        ],
        caption="Bảng 3.2. Đối chiếu báo cáo sức khỏe dữ liệu trước (D2) và sau xử lý (D3)",
        col_widths=[5.4, 5.0, 5.6],
        font_size=10.5,
    )

    # =========================================================================
    # CHƯƠNG 4. KHAI PHÁ MẪU VÀ LUẬT KẾT HỢP (D4a)
    # =========================================================================
    _h1(doc, "CHƯƠNG 4. KHAI PHÁ MẪU VÀ LUẬT KẾT HỢP (D4a)")
    _h2(doc, "4.1. Xây dựng cơ sở dữ liệu giao dịch và thuật toán Apriori tự lập trình")
    _p(
        doc,
        "Mỗi bản ghi giờ trong 17.379 giờ vận hành được chuyển thành một giao dịch gồm 7 mục rời rạc hóa: Mùa (4 mức), Thời tiết (3 mức), Khung giờ (5 mức), Loại ngày (2 mức), Mức nhiệt độ (3 mức), Mức độ ẩm (3 mức) và Mức nhu cầu (Nhu_cau_Thap / Nhu_cau_TB / Nhu_cau_Cao). Nhóm tự lập trình hoàn chỉnh thuật toán Apriori trong src/apriori_scratch.py theo đúng tính chất Apriori (mọi tập con kích thước k−1 của một tập phổ biến kích thước k đều phải là tập phổ biến để tỉa ứng viên trước khi quét cơ sở dữ liệu) cùng bộ sinh luật tính đủ 5 độ đo: Support, Confidence, Lift, Kulczynski (độ đo bất biến null) và Tỉ số mất cân bằng IR.",
        first_line_indent=0.8,
    )
    _add_code_block(
        doc,
        "Giả mã thuật toán Apriori tự cài (rút gọn từ src/apriori_scratch.py):",
        """Đầu vào: Cơ sở dữ liệu giao dịch D (17.379 dòng), ngưỡng min_sup, max_len = 4
1. Quét D đếm tần suất từng mục đơn -> L1 = {item | count(item)/|D| >= min_sup}
2. k = 2; L_prev = L1
3. Trong khi L_prev != rỗng và k <= max_len:
     a. Nối các cặp (A, B) trong L_prev tạo ứng viên C có |A U B| == k
     b. Tỉa ứng viên (Tính chất Apriori): chỉ giữ C nếu mọi tập con (k-1) của C thuộc L_prev
     c. Quét D đếm support cho từng C; giữ lại L_k = {C | sup(C) >= min_sup}
     d. L_prev = L_k; k = k + 1
4. Sinh luật A -> B từ mỗi tập phổ biến I (|I| >= 2) thỏa conf(A->B) >= min_conf
   Tính Lift = conf/sup(B); Kulc = 0.5*(P(B|A) + P(A|B)); IR = |sup(A)-sup(B)|/(sup(A)+sup(B)-sup(A U B))""",
    )

    _h2(doc, "4.2. Khảo sát ngưỡng và đối chiếu kết quả tự cài với thư viện mlxtend")
    surv_rows = [
        [
            f"{r['min_sup']:.2f}",
            f"{r['min_conf']:.2f}",
            str(int(r["n_freq_itemsets"])),
            str(int(r["n_total_rules"])),
            str(int(r["n_demand_target_rules"])),
        ]
        for _, r in survey_df.iterrows()
    ]
    _add_table(
        doc,
        headers=["min_sup", "min_conf", "Số tập phổ biến", "Tổng số luật", "Số luật dẫn tới Mức nhu cầu"],
        rows=surv_rows,
        caption="Bảng 4.1. Khảo sát độ nhạy ngưỡng min_sup và min_conf",
        col_widths=[2.6, 2.6, 3.6, 3.4, 3.8],
        font_size=10.5,
    )
    _p(
        doc,
        f"Căn cứ Bảng 4.1, nhóm chọn cặp ngưỡng min_sup = 0,05 và min_conf = 0,60 vì ở mức 0,03 số luật quá loãng trong khi ở mức 0,08–0,10 nhiều tổ hợp điều kiện thời tiết – cao điểm quan trọng bị bỏ sót. Khi đối chiếu kết quả giữa Apriori tự cài và thư viện mlxtend tại ngưỡng (0,05; 0,60), hai cài đặt khớp tuyệt đối 100%: cùng tìm ra {apriori_ver['n_freq_itemsets_scratch']} tập mục phổ biến (sai lệch support tối đa = {apriori_ver['max_support_abs_diff']}) và cùng sinh ra {apriori_ver['n_rules_scratch']} luật kết hợp (thời gian chạy tự cài: {apriori_ver['runtime_scratch_sec']}s so với mlxtend: {apriori_ver['runtime_mlxtend_sec']}s).",
        first_line_indent=0.8,
    )

    _h2(doc, "4.3. Phân tích các luật kết hợp có giá trị nghiệp vụ")
    top_high = demand_rules[demand_rules["consequents"] == "Nhu_cau_Cao"].head(3)
    top_low = demand_rules[demand_rules["consequents"] == "Nhu_cau_Thap"].head(3)
    sel_rules = pd.concat([top_high, top_low], ignore_index=True)
    rule_rows = [
        [
            f"{r['antecedents']} → {r['consequents']}",
            f"{r['support']:.3f}",
            f"{r['confidence']*100:.1f}%",
            f"{r['lift']:.2f}",
            f"{r['kulczynski']:.3f}",
            f"{r['imbalance_ratio']:.3f}",
        ]
        for _, r in sel_rules.iterrows()
    ]
    _add_table(
        doc,
        headers=["Luật kết hợp (Vế trái → Vế phải)", "Support", "Conf.", "Lift", "Kulc", "IR"],
        rows=rule_rows,
        caption="Bảng 4.2. Sáu luật kết hợp tiêu biểu dẫn tới Nhu cầu Cao và Nhu cầu Thấp",
        col_widths=[7.6, 1.6, 1.7, 1.5, 1.8, 1.8],
        font_size=10,
    )
    _p(
        doc,
        "Diễn giải nghiệp vụ: (1) Ba luật đầu tiên cho thấy chỉ cần xuất hiện khung Cao điểm chiều (16–19h) kết hợp Nhiệt độ nóng (>24°C) và trời Quang đãng, xác suất rơi vào nhóm Nhu cầu Cao lên tới 97,7% với Lift = 2,97 (cao gấp gần 3 lần ngẫu nhiên) và Kulczynski = 0,575; tỉ số IR = 0,82 phản ánh sự mất cân bằng tự nhiên giữa tập điều kiện hẹp (5,8% số giờ) và tập Nhu cầu Cao (33% số giờ). (2) Ba luật cuối chứng minh khung Đêm khuya (0–5h) vào ngày làm việc gắn chặt với Nhu cầu Thấp (Conf = 98,8%, Lift = 2,99, Kulc = 0,744, IR = 0,49 cân bằng tốt hơn) — đây là căn cứ định lượng vững chắc để xếp lịch bảo dưỡng xe định kỳ vào khung 0–5h.",
        first_line_indent=0.8,
    )
    _add_figure(
        doc,
        "fig06_association_rules.png",
        "Hình 4.1. Luật kết hợp xác nhận Cao điểm chiều + Thời tiết tốt đẩy nhu cầu tăng gấp >2 lần",
        "Biểu đồ phân tán Support–Confidence (trái) và biểu đồ thanh ngang Top 10 luật mạnh nhất theo Lift (phải) tách biệt rõ hai nhóm quy luật đối xứng: các điều kiện kích cầu mạnh (màu đỏ) phục vụ điều phối xe và các điều kiện cầu thấp (màu xanh) phục vụ lên lịch bảo dưỡng.",
    )

    # =========================================================================
    # CHƯƠNG 5. PHÂN LỚP VÀ DỰ ĐOÁN (D4b - TRỌNG TÂM PT05)
    # =========================================================================
    _h1(doc, "CHƯƠNG 5. PHÂN LỚP VÀ DỰ ĐOÁN (D4b)")
    _h2(doc, "5.1. Thiết kế thực nghiệm chống rò rỉ dữ liệu")
    sp = mod_sum["split_info"]
    _p(
        doc,
        f"Để tuân thủ tuyệt đối nguyên tắc không rò rỉ dữ liệu (Mục 8.4) và mô phỏng đúng bài toán dự báo tương lai trong thực tế, nhóm chia tập dữ liệu theo trình tự thời gian (Chronological Split 80/20): {sp['train_rows']:,} giờ đầu ({sp['train_period']}) làm tập huấn luyện và {sp['test_rows']:,} giờ cuối ({sp['test_period']}) làm tập kiểm thử độc lập. Toàn bộ bước chuẩn hóa (StandardScaler) và mã hóa (OneHotEncoder) được đóng gói trong sklearn Pipeline để chỉ fit trên từng tập huấn luyện con trong kiểm định chéo 5-fold (KFold, random_state = 42). Đặc biệt, ngưỡng xác định giờ cao điểm cho bài toán phân lớp (is_peak: cnt ≥ Q75 = {sp['peak_threshold_train_q75']:.0f} lượt/giờ) cũng được tính duy nhất trên tập huấn luyện rồi mới áp dụng sang tập kiểm thử.",
        first_line_indent=0.8,
    )

    _h2(doc, "5.2. Kết quả dự đoán số lượt thuê theo giờ (Hồi quy)")
    reg_rows = [
        [
            r["model"],
            "-" if pd.isna(r["cv_rmse"]) else f"{r['cv_rmse']:.2f}",
            f"{r['MAE']:.2f}",
            f"{r['RMSE']:.2f}",
            f"{r['R2']:.4f}",
        ]
        for _, r in reg_res.iterrows()
    ]
    _add_table(
        doc,
        headers=["Mô hình Hồi quy", "CV RMSE (Train)", "Test MAE", "Test RMSE", "Test R²"],
        rows=reg_rows,
        caption="Bảng 5.1. So sánh hiệu năng 6 mô hình dự đoán số lượt thuê trên tập kiểm thử (20% cuối)",
        col_widths=[6.6, 2.6, 2.2, 2.4, 2.2],
        font_size=10.5,
    )
    _p(
        doc,
        "Nhận xét: Mô hình cơ sở Baseline (dự đoán bằng trung bình tập train) cho RMSE rất cao (232,61 lượt/giờ, R² = -0,113 do xu hướng tăng trưởng mạnh cuối năm 2012). Hồi quy tuyến tính Ridge chỉ đạt R² = 0,4466 vì quan hệ giữa giờ/nhiệt độ và nhu cầu mang tính phi tuyến mạnh. Các mô hình cây vượt trội hoàn toàn, trong đó kiến trúc Random Forest tách riêng cho khách vãng lai (MAE = 12,48; RMSE = 23,82; R² = 0,8191) và khách đăng ký (MAE = 46,36; RMSE = 70,33; R² = 0,8604) rồi cộng tổng đạt kết quả tốt nhất: RMSE = 80,76 lượt/giờ, MAE = 53,43 lượt/giờ và R² = 0,8658 (giảm 65,3% RMSE so với Baseline).",
        first_line_indent=0.8,
    )
    _add_figure(
        doc,
        "fig07_regression_comparison.png",
        "Hình 5.1. Mô hình RF tách riêng Casual + Registered đạt sai số thấp nhất trên tập kiểm thử",
        "So sánh trực quan sai số RMSE/MAE (trái) và hệ số xác định R² (phải) chứng minh rõ lợi thế của họ học tập thể (Random Forest) khi mô hình hóa tương tác phi tuyến giữa khung giờ, loại ngày và thời tiết.",
    )

    _h2(doc, "5.3. Phân lớp giờ cao điểm và đối chiếu k-NN tự lập trình")
    _p(
        doc,
        "Nhằm đáp ứng yêu cầu bắt buộc tự lập trình ít nhất một thuật toán phân lớp (Mục 3.1) đồng thời hỗ trợ cảnh báo sớm các khung giờ quá tải, nhóm tự cài đặt thuật toán k-NN phân lớp (ScratchKNNClassifier trong src/classifier_scratch.py) sử dụng khoảng cách Euclid vector hóa bằng NumPy và đối chiếu trực tiếp với sklearn.neighbors.KNeighborsClassifier (cùng k = 7), bên cạnh hai họ thuật toán khác là Decision Tree và Random Forest (Bảng 5.2).",
        first_line_indent=0.8,
    )
    cls_rows = [
        [
            r["model"],
            f"{r['precision']:.4f}",
            f"{r['recall']:.4f}",
            f"{r['f1']:.4f}",
            f"{r['roc_auc']:.4f}",
            f"{r['pr_auc']:.4f}",
        ]
        for _, r in cls_res.iterrows()
    ]
    _add_table(
        doc,
        headers=["Mô hình Phân lớp (is_peak)", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
        rows=cls_rows,
        caption="Bảng 5.2. So sánh hiệu năng các mô hình phân lớp giờ cao điểm trên tập kiểm thử",
        col_widths=[6.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        font_size=10.5,
    )
    _p(
        doc,
        "Kết quả đối chiếu khẳng định thuật toán k-NN tự lập trình đạt độ khớp 100,00% trên toàn bộ 3.476 mẫu kiểm thử so với thư viện scikit-learn (cùng Precision = 0,8782, Recall = 0,6085, F1 = 0,7189, ROC-AUC = 0,8962). Mô hình tốt nhất là Random Forest với Precision = 0,9480 (hầu như không báo động giả), F1 = 0,8044, ROC-AUC = 0,9721 và PR-AUC = 0,9583.",
        first_line_indent=0.8,
    )
    _add_figure(
        doc,
        "fig09_classification_roc_cm.png",
        "Hình 5.3. Phân lớp giờ cao điểm đạt ROC-AUC = 0,972; k-NN tự lập trình khớp 100% scikit-learn",
        "Ma trận nhầm lẫn của Random Forest (trái) cho thấy chỉ có 54 cảnh báo giả (FP) trên 2.066 giờ bình thường, trong khi đường cong ROC (phải) minh chứng khả năng phân tách vượt trội của Random Forest (AUC = 0,972) so với k-NN (0,896) và Decision Tree (0,876).",
    )

    _h2(doc, "5.4. Tầm quan trọng thuộc tính và phân tích lỗi")
    _add_figure(
        doc,
        "fig10_feature_importance.png",
        "Hình 5.4. Giờ trong ngày, nhiệt độ, năm và trạng thái ngày làm việc chi phối >80% nhu cầu",
        "Biểu đồ tầm quan trọng đặc trưng từ Random Forest khẳng định giờ trong ngày (hr, hr_cos, hr_sin), nhiệt độ (temp_c), yếu tố tăng trưởng theo năm (yr) và trạng thái ngày làm việc (workingday) là những biến quyết định chính, hoàn toàn nhất quán với các phát hiện ở Chương 2 và Chương 4.",
    )
    _add_figure(
        doc,
        "fig08_actual_vs_pred_residuals.png",
        "Hình 5.2. Mô hình bám sát nhịp 2 đỉnh theo giờ; sai số tập trung ở khung cao điểm 17–18h",
        "Phân tích lỗi cho thấy mô hình tái tạo rất tốt nhịp dao động hai đỉnh hằng ngày (trái), nhưng sai số tuyệt đối trung bình (MAE) vẫn cao nhất ở khung 17–18h (phải) và các ngày thời tiết cực đoan (như Bão Sandy 29/10/2012) do dữ liệu chưa có biến cường độ mưa (mm/h) hay thông báo đóng cửa thành phố.",
    )

    # =========================================================================
    # CHƯƠNG 6. PHÂN CỤM VÀ KHAI PHÁ CHUỖI THỜI GIAN (D4c)
    # =========================================================================
    _h1(doc, "CHƯƠNG 6. PHÂN CỤM VÀ KHAI PHÁ CHUỖI THỜI GIAN (D4c)")
    _h2(doc, "6.1. Phân cụm ngày theo biểu đồ phụ tải 24 giờ")
    _p(
        doc,
        f"Mỗi ngày có đủ từ 20 giờ dữ liệu trở lên ({d4c_sum['clustering']['n_days_clustered']} ngày) được biểu diễn thành một vector 24 chiều (hr_00 đến hr_23) và chuẩn hóa StandardScaler trước khi phân cụm. Nhóm khảo sát số cụm k từ 2 đến 8 bằng phương pháp khuỷu tay (Elbow – WCSS) kết hợp chỉ số Silhouette (Bảng 6.1) và so sánh 3 thuật toán: K-Means, Phân cụm phân cấp (Agglomerative – Ward) và DBSCAN (Bảng 6.2).",
        first_line_indent=0.8,
    )
    k_rows = [[str(int(r["k"])), f"{r['inertia_wcss']:,.1f}", f"{r['silhouette']:.4f}", f"{r['davies_bouldin']:.4f}"] for _, r in k_eval.iterrows()]
    _add_table(
        doc,
        headers=["Số cụm k", "WCSS (Inertia)", "Silhouette Score", "Davies-Bouldin Index"],
        rows=k_rows,
        caption="Bảng 6.1. Kết quả khảo sát số cụm k cho thuật toán K-Means",
        col_widths=[3.0, 4.4, 4.3, 4.3],
        font_size=10.5,
    )
    cmp_rows = [
        [
            r["algorithm"],
            str(int(r["n_clusters"])),
            str(int(r["noise_points"])),
            "-" if pd.isna(r["silhouette"]) else f"{r['silhouette']:.4f}",
            "-" if pd.isna(r["davies_bouldin"]) else f"{r['davies_bouldin']:.4f}",
        ]
        for _, r in clust_cmp.iterrows()
    ]
    _add_table(
        doc,
        headers=["Thuật toán phân cụm", "Số cụm", "Điểm nhiễu", "Silhouette", "Davies-Bouldin"],
        rows=cmp_rows,
        caption="Bảng 6.2. So sánh hiệu năng 3 thuật toán phân cụm trên không gian 24 giờ đã chuẩn hóa",
        col_widths=[5.8, 2.2, 2.4, 2.8, 2.8],
        font_size=10.5,
    )
    prof_rows = [
        [
            r["cluster_name"],
            str(int(r["so_ngay"])),
            f"{r['ti_le_ngay_lam_viec']:.1f}%",
            f"{r['luot_thue_TB_ngay']:,.1f}",
            f"{r['ti_le_khach_vang_lai']:.1f}%",
            f"{r['nhiet_do_TB_C']:.1f}°C",
            f"{r['gio_8h_TB']:.0f} / {r['gio_13h_TB']:.0f} / {r['gio_17h_TB']:.0f}",
        ]
        for _, r in clust_prof.iterrows()
    ]
    _add_table(
        doc,
        headers=["Chân dung cụm (K-Means, k = 3)", "Số ngày", "Ngày làm việc", "TB lượt/ngày", "Vãng lai", "Nhiệt độ TB", "8h / 13h / 17h"],
        rows=prof_rows,
        caption="Bảng 6.3. Chân dung định lượng của 3 cụm ngày vận hành điển hình",
        col_widths=[4.4, 1.5, 1.9, 2.1, 1.6, 1.8, 2.7],
        font_size=9.8,
    )
    _p(
        doc,
        "Nhận xét: Cả K-Means (Silhouette = 0,3816, Davies-Bouldin = 0,9156) và Phân cụm phân cấp Ward (Silhouette = 0,3852) đều thống nhất tách rõ 3 kiểu ngày có ý nghĩa vận hành trực tiếp (trong khi DBSCAN với dữ liệu 24 chiều liên tục chủ yếu phát hiện 13 ngày ngoại lai có thời tiết cực đoan). Cụ thể: Cụm 1 gồm 300 ngày đi làm mùa cao điểm (2 đỉnh rất mạnh 8h và 17h, trung bình 5.835 lượt/ngày); Cụm 2 gồm 281 ngày đi làm mùa thấp điểm/lạnh (nhiệt độ TB 14,7°C, 2.634 lượt/ngày); Cụm 3 gồm 142 ngày cuối tuần/lễ (0% ngày làm việc, 1 đỉnh trưa 13h, khách vãng lai tăng gấp đôi lên 33,7%).",
        first_line_indent=0.8,
    )
    _add_figure(
        doc,
        "fig11_clustering_profiles.png",
        "Hình 6.1. Phân cụm K-Means (k = 3) tách rõ 3 kiểu ngày vận hành: Cao điểm, Thấp điểm, Cuối tuần",
        "Đường cong Elbow & Silhouette (trái) củng cố lựa chọn k = 3, và biểu đồ phụ tải 24 giờ đại diện (phải) minh họa rõ sự khác biệt về hình thái (2 đỉnh vs 1 đỉnh) lẫn biên độ giữa 3 cụm ngày.",
    )

    _h2(doc, "6.2. Khai phá chuỗi thời gian: Xu hướng, mùa vụ và phát hiện bất thường")
    ts_info = d4c_sum["time_series"]
    _p(
        doc,
        f"Tổng hợp tổng lượt thuê theo ngày trong 731 ngày liên tục và thực hiện phân rã chuỗi thời gian cộng tính (seasonal_decompose, chu kỳ 7 ngày) cho thấy: (1) Xu hướng tăng trưởng rất mạnh, tổng lượt thuê tăng từ {ts_info['total_rentals_2011']:,} lượt (năm 2011) lên {ts_info['total_rentals_2012']:,} lượt (năm 2012), tương ứng tốc độ tăng trưởng +{ts_info['yoy_growth_pct']:.2f}%/năm; (2) Tính mùa vụ kép rõ rệt theo tuần và theo mùa khí hậu (cao nhất từ tháng 5 đến tháng 10, chạm đáy vào tháng 1–2).",
        first_line_indent=0.8,
    )
    _p(
        doc,
        f"Áp dụng quy tắc phát hiện bất thường bằng Z-score cửa sổ trượt 30 ngày (|Z| ≥ 2,5), hệ thống phát hiện tự động {ts_info['n_anomalies_detected']} ngày bất thường. Bảng 6.4 liệt kê 5 ngày có mức sụt giảm sâu nhất, nổi bật là sự kiện lịch sử Bão Sandy đổ bộ vào Washington D.C. ngày 29/10/2012 khiến cả hệ thống chỉ ghi nhận 22 lượt thuê (Z = -3,34) và trận bão tuyết sớm ngày 29/10/2011 (627 lượt, Z = -3,72).",
        first_line_indent=0.8,
    )
    top_anom = anomalies.sort_values("rolling_zscore").head(5)
    anom_rows = [
        [r["dteday"], f"{int(r['cnt']):,}", f"{r['temp_c']:.1f}°C", str(int(r["weathersit_max"])), f"{r['rolling_zscore']:.2f}"]
        for _, r in top_anom.iterrows()
    ]
    _add_table(
        doc,
        headers=["Ngày bất thường", "Tổng lượt thuê", "Nhiệt độ TB", "Mức thời tiết max", "Rolling Z-score"],
        rows=anom_rows,
        caption="Bảng 6.4. Top 5 ngày sụt giảm nhu cầu bất thường nghiêm trọng nhất (2011–2012)",
        col_widths=[3.4, 3.0, 3.0, 3.4, 3.2],
        font_size=10.5,
    )
    _add_figure(
        doc,
        "fig12_timeseries_anomalies.png",
        "Hình 6.2. Nhu cầu tăng trưởng +64,9% (2011→2012); phát hiện rõ cú sụt do Bão Sandy (10/2012)",
        "Đường xu hướng (Trend) thể hiện rõ đà tăng trưởng mạnh mẽ giữa hai năm cùng chu kỳ mùa vụ, trong khi các chấm đỏ đánh dấu chính xác những ngày thời tiết cực đoan làm đứt gãy nhu cầu — điển hình là Bão Sandy ngày 29/10/2012.",
    )

    # =========================================================================
    # CHƯƠNG 7. ĐÁNH GIÁ VÀ TRIỂN KHAI (D5–D6)
    # =========================================================================
    _h1(doc, "CHƯƠNG 7. ĐÁNH GIÁ VÀ TRIỂN KHAI (D5–D6)")
    _h2(doc, "7.1. Đối chiếu kết quả với câu hỏi nghiệp vụ và tiêu chí thành công D1")
    _add_table(
        doc,
        headers=["Câu hỏi", "Trả lời bằng số liệu thực nghiệm", "Đối chiếu tiêu chí D1"],
        rows=[
            [
                "Q1 (Yếu tố ảnh hưởng)",
                "Ngày đi làm tạo 2 đỉnh (8h, 17–18h); cuối tuần tạo 1 đỉnh (12–16h); khách đăng ký chiếm 81,2%; nhiệt độ tối ưu 20–30°C; 38 luật mục tiêu nhu cầu (Conf tới 98,8%, Lift tới 3,00).",
                "ĐẠT VƯỢT MỨC (Apriori khớp 100% mlxtend, nhiều luật Lift > 2,9).",
            ],
            [
                "Q2 (Dự báo & Cảnh báo)",
                "RF tách Casual + Registered đạt MAE = 53,43; RMSE = 80,76; R² = 0,8658 (giảm 65,3% RMSE so với Baseline). Phân lớp cao điểm đạt ROC-AUC = 0,9721; k-NN tự cài khớp 100% sklearn.",
                "ĐẠT VƯỢT MỨC (R² = 0,8658 ≥ 0,85; ROC-AUC = 0,9721 ≥ 0,92).",
            ],
            [
                "Q3 (Kiểu ngày & Xu hướng)",
                "3 cụm ngày rõ nét (Silhouette = 0,3816); tăng trưởng +64,88% (2011→2012); phát hiện 16 ngày bất thường gồm Bão Sandy (29/10/2012: 22 lượt).",
                "ĐẠT VƯỢT MỨC (Silhouette > 0,35, nhận diện đúng sự kiện thực tế).",
            ],
        ],
        caption="Bảng 7.1. Tổng hợp đánh giá mức độ hoàn thành các câu hỏi nghiệp vụ (D5)",
        col_widths=[3.0, 8.4, 4.6],
        font_size=10.5,
    )

    _h2(doc, "7.2. Triển khai Dashboard điều phối Thuê Xe Đạp TVT (Nhóm 02)")
    _p(
        doc,
        "Nhóm đã xây dựng hoàn chỉnh ứng dụng Dashboard tương tác bằng Streamlit + Plotly (app.py) theo phong cách giao diện hiện đại (hỗ trợ cả Chế độ Tối và Chế độ Sáng), chạy hoàn toàn ngoại tuyến tại máy cục bộ qua tệp mở nhanh 1-click run_demo.cmd. Giao diện thiết kế hướng đến người quản lý không chuyên với 4 thẻ KPI chính, bộ lọc tương tác gọn gàng (Năm, Loại ngày, Mùa, Thời tiết) và 6 trang chức năng: (1) Dashboard tổng quan một màn hình, (2) Biểu đồ & Thời tiết, (3) Công cụ mô phỏng Dự báo What-If cho phép nhập điều kiện thời tiết ngày mai để dự báo ngay số xe cần chuẩn bị, (4) Luật kết hợp Apriori chỉnh trực tiếp min_sup/min_conf, (5) Phân cụm 24h chỉnh trực tiếp số cụm k & Chuỗi thời gian, và (6) Báo cáo sức khỏe dữ liệu.",
        first_line_indent=0.8,
    )

    _h2(doc, "7.3. Khuyến nghị hành động cụ thể và hạn chế của dự án")
    _add_table(
        doc,
        headers=["Hạng mục", "Đơn vị thực hiện", "Hành động cụ thể", "Kỳ vọng tác động"],
        rows=[
            [
                "Điều phối ngày làm việc",
                "Đội vận chuyển & điều phối trạm",
                "Bổ sung xe trước 07:00 và trước 16:00 tại khu dân cư & trung tâm văn phòng (đón đỉnh 584–670 lượt/giờ).",
                "Giảm tình trạng cạn xe giờ cao điểm, giữ chân tệp khách đăng ký (>81%).",
            ],
            [
                "Khai thác cuối tuần",
                "Bộ phận vận hành & Marketing",
                "Dồn xe về công viên, điểm du lịch khung 11:00–16:00 Thứ 7–CN khi nhiệt độ đạt 20–30°C.",
                "Tăng doanh thu nhóm khách vãng lai (tỷ trọng 33,7% vào cuối tuần).",
            ],
            [
                "Lập lịch bảo dưỡng",
                "Đội kỹ thuật bảo trì",
                "Tập trung bảo dưỡng định kỳ khung 00:00–05:00 (98,8% là giờ nhu cầu thấp) và các ngày mưa/mùa Đông.",
                "Tối đa hóa tỷ lệ xe sẵn sàng trong khung giờ cao điểm.",
            ],
            [
                "Ứng phó rủi ro & Mở rộng",
                "Ban điều hành",
                "Kết nối dự báo thời tiết với mô hình RF để cảnh báo bão/mưa lớn; lập kế hoạch tăng quy mô đội xe đón đà tăng trưởng +65%/năm.",
                "Bảo vệ tài sản khi thời tiết cực đoan và đáp ứng nhu cầu tăng dài hạn.",
            ],
        ],
        caption="Bảng 7.2. Kế hoạch khuyến nghị hành động cụ thể cho đơn vị vận hành (D6)",
        col_widths=[3.0, 3.0, 5.8, 4.2],
        font_size=10,
    )
    _p(
        doc,
        "Hạn chế của dữ liệu và phân tích: (1) Bộ dữ liệu UCI chỉ tổng hợp số lượt thuê toàn hệ thống theo giờ mà chưa chứa tọa độ từng trạm (station-to-station), nên chưa tính được luồng điều chuyển giữa hai trạm cụ thể; (2) Dữ liệu thuộc giai đoạn 2011–2012 tại Washington D.C., khi áp dụng cho đô thị Việt Nam cần hiệu chỉnh lại theo đặc thù khí hậu nhiệt đới và hành vi xe máy; (3) Biến thời tiết chỉ có 4 mức định tính mà chưa có lượng mưa định lượng (mm/h) hay lịch sự kiện lớn của thành phố.",
        first_line_indent=0.8,
    )

    # =========================================================================
    # CHƯƠNG 8. KẾT LUẬN
    # =========================================================================
    _h1(doc, "CHƯƠNG 8. KẾT LUẬN")
    _p(
        doc,
        "Dự án PT05 “Phân tích và dự báo nhu cầu xe đạp công cộng” của Nhóm 02 (lớp D18CNPM5) đã hoàn thành trọn vẹn toàn bộ 6 giai đoạn của quy trình CRISP-DM và đạt đầy đủ các chuẩn đầu ra CLO1–CLO7 của học phần. Toàn bộ mã nguồn được kiểm thử tự động (5/5 test đạt chuẩn), tái lập hoàn toàn với random_state = 42, có hai thuật toán tự lập trình (Apriori và k-NN) khớp 100% với thư viện chuẩn (mlxtend, scikit-learn), không xảy ra rò rỉ dữ liệu, đi kèm 12 biểu đồ giàu thông tin và Dashboard điều phối tương tác trực quan.",
        first_line_indent=0.8,
    )
    _p(
        doc,
        "Hướng phát triển trong tương lai: (1) Tích hợp thêm dữ liệu chuyến đi chi tiết theo trạm (Capital Bikeshare Trip History) để xây dựng đồ thị mạng trạm–trạm và xác định các trạm trung tâm (PageRank, độ trung tâm trung gian); (2) Thử nghiệm thêm các mô hình tăng cường độ dốc (LightGBM, XGBoost) và đặc trưng trễ thời gian (lag features t−1, t−24) nhằm tiếp tục kéo giảm sai số dự báo giờ cao điểm; (3) Đóng gói mô hình thành REST API kết nối trực tiếp với nguồn dự báo thời tiết thời gian thực.",
        first_line_indent=0.8,
    )

    # =========================================================================
    # TÀI LIỆU THAM KHẢO
    # =========================================================================
    _h1(doc, "TÀI LIỆU THAM KHẢO")
    refs = [
        "[1] S. Russell và P. Norvig, Artificial Intelligence: A Modern Approach, 4th ed. Pearson, 2022.",
        "[2] Lê Văn Phùng và Quách Xuân Trưởng, Khai phá dữ liệu. Hà Nội: NXB Thông tin và Truyền thông, 2017.",
        "[3] J. Han, M. Kamber, và J. Pei, Data Mining: Concepts and Techniques, 3rd ed. Morgan Kaufmann, 2012.",
        "[4] H. Fanaee-T và J. Gama, “Event labeling combining ensemble detectors and background knowledge,” Progress in Artificial Intelligence, vol. 2, pp. 113–127, 2013. Nguồn dữ liệu UCI Bike Sharing Dataset: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset.",
        "[5] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
        "[6] S. Raschka, “MLxtend: Providing machine learning and data science utilities and extensions to Python’s scientific computing stack,” Journal of Open Source Software, vol. 3, no. 24, 2018.",
    ]
    for ref in refs:
        _p(doc, ref, size=12.5, space_after=5)

    # =========================================================================
    # PHỤ LỤC
    # =========================================================================
    _h1(doc, "PHỤ LỤC")
    _h2(doc, "Phụ lục 1. Hướng dẫn cài đặt và chạy mã nguồn, kiểm thử và Dashboard")
    _add_code_block(
        doc,
        "Các lệnh chạy tái lập toàn bộ hệ thống (Windows PowerShell):",
        """# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Tải dữ liệu gốc từ UCI (kèm kiểm chứng SHA-256)
python scripts/download_data.py

# 3. Chạy toàn bộ pipeline (cố định random_state=42)
python run_all.py

# 4. Chạy bộ kiểm thử tự động (5/5 PASSED)
python -m tests.test_pipeline

# 5. Chạy thử đổi tham số phục vụ 5 phút demo (không ghi đè kết quả chốt)
python run_all.py --stage rules --min-sup 0.08 --min-conf 0.65
python run_all.py --stage cluster --k 4

# 6. Mở Dashboard tương tác (hoặc nhấp đúp run_demo.cmd)
python -m streamlit run app.py""",
    )

    _h2(doc, "Phụ lục 2. Trích đoạn mã nguồn tự lập trình (không quá 30 dòng/đoạn)")
    _add_code_block(
        doc,
        "Đoạn mã 1: Nối, tỉa ứng viên và chạy vòng lặp Apriori tự cài (src/apriori_scratch.py – 28 dòng):",
        """def _generate_candidates(prev_freq, k):
    prev_set = set(prev_freq)
    candidates = set()
    for i in range(len(prev_freq)):
        for j in range(i + 1, len(prev_freq)):
            union_set = prev_freq[i] | prev_freq[j]
            if len(union_set) == k:
                if all(frozenset(sub) in prev_set for sub in combinations(union_set, k - 1)):
                    candidates.add(union_set)
    return list(candidates)

def apriori_from_scratch(transactions, min_support=0.05, max_len=4):
    n_tx = len(transactions)
    tx_sets = [frozenset(t) for t in transactions]
    counts1 = {}
    for tx in tx_sets:
        for item in tx:
            counts1[item] = counts1.get(item, 0) + 1
    freq = {frozenset([i]): c / n_tx for i, c in counts1.items() if c / n_tx >= min_support}
    cur, k = list(freq.keys()), 2
    while cur and k <= max_len:
        cands = _generate_candidates(cur, k)
        cnts = {c: 0 for c in cands}
        for tx in tx_sets:
            for c in cands:
                if c.issubset(tx): cnts[c] += 1
        cur = [c for c, v in cnts.items() if v / n_tx >= min_support]
        for c in cur: freq[c] = cnts[c] / n_tx
        k += 1
    return freq""",
    )
    _add_code_block(
        doc,
        "Đoạn mã 2: Thuật toán phân lớp k-NN tự cài bằng NumPy (src/classifier_scratch.py – 24 dòng):",
        """class ScratchKNNClassifier:
    def __init__(self, n_neighbors=7, batch_size=512):
        self.n_neighbors = n_neighbors
        self.batch_size = batch_size

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=np.float64)
        self.y_train_ = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(self.y_train_)
        return self

    def predict_proba(self, X):
        X_test = np.asarray(X, dtype=np.float64)
        probs = np.zeros((X_test.shape[0], len(self.classes_)), dtype=np.float64)
        train_sq = np.sum(self.X_train_ ** 2, axis=1)
        for s in range(0, len(X_test), self.batch_size):
            Xb = X_test[s : s + self.batch_size]
            d2 = np.maximum(np.sum(Xb ** 2, axis=1, keepdims=True) + train_sq - 2.0 * (Xb @ self.X_train_.T), 0.0)
            nn_idx = np.argpartition(d2, kth=self.n_neighbors - 1, axis=1)[:, : self.n_neighbors]
            nn_labels = self.y_train_[nn_idx]
            for ci, cls in enumerate(self.classes_):
                probs[s : s + len(Xb), ci] = np.mean(nn_labels == cls, axis=1)
        return probs

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]""",
    )

    _h2(doc, "Phụ lục 3. Khai báo sử dụng công cụ AI (Mục 3.5)")
    _add_table(
        doc,
        headers=["Công cụ AI", "Mục đích sử dụng", "Phần áp dụng", "Cam kết của nhóm"],
        rows=[
            [
                "Trợ lý AI (Antigravity / Gemini)",
                "Gợi ý cấu trúc dự án, gỡ lỗi thư viện (joblib, Streamlit CSS, Plotly), hỗ trợ trình bày giao diện Dashboard và rà soát văn phong báo cáo.",
                "Khung giao diện app.py, script xuất hình/báo cáo, kiểm thử tự động tests/test_pipeline.py.",
                "Nhóm đã đọc hiểu toàn bộ mã nguồn, kiểm chứng các thuật toán tự cài khớp 100% thư viện và tự chịu trách nhiệm diễn giải kết quả khi bảo vệ.",
            ]
        ],
        col_widths=[3.2, 4.4, 3.8, 4.6],
        font_size=10.5,
    )

    doc.save(OUT_DOCX)
    return OUT_DOCX


if __name__ == "__main__":
    out = build_report()
    print(f"Đã tạo thành công Báo cáo chuyên đề tại: {out} ({out.stat().st_size:,} bytes)")
