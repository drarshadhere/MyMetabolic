from io import BytesIO
from typing import Dict, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, Image

import qrcode


def _qr_image_bytes(url: str) -> BytesIO:
    """Return a PNG QR code as BytesIO for the given URL."""
    buf = BytesIO()
    img = qrcode.make(url)
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _kv_table(data: Dict[str, Dict], style_title: ParagraphStyle) -> Table:
    """Render a key→value table from nested dict sections."""
    rows = []
    for section, contents in data.items():
        rows.append([Paragraph(f"<b>{section}</b>", style_title), ""])  # section header row
        for k, v in contents.items():
            rows.append([str(k), str(v)])
        rows.append(["", ""])  # spacer row

    table = Table(rows, colWidths=[7 * cm, 10 * cm])
    table.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.whitesmoke),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def create_pdf_report(
    patient_name: str,
    clinic_name: str,
    doctor_name: str,
    logo_path: Optional[str],
    whatsapp_text: str,
    whatsapp_url: str,
    summary_dict: Dict[str, Dict],
    plan_dict: Dict[str, str],
    title: str = "MyMetabolic AI Report",
) -> bytes:
    """Build a branded, single‑column PDF report and return its bytes."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
        title=title,
        author=doctor_name,
    )

    story = []

    # Styles
    header_style = ParagraphStyle(name="Header", fontName="Helvetica-Bold", fontSize=16, spaceAfter=6)
    sub_style = ParagraphStyle(name="Sub", fontName="Helvetica", fontSize=10, textColor=colors.grey)
    section_style = ParagraphStyle(name="Section", fontName="Helvetica-Bold", fontSize=12, spaceBefore=12, spaceAfter=6)

    # Title + optional logo
    if logo_path:
        try:
            story.append(Image(logo_path, width=2.2 * cm, height=2.2 * cm))
        except Exception:
            # Logo errors should not break PDF generation
            pass
    story.append(Paragraph(title, header_style))
    story.append(Paragraph(f"{clinic_name} • {doctor_name}", sub_style))
    if patient_name:
        story.append(Paragraph(f"Patient: {patient_name}", sub_style))
    story.append(Spacer(1, 6))

    # Summary
    story.append(Paragraph("Summary & Results", section_style))
    story.append(_kv_table(summary_dict, section_style))

    # Plan
    story.append(Paragraph("Plan", section_style))
    plan_rows = [["Item", "Value"]] + [[k, str(v)] for k, v in plan_dict.items()]
    plan_tbl = Table(plan_rows, colWidths=[6 * cm, 11 * cm])
    plan_tbl.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "Helvetica"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(plan_tbl)

    # WhatsApp QR
    if whatsapp_url:
        story.append(Spacer(1, 12))
        story.append(Paragraph("Contact & Booking", section_style))
        try:
            qr_buf = _qr_image_bytes(whatsapp_url)
            story.append(Image(qr_buf, width=3 * cm, height=3 * cm))
        except Exception:
            pass
        story.append(Paragraph(whatsapp_text, sub_style))

    # Build
    doc.build(story)
    pdf = buf.getvalue()
    buf.close()
    return pdf
