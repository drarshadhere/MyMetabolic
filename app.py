# =============================
# File: app.py (Streamlit app)
# =============================

import io
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from generate_pdf import create_pdf_report

st.set_page_config(page_title="MyMetabolic AI — Clinics Northside™", layout="wide")

# -----------------
# Helper functions
# -----------------

def bmi(weight_kg: float, height_cm: float) -> float:
    if weight_kg and height_cm:
        return weight_kg / ((height_cm / 100) ** 2)
    return np.nan


def homa_ir(fg_mg_dl: float, fi_uIU_ml: float) -> float:
    if fg_mg_dl and fi_uIU_ml:
        return (fg_mg_dl * fi_uIU_ml) / 405.0
    return np.nan


def non_hdl(tc: float, hdl: float) -> float:
    if tc is not None and hdl is not None:
        return tc - hdl
    return np.nan


def fli(bmi_val, waist_cm, tg_mg_dl, ggt_u_l):
    """Fatty Liver Index (Bedogni 2006). Uses natural logs.
    Note: Formula expects TG in mg/dL and GGT in U/L; waist in cm.
    L = 0.953*ln(TG) + 0.139*BMI + 0.718*ln(GGT) + 0.053*waist - 15.745
    FLI = 100 * (e^L / (1 + e^L))
    """
    try:
        if any(pd.isna(x) for x in [bmi_val, waist_cm, tg_mg_dl, ggt_u_l]):
            return np.nan
        L = 0.953 * np.log(tg_mg_dl) + 0.139 * bmi_val + 0.718 * np.log(ggt_u_l) + 0.053 * waist_cm - 15.745
        return float(100 * (np.exp(L) / (1 + np.exp(L))))
    except Exception:
        return np.nan


def hsi(alt, ast, bmi_val, sex, has_diabetes: bool):
    # HSI = 8 * ALT/AST + BMI (+2 if female; +2 if diabetes)
    try:
        if any(pd.isna(x) for x in [alt, ast, bmi_val]):
            return np.nan
        ratio = alt / ast if ast else np.nan
        base = 8 * ratio + bmi_val
        base += 2 if (sex == "Female") else 0
        base += 2 if has_diabetes else 0
        return float(base)
    except Exception:
        return np.nan


def fib4(age, ast, alt, platelets_10e9_L):
    # FIB-4 = (Age * AST) / (Platelets [10^9/L] * sqrt(ALT))
    try:
        if any(pd.isna(x) for x in [age, ast, alt, platelets_10e9_L]) or alt <= 0 or platelets_10e9_L <= 0:
            return np.nan
        return float((age * ast) / (platelets_10e9_L * math.sqrt(alt)))
    except Exception:
        return np.nan


def tg_hdl_ratio(tg, hdl):
    try:
        if any(pd.isna(x) for x in [tg, hdl]) or hdl == 0:
            return np.nan
        return float(tg / hdl)
    except Exception:
        return np.nan


def apoB_tier(apob):
    if pd.isna(apob):
        return "N/A"
    if apob < 80:
        return "Desirable (<80)"
    elif apob < 110:
        return "Borderline (80–109)"
    else:
        return "High (≥110)"


def vitd_tier(vitd):
    if pd.isna(vitd):
        return "N/A"
    if vitd < 20:
        return "Deficient (<20 ng/mL)"
    elif vitd < 30:
        return "Insufficient (20–29)"
    else:
        return "Sufficient (≥30)"


def hscrp_tier(crp):
    if pd.isna(crp):
        return "N/A"
    if crp < 1:
        return "Low CV risk (<1)"
    elif crp <= 3:
        return "Intermediate (1–3)"
    else:
        return "High (>3)"


def uacr_flag(uacr):
    if pd.isna(uacr):
        return "N/A"
    if uacr < 30:
        return "Normal (<30 mg/g)"
    elif uacr < 300:
        return "Moderately increased (30–299)"
    else:
        return "Severely increased (≥300)"


def meets_met_syn(sex, waist_cm, tg, hdl, sbp, dbp, on_bp_meds, fg):
    criteria = 0
    # Waist
    if sex == "Male" and waist_cm and waist_cm > 102:
        criteria += 1
    if sex == "Female" and waist_cm and waist_cm > 88:
        criteria += 1
    # TG
    if tg and tg >= 150:
        criteria += 1
    # HDL
    if sex == "Male" and hdl and hdl < 40:
        criteria += 1
    if sex == "Female" and hdl and hdl < 50:
        criteria += 1
    # BP
    if (sbp and sbp >= 130) or (dbp and dbp >= 85) or on_bp_meds:
        criteria += 1
    # FG
    if fg and fg >= 100:
        criteria += 1
    return criteria, (criteria >= 3)


def findrisc_proxy(age, bmi_val, waist_cm, activity_days, fruits_veg_servings, on_bp_meds, prior_high_glucose, family_hx):
    """Simple transparent scoring inspired by FINDRISC (not a medical device).
    0–6 low, 7–11 mod, ≥12 high (example bands)."""
    score = 0
    # Age
    if age >= 55:
        score += 3
    elif age >= 45:
        score += 2
    elif age >= 35:
        score += 1

    # BMI
    if bmi_val >= 30:
        score += 3
    elif bmi_val >= 27:
        score += 2
    elif bmi_val >= 25:
        score += 1

    # Waist (sex-specific bands roughened for simplicity)
    if waist_cm >= 102:
        score += 3
    elif waist_cm >= 94:
        score += 2
    elif waist_cm >= 90:
        score += 1

    # Activity (>=4 days/week gets 0; else +2)
    if activity_days < 4:
        score += 2

    # Fruits/veg (<2 servings/day +1)
    if fruits_veg_servings < 2:
        score += 1

    # BP meds
    if on_bp_meds:
        score += 2

    # Prior high glucose
    if prior_high_glucose:
        score += 5

    # Family history of T2D
    if family_hx:
        score += 3

    band = "Low"
    if score >= 12:
        band = "High"
    elif score >= 7:
        band = "Moderate"

    return score, band


# -----------------
# UI
# -----------------

st.title("MyMetabolic AI — Doctor-Reviewed Reversal by Clinics Northside™")
st.caption("Evidence-aligned metabolic screening, risk flags, and a printable plan. Not a medical device.")

with st.sidebar:
    st.header("Branding & Output")
    logo_path = st.text_input("Logo path (optional)", value="")
    whatsapp_text = st.text_area(
        "WhatsApp footer text",
        value=(
            "Chat on WhatsApp to book an appointment for video consultation with "
            "Dr. Arshad Mohammed, MD for further management and personalized treatment for metabolic health."
        ),
        height=80,
    )
    whatsapp_url = st.text_input("WhatsApp link (e.g., https://wa.me/15551234567)", value="")
    pdf_btn_label = st.text_input("PDF Button Label", value="Download Doctor‑Reviewed PDF")

st.subheader("1) Intake — Demographics, Vitals, Lifestyle")
col1, col2, col3, col4 = st.columns(4)
with col1:
    age = st.number_input("Age (years)", min_value=10, max_value=100, value=40)
    sex = st.selectbox("Sex", ["Male", "Female"], index=0)
with col2:
    height_cm = st.number_input("Height (cm)", min_value=100.0, max_value=220.0, value=170.0)
    weight_kg = st.number_input("Weight (kg)", min_value=30.0, max_value=250.0, value=80.0)
with col3:
    waist_cm = st.number_input("Waist (cm)", min_value=50.0, max_value=200.0, value=95.0)
    sbp = st.number_input("Systolic BP (mm Hg)", min_value=70, max_value=250, value=130)
with col4:
    dbp = st.number_input("Diastolic BP (mm Hg)", min_value=40, max_value=150, value=85)
    on_bp_meds = st.checkbox("On BP meds", value=False)

st.markdown("**Lifestyle & History (for risk scoring)**")
colL1, colL2, colL3, colL4 = st.columns(4)
with colL1:
    activity_days = st.number_input("Active days/week (≥30 min)", 0, 7, 2)
with colL2:
    fruits_veg = st.number_input("Fruit/veg servings/day", 0, 10, 1)
with colL3:
    prior_high_glucose = st.checkbox("Prior high glucose (dx/test)")
with colL4:
    family_hx_t2d = st.checkbox("Family history of T2D")

st.subheader("2) Labs — Enter what you have (leave others blank)")
colA, colB, colC, colD = st.columns(4)
with colA:
    fg = st.number_input("Fasting glucose (mg/dL)", min_value=0.0, max_value=500.0, value=100.0)
    fi = st.number_input("Fasting insulin (µU/mL)", min_value=0.0, max_value=200.0, value=10.0)
    hba1c = st.number_input("HbA1c (%)", min_value=0.0, max_value=20.0, value=5.8)
    uacr = st.number_input("Urine ACR (mg/g)", min_value=0.0, max_value=5000.0, value=10.0)
with colB:
    tc = st.number_input("Total Cholesterol (mg/dL)", 0.0, 500.0, 180.0)
    ldl = st.number_input("LDL (mg/dL)", 0.0, 500.0, 110.0)
    hdl = st.number_input("HDL (mg/dL)", 0.0, 150.0, 42.0)
    tg = st.number_input("Triglycerides (mg/dL)", 0.0, 2000.0, 180.0)
with colC:
    alt = st.number_input("ALT (U/L)", 0.0, 1000.0, 28.0)
    ast = st.number_input("AST (U/L)", 0.0, 1000.0, 26.0)
    ggt = st.number_input("GGT (U/L)", 0.0, 1000.0, 35.0)
    platelets = st.number_input("Platelets (10^9/L)", 0.0, 2000.0, 250.0)
with colD:
    apob = st.number_input("ApoB (mg/dL)", 0.0, 300.0, 0.0, help="Leave 0 if not available")
    vitd = st.number_input("Vitamin D 25‑OH (ng/mL)", 0.0, 200.0, 24.0)
    b12 = st.number_input("Vitamin B12 (pg/mL)", 0.0, 5000.0, 500.0)
    albumin = st.number_input("Albumin (g/dL)", 0.0, 10.0, 4.2)
    hscrp = st.number_input("hs‑CRP (mg/L)", 0.0, 100.0, 1.5)

# Optional renal baseline
colR1, colR2 = st.columns(2)
with colR1:
    creat = st.number_input("Creatinine (mg/dL)", 0.0, 10.0, 0.9)
with colR2:
    egfr = st.number_input("eGFR (mL/min/1.73m²)", 0.0, 200.0, 95.0)

# -----------------
# Calculations
# -----------------

bmi_val = bmi(weight_kg, height_cm)
homa = homa_ir(fg, fi)
nhdl = non_hdl(tc, hdl)
fli_val = fli(bmi_val, waist_cm, tg, ggt)
hsi_val = hsi(alt, ast, bmi_val, sex, prior_high_glucose or (hba1c >= 6.5 if hba1c else False))
fib4_val = fib4(age, ast, alt, platelets)
met_syn_count, met_syn_yes = meets_met_syn(sex, waist_cm, tg, hdl, sbp, dbp, on_bp_meds, fg)
findrisc_score, findrisc_band = findrisc_proxy(age, bmi_val, waist_cm, activity_days, fruits_veg, on_bp_meds, prior_high_glucose, family_hx_t2d)
ratio_tg_hdl = tg_hdl_ratio(tg, hdl)

apob_str = apoB_tier(apob if apob != 0 else np.nan)
vitd_str = vitd_tier(vitd)
crp_str = hscrp_tier(hscrp)
uacr_str = uacr_flag(uacr)

# Phenotype tagging
phenotypes = []
if not pd.isna(homa) and homa >= 2.5:
    phenotypes.append("Insulin‑resistance dominant")
if (sex == "Male" and ratio_tg_hdl and ratio_tg_hdl > 3) or (sex == "Female" and ratio_tg_hdl and ratio_tg_hdl > 2.5):
    if "Insulin‑resistance dominant" not in phenotypes:
        phenotypes.append("Insulin‑resistance dominant")
if bmi_val and (bmi_val >= 27 or (sex == "Male" and waist_cm > 102) or (sex == "Female" and waist_cm > 88)):
    phenotypes.append("Adiposity dominant")
if (tg and tg >= 150) or (hdl and ((sex == "Male" and hdl < 40) or (sex == "Female" and hdl < 50))) or (apob and apob >= 110) or (nhdl and nhdl >= 130):
    phenotypes.append("Atherogenic dyslipidemia")
if (not pd.isna(fli_val) and fli_val >= 60) or (not pd.isna(hsi_val) and hsi_val > 36):
    phenotypes.append("NAFLD‑risk phenotype")

if not phenotypes:
    phenotypes = ["Balanced/low‑risk phenotype"]

# -----------------
# Results dashboard
# -----------------

st.subheader("3) Instant Results & Risk Flags")
colX1, colX2, colX3 = st.columns(3)
with colX1:
    st.metric("BMI", f"{bmi_val:.1f}")
    st.metric("HOMA‑IR", f"{homa:.2f}" if not pd.isna(homa) else "N/A")
    st.metric("TG/HDL ratio", f"{ratio_tg_hdl:.2f}" if not pd.isna(ratio_tg_hdl) else "N/A")
with colX2:
    st.metric("Metabolic Syndrome criteria", f"{met_syn_count} / 5")
    st.metric("10‑yr T2D risk (proxy)", f"{findrisc_score} pts • {findrisc_band}")
    st.metric("ApoB tier", apob_str)
with colX3:
    st.metric("FLI (steatosis)", f"{fli_val:.0f}" if not pd.isna(fli_val) else "N/A")
    st.metric("HSI (NAFLD)", f"{hsi_val:.1f}" if not pd.isna(hsi_val) else "N/A")
    st.metric("FIB‑4 (fibrosis)", f"{fib4_val:.2f}" if not pd.isna(fib4_val) else "N/A")

st.markdown(
    f"**UACR:** {uacr_str}  •  **Vitamin D:** {vitd_str}  •  **hs‑CRP:** {crp_str}  •  **non‑HDL‑C:** {nhdl:.0f} mg/dL"
)

st.markdown("**Phenotype tags:** " + ", ".join(phenotypes))

# -----------------
# Plan generation (lightweight, editable text)
# -----------------

st.subheader("4) Plan — Nutrition, Training, Follow‑ups (editable)")
calorie_goal = st.number_input("Daily calories (target)", 1000, 4000, 1800)
protein_min = st.number_input("Protein minimum (g/day)", 40, 250, int(round(1.4 * weight_kg)))
fiber_goal = st.number_input("Fiber target (g/day)", 10, 70, 35)
carb_style = st.selectbox("Carb range", ["Moderate (35–45% kcal)", "Lower‑carb (20–30% kcal)", "Personalized"])

training_text = st.text_area(
    "Training template",
    value=(
        "• Resistance training 2–3×/wk (full‑body; progressive overload)\n"
        "• Zone‑2 cardio 2–3×/wk (30–45 min)\n"
        "• Steps ≥7–10k/day; breaks from prolonged sitting\n"
        "• Progression: +1 set/week or +5% load every 2 weeks if RPE ≤7\n"
    ),
    height=110,
)

follow_weeks = st.number_input("Follow‑up in (weeks)", 1, 24, 8)
next_follow = date.today() + timedelta(weeks=int(follow_weeks))

plan_notes = st.text_area(
    "Additional notes (optional)",
    value=(
        "Recheck labs: fasting glucose/insulin (HOMA‑IR), lipid panel, ALT/AST/GGT, UACR, weight & waist.\n"
        "Medication flags (not Rx): consider metformin if HOMA‑IR high; consider GLP‑1/SGLT2 based on BMI, A1c, and eGFR."
    ),
    height=110,
)

# -----------------
# PDF generation
# -----------------

st.subheader("5) Generate Doctor‑Reviewed PDF")

summary_data = {
    "Demographics": {
        "Age": age,
        "Sex": sex,
        "Height (cm)": height_cm,
        "Weight (kg)": weight_kg,
        "Waist (cm)": waist_cm,
        "BP (mm Hg)": f"{sbp}/{dbp}",
        "On BP meds": on_bp_meds,
    },
    "Biometrics": {
        "BMI": round(bmi_val, 1) if not pd.isna(bmi_val) else "N/A",
    },
    "Glycemia": {
        "Fasting glucose (mg/dL)": fg or "N/A",
        "Fasting insulin (µU/mL)": fi or "N/A",
        "HOMA‑IR": round(homa, 2) if not pd.isna(homa) else "N/A",
        "HbA1c (%)": hba1c or "N/A",
    },
    "Lipids": {
        "TC": tc or "N/A",
        "LDL": ldl or "N/A",
        "HDL": hdl or "N/A",
        "Triglycerides": tg or "N/A",
        "non‑HDL": round(nhdl, 0) if not pd.isna(nhdl) else "N/A",
        "ApoB": apob if apob != 0 else "N/A",
        "ApoB tier": apob_str,
    },
    "Liver/Renal": {
        "ALT": alt or "N/A",
        "AST": ast or "N/A",
        "GGT": ggt or "N/A",
        "FLI": round(fli_val) if not pd.isna(fli_val) else "N/A",
        "HSI": round(hsi_val, 1) if not pd.isna(hsi_val) else "N/A",
        "FIB‑4": round(fib4_val, 2) if not pd.isna(fib4_val) else "N/A",
        "Albumin (g/dL)": albumin or "N/A",
        "Creatinine (mg/dL)": creat or "N/A",
        "eGFR (mL/min/1.73m²)": egfr or "N/A",
        "UACR (mg/g)": uacr or "N/A",
        "UACR flag": uacr_str,
    },
    "Inflammation & Vitamins": {
        "hs‑CRP (mg/L)": hscrp or "N/A",
        "hs‑CRP tier": crp_str,
        "Vitamin D (ng/mL)": vitd or "N/A",
        "Vitamin D status": vitd_str,
        "Vitamin B12 (pg/mL)": b12 or "N/A",
    },
    "Scores": {
        "Metabolic Syndrome": f"{met_syn_count}/5 — {'Yes' if met_syn_yes else 'No'}",
        "T2D 10‑yr risk (proxy)": f"{findrisc_score} pts • {findrisc_band}",
        "Phenotype": ", ".join(phenotypes),
        "TG/HDL ratio": round(ratio_tg_hdl, 2) if not pd.isna(ratio_tg_hdl) else "N/A",
    },
}

plan_section = {
    "Calories": calorie_goal,
    "Protein (g/day)": protein_min,
    "Fiber (g/day)": fiber_goal,
    "Carb style": carb_style,
    "Training": training_text,
    "Follow‑up date": next_follow.strftime("%Y-%m-%d"),
    "Notes": plan_notes,
}

if st.button("Preview Summary Table"):
    st.json(summary_data)

# Generate PDF
pdf_bytes = None
if st.button("Build PDF"):
    pdf_bytes = create_pdf_report(
        patient_name="",
        clinic_name="Clinics Northside",
        doctor_name="Dr. Arshad Mohammed, MD",
        logo_path=logo_path if logo_path else None,
        whatsapp_text=whatsapp_text,
        whatsapp_url=whatsapp_url,
        summary_dict=summary_data,
        plan_dict=plan_section,
        title="MyMetabolic AI — Doctor‑Reviewed Reversal",
    )

if pdf_bytes:
    st.download_button(
        label=pdf_btn_label,
        data=pdf_bytes,
        file_name="MyMetabolicAI_Report.pdf",
        mime="application/pdf",
    )

st.divider()
st.caption(
    "Optional paywall (Razorpay) and Supabase save/load hooks are stubbed in generate_pdf.py and marked TODO."
)


# ==================================
# File: generate_pdf.py (Report PDF)
# ==================================

from io import BytesIO
from typing import Dict, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, Image

import qrcode
from PIL import Image as PILImage


def _qr_image_bytes(url: str) -> BytesIO:
    buf = BytesIO()
    img = qrcode.make(url)
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _kv_table(data: Dict[str, Dict], style_title: ParagraphStyle) -> Table:
    rows = []
    for section, contents in data.items():
        rows.append([Paragraph(f"<b>{section}</b>", style_title), ""])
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
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)

    story = []

    # Header
    header_style = ParagraphStyle(name="Header", fontName="Helvetica-Bold", fontSize=16, spaceAfter=6)
    sub_style = ParagraphStyle(name="Sub", fontName="Helvetica", fontSize=10, textColor=colors.grey)
    section_style = ParagraphStyle(name="Section", fontName="Helvetica-Bold", fontSize=12, spaceBefore=12, spaceAfter=6)

    # Title row with optional logo
    if logo_path:
        try:
            story.append(Image(logo_path, width=2.2 * cm, height=2.2 * cm))
        except Exception:
            pass
    story.append(Paragraph(title, header_style))
    story.append(Paragraph(f"{clinic_name} • {doctor_name}", sub_style))
    if patient_name:
        story.append(Paragraph(f"Patient: {patient_name}", sub_style))
    story.append(Spacer(1, 6))

    # Summary table
    story.append(Paragraph("Summary & Results", section_style))
    story.append(_kv_table(summary_dict, section_style))

    # Plan table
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

    doc.build(story)
    pdf = buf.getvalue()
    buf.close()
    return pdf


# ==========================
# File: requirements.txt
# ==========================
# streamlit
# reportlab
# qrcode
# pillow
# numpy
# pandas


# ==========================
# TODO: Razorpay & Supabase
# ==========================
# • Razorpay: add a Streamlit on_click handler to open checkout (frontend) and verify payment (webhook/backend).
# • Supabase: add save/load of assessments (demographics, labs, computed scores) and PDF blobs.
#   Create a table schema like: assessments(id, created_at, payload JSONB, pdf BYTEA).
