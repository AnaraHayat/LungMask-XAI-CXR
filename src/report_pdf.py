"""PDF report for one prediction (uses reportlab)."""
from __future__ import annotations

import io
from datetime import datetime

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _img(arr, width_cm=7.5):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=width_cm * cm, height=width_cm * cm)


def build_report(file_name, model_label, classes, probs, pred, ms,
                 original, explanation_lines) -> bytes:
    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm)
    st = getSampleStyleSheet()
    s = []
    s.append(Paragraph("ExplainCXR - chest X-ray classification report", st["Title"]))
    s.append(Paragraph(f"File: {file_name} &nbsp;|&nbsp; Model: {model_label} &nbsp;|&nbsp; "
                       f"{datetime.now():%Y-%m-%d %H:%M}", st["Normal"]))
    s.append(Spacer(1, 0.4 * cm))
    s.append(Paragraph(f"<b>Prediction: {classes[pred]}</b> ({probs[pred] * 100:.0f}%)", st["Heading2"]))

    rows = [["Class", "Probability"]] + [[c, f"{p * 100:.1f}%"] for c, p in zip(classes, probs)]
    t = Table(rows, colWidths=[6 * cm, 4 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E7E6E6")),
                           ("GRID", (0, 0), (-1, -1), 0.5, colors.grey)]))
    s += [t, Spacer(1, 0.4 * cm)]

    s.append(_img(original, width_cm=8.0))
    s.append(Paragraph("Input X-ray (grayscale, 224 x 224)", st["Normal"]))
    s.append(Spacer(1, 0.4 * cm))

    s.append(Paragraph(f"Inference time: {ms:.0f} ms", st["Normal"]))
    s.append(Spacer(1, 0.3 * cm))
    s.append(Paragraph("What this result means", st["Heading3"]))
    for line in explanation_lines:
        s.append(Paragraph(line, st["Normal"]))
        s.append(Spacer(1, 0.15 * cm))
    s.append(Spacer(1, 0.3 * cm))
    s.append(Paragraph("<b>Research prototype. Not a medical diagnosis. "
                       "Always confirm with a doctor.</b>", st["Normal"]))
    doc.build(s)
    return out.getvalue()