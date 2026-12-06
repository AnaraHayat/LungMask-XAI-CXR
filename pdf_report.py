"""Build a PDF report for one ExplainCXR prediction."""

from __future__ import annotations

from io import BytesIO
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image as PILImage
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from xai_inference import CLASSES, Explanation

CLASS_COLORS = {
    "Normal": "#15803D",
    "Bacterial": "#B45309",
    "Viral": "#1D4ED8",
}

PREDICTION_LABELS = {
    "Normal": "Normal",
    "Bacterial": "Bacterial pneumonia",
    "Viral": "Viral pneumonia",
}


def _as_rgb_stream(array: np.ndarray) -> BytesIO:
    if array.dtype != np.uint8:
        array = np.uint8(np.clip(array, 0, 1) * 255)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    image = PILImage.fromarray(array).convert("RGB")
    stream = BytesIO()
    image.save(stream, format="PNG")
    stream.seek(0)
    return stream


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(HexColor("#64748B"))
    canvas.drawString(
        18 * mm,
        10 * mm,
        "ExplainCXR · Research prototype · Not a medical diagnosis",
    )
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf_report(
    explanation: Explanation,
    *,
    file_name: str,
    upload_time: str,
    model_label: str,
    model_note: str,
    inference_ms: float,
    result_text: str,
    confidence_text: str,
    heatmap_text: str,
    attention_text: str,
    uncertainty_text: str | None = None,
) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title="ExplainCXR result report",
        author="ExplainCXR",
    )

    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "ExplainCXRTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=26,
            textColor=HexColor("#0F766E"),
            spaceAfter=2,
        ),
        "subtitle": ParagraphStyle(
            "ExplainCXRSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=HexColor("#475569"),
            spaceAfter=10,
        ),
        "heading": ParagraphStyle(
            "ExplainCXRHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=HexColor("#0F172A"),
            spaceBefore=8,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "ExplainCXRBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=HexColor("#1E293B"),
            spaceAfter=4,
        ),
        "small": ParagraphStyle(
            "ExplainCXRSmall",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11,
            textColor=HexColor("#475569"),
        ),
        "prediction": ParagraphStyle(
            "ExplainCXRPrediction",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            textColor=HexColor(CLASS_COLORS[explanation.predicted_class]),
            spaceBefore=6,
            spaceAfter=4,
        ),
        "warning": ParagraphStyle(
            "ExplainCXRWarning",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=HexColor("#713F12"),
        ),
    }

    story = [
        Paragraph("ExplainCXR", styles["title"]),
        Paragraph(
            "Chest X-ray classification report · Normal / Bacterial / Viral",
            styles["subtitle"],
        ),
    ]

    meta_data = [
        ["File", escape(file_name)],
        ["Uploaded", escape(upload_time)],
        ["Model", escape(model_label)],
        ["Model note", escape(model_note)],
        ["Benchmark inference", f"{inference_ms:.2f} ms per image"],
    ]
    meta_table = Table(meta_data, colWidths=[34 * mm, 140 * mm])
    meta_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("TEXTCOLOR", (0, 0), (0, -1), HexColor("#334155")),
                ("TEXTCOLOR", (1, 0), (1, -1), HexColor("#0F172A")),
                ("BACKGROUND", (0, 0), (0, -1), HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#E2E8F0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(meta_table)

    story.append(
        Paragraph(
            f"Prediction: {escape(PREDICTION_LABELS[explanation.predicted_class])} "
            f"({explanation.confidence:.1%})",
            styles["prediction"],
        )
    )

    probability_data = [["Class", "Probability"]]
    for class_name in CLASSES:
        probability_data.append(
            [class_name, f"{explanation.probabilities[class_name] * 100:.1f}%"]
        )
    probability_table = Table(probability_data, colWidths=[72 * mm, 72 * mm])
    probability_style = [
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#E6F4F1")),
        ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#D7E3E0")),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for row_index, class_name in enumerate(CLASSES, start=1):
        probability_style.append(
            ("TEXTCOLOR", (0, row_index), (0, row_index), HexColor(CLASS_COLORS[class_name]))
        )
    probability_table.setStyle(TableStyle(probability_style))
    story.append(probability_table)
    story.append(Spacer(1, 5 * mm))

    image_width = 53 * mm
    image_height = 53 * mm
    image_table = Table(
        [
            [
                RLImage(_as_rgb_stream(explanation.original_rgb), width=image_width, height=image_height),
                RLImage(_as_rgb_stream(explanation.overlay), width=image_width, height=image_height),
                RLImage(_as_rgb_stream(explanation.mask), width=image_width, height=image_height),
            ],
            [
                Paragraph("Original", styles["small"]),
                Paragraph("Grad-CAM", styles["small"]),
                Paragraph("Pseudo-lung mask", styles["small"]),
            ],
        ],
        colWidths=[58 * mm, 58 * mm, 58 * mm],
    )
    image_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.append(image_table)

    story.append(Paragraph("What does this result mean?", styles["heading"]))
    story.append(Paragraph(escape(result_text), styles["body"]))
    story.append(Paragraph(f"<b>Confidence.</b> {escape(confidence_text)}", styles["body"]))
    story.append(Paragraph(f"<b>Heatmap.</b> {escape(heatmap_text)}", styles["body"]))
    story.append(
        Paragraph(
            f"<b>Inside-lung attention (E_in = {explanation.e_in:.3f}).</b> "
            f"{escape(attention_text)}",
            styles["body"],
        )
    )
    if uncertainty_text:
        story.append(
            Paragraph(f"<b>Uncertainty.</b> {escape(uncertainty_text)}", styles["body"])
        )

    story.append(Paragraph("About this model", styles["heading"]))
    story.append(
        Paragraph(
            "Trained on 5,216 chest X-rays from a public Kaggle dataset and evaluated on "
            "845 held-out images. The best models separate Normal from Pneumonia very well "
            "(binary accuracy above 0.98), but bacterial versus viral pneumonia is much harder.",
            styles["body"],
        )
    )

    warning = Table(
        [
            [
                Paragraph(
                    "<b>Research prototype. Not a medical diagnosis.</b> "
                    "Always confirm with a doctor.",
                    styles["warning"],
                )
            ]
        ],
        colWidths=[174 * mm],
    )
    warning.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), HexColor("#FEF3C7")),
                ("BOX", (0, 0), (-1, -1), 0.6, HexColor("#F59E0B")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(Spacer(1, 4 * mm))
    story.append(warning)

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    buffer.seek(0)
    return buffer.getvalue()
