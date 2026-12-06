"""ExplainCXR — Streamlit app for explainable chest X-ray classification.

Run:
    streamlit run app_xai.py

The app loads trained checkpoints from the ``models/`` directory, predicts
Normal / Bacterial / Viral, and shows a Grad-CAM overlay, a pseudo-lung mask,
inside-lung attention, plain-language explanations, and a PDF report.
"""

from __future__ import annotations

import html
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from pdf_report import build_pdf_report
from xai_inference import CLASSES, XAIExplainer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODELS_DIR = Path(__file__).resolve().parent / "models"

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

RESULT_TEXT = {
    "Normal": "The model did not find signs of pneumonia in this image.",
    "Bacterial": "The model thinks this X-ray looks most like bacterial pneumonia.",
    "Viral": (
        "The model thinks this X-ray looks most like viral pneumonia. Viral is "
        "the hardest class for this model, so be extra careful with this result."
    ),
}

HEATMAP_TEXT = (
    "Red and yellow areas show the parts of the image that influenced the "
    "prediction most. The brighter the color, the stronger the influence."
)

ATTENTION_TEXT = (
    "The share of the heatmap that falls inside the lungs (0 to 1). A low value "
    "may mean the model is looking outside the lungs. This is exploratory and "
    "uses an automatic lung mask, not an expert one."
)

MODEL_SPECS = {
    "convnextv2_tiny": {
        "label": "ConvNeXtV2-Tiny (Recommended)",
        "note": "Best overall accuracy",
        "metrics": "Macro-F1 0.831 · accuracy 0.834 · macro-AUC 0.932",
        "architecture": "convnextv2_tiny",
        "inference_ms": 5.72,
        "tokens": ("convnextv2", "convnext"),
    },
    "maxvit_tiny_tf_224": {
        "label": "MaxViT-Tiny (almost the same accuracy)",
        "note": "Almost the same accuracy as ConvNeXtV2",
        "metrics": "Macro-F1 0.831 · accuracy 0.828 · macro-AUC 0.926",
        "architecture": "maxvit_tiny_tf_224",
        "inference_ms": 7.96,
        "tokens": ("maxvit",),
    },
    "deit3_small_patch16_224": {
        "label": "DeiT III-Small",
        "note": "Transformer model with strong AUC",
        "metrics": "Macro-F1 0.821 · accuracy 0.817 · macro-AUC 0.928",
        "architecture": "deit3_small_patch16_224",
        "inference_ms": 3.78,
        "tokens": ("deit3", "deit"),
    },
    "mobilenetv4_conv_small": {
        "label": "MobileNetV4-Conv-Small (fastest, least accurate)",
        "note": "Fastest, but less accurate",
        "metrics": "Macro-F1 0.775 · accuracy 0.789 · macro-AUC 0.897",
        "architecture": "mobilenetv4_conv_small",
        "inference_ms": 0.43,
        "tokens": ("mobilenetv4",),
    },
}

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_MB = 25
MIN_IMAGE_SIDE = 128


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="ExplainCXR",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="st-"], [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp {
        background: #F4F7F7;
        color: #0F172A;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 1.1rem;
        padding-bottom: 3rem;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding: 0.4rem 0 1.6rem 0;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        color: #0F172A;
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -0.03em;
    }

    .logo {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 44px;
        height: 44px;
        border-radius: 14px;
        background: #0F766E;
        color: #FFFFFF;
        font-size: 0.95rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        box-shadow: 0 8px 20px rgba(15, 118, 110, 0.18);
    }

    .nav-links {
        display: flex;
        align-items: center;
        gap: 1.5rem;
        font-size: 0.94rem;
        font-weight: 600;
    }

    .nav-links a {
        color: #0F766E;
        text-decoration: none;
    }

    .nav-links a:hover {
        text-decoration: underline;
    }

    .page-title {
        font-size: 2rem;
        line-height: 1.1;
        font-weight: 800;
        letter-spacing: -0.04em;
        color: #0F172A;
        margin: 0;
    }

    .file-name {
        font-size: 0.98rem;
        font-weight: 700;
        color: #0F172A;
        overflow-wrap: anywhere;
    }

    .file-meta {
        font-size: 0.82rem;
        color: #64748B;
        margin-top: 0.15rem;
    }

    .hero-title {
        font-size: 2.2rem;
        line-height: 1.12;
        font-weight: 800;
        letter-spacing: -0.045em;
        color: #0F172A;
        margin-bottom: 0.35rem;
    }

    .hero-copy {
        font-size: 1rem;
        line-height: 1.6;
        color: #475569;
        max-width: 720px;
        margin-bottom: 1.2rem;
    }

    div[class*="st-key-card"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 20px !important;
        padding: 1.2rem 1.25rem;
        box-shadow: 0 10px 30px rgba(15, 118, 110, 0.06);
    }

    div[class*="st-key-card"] > div {
        gap: 0.35rem;
    }

    .prediction-value {
        font-size: 2.05rem;
        line-height: 1.12;
        font-weight: 800;
        letter-spacing: -0.045em;
        margin: 0.3rem 0 0.15rem 0;
    }

    .prediction-sub {
        color: #64748B;
        font-size: 0.86rem;
        font-weight: 500;
        margin-bottom: 0.9rem;
    }

    .prob-row {
        margin: 0.7rem 0;
    }

    .prob-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 0.9rem;
        font-weight: 700;
        margin-bottom: 0.28rem;
    }

    .prob-track {
        height: 0.68rem;
        background: #E8EFEE;
        border-radius: 999px;
        overflow: hidden;
    }

    .prob-fill {
        height: 100%;
        border-radius: 999px;
    }

    .attention-value {
        font-size: 2rem;
        line-height: 1.1;
        font-weight: 800;
        color: #0F766E;
        letter-spacing: -0.04em;
    }

    .attention-track {
        height: 0.7rem;
        background: #E8EFEE;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.45rem 0 0.25rem 0;
    }

    .attention-fill {
        height: 100%;
        border-radius: 999px;
        background: #0F766E;
    }

    .warning-box {
        background: #FEF3C7;
        border: 1px solid #F59E0B;
        border-radius: 14px;
        padding: 0.9rem 1rem;
        color: #713F12;
        font-size: 0.92rem;
        line-height: 1.45;
        font-weight: 600;
        margin-top: 0.8rem;
    }

    .small-note {
        color: #64748B;
        font-size: 0.82rem;
        line-height: 1.5;
    }

    .section-anchor {
        scroll-margin-top: 1.2rem;
    }

    div[data-testid="stButton"] button,
    div[data-testid="stDownloadButton"] button {
        min-height: 44px;
        border-radius: 12px;
        font-weight: 700;
        font-family: 'Inter', sans-serif;
    }

    div[data-testid="stButton"] button[kind="primary"],
    div[data-testid="stDownloadButton"] button[kind="primary"] {
        background: #0F766E;
        border-color: #0F766E;
        color: #FFFFFF;
    }

    div[data-testid="stButton"] button:not([kind="primary"]),
    div[data-testid="stDownloadButton"] button:not([kind="primary"]) {
        background: #FFFFFF;
        border: 1px solid #0F766E;
        color: #0F766E;
    }

    div[data-testid="stFileUploader"] button {
        min-height: 44px;
        border-radius: 12px;
        font-weight: 700;
        font-family: 'Inter', sans-serif;
    }

    div[data-testid="stButtonGroup"] div[role="radiogroup"] {
        gap: 0.25rem;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.1rem;
    }

    div[data-testid="stButtonGroup"] button[data-variant="segmented_control"] {
        min-height: 44px;
        border: 0 !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        background: transparent !important;
        color: #64748B !important;
        font-weight: 600;
    }

    div[data-testid="stButtonGroup"] button[data-variant="segmented_control"][data-selected="true"] {
        background: transparent !important;
        border-bottom: 3px solid #0F766E !important;
        color: #0F766E !important;
    }

    div[data-testid="stFileUploaderDropzone"] {
        background: #F8FAFA;
        border: 1.5px dashed #0F766E;
        border-radius: 16px;
    }

    @media (max-width: 760px) {
        .topbar {
            align-items: flex-start;
            flex-direction: column;
        }
        .nav-links {
            gap: 1rem;
        }
        .page-title {
            font-size: 1.7rem;
        }
        .prediction-value {
            font-size: 1.65rem;
        }
        .hero-title {
            font-size: 1.8rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def render_topbar() -> None:
    st.markdown(
        """
        <div class="topbar">
            <div class="brand">
                <span class="logo">EC</span>
                <span>ExplainCXR</span>
            </div>
            <div class="nav-links">
                <a href="#how-it-works">How it works</a>
                <a href="#about-the-model">About the model</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(key: str):
    """A white rounded card with a stable CSS key."""
    return st.container(border=True, key=f"card_{key}")


def render_warning_box() -> None:
    st.markdown(
        '<div class="warning-box">'
        "Research prototype. Not a medical diagnosis. "
        "Always confirm with a doctor."
        "</div>",
        unsafe_allow_html=True,
    )


def find_available_models() -> dict[str, Path]:
    """Return the models that actually exist in the models/ folder."""
    if not MODELS_DIR.is_dir():
        return {}

    checkpoints = [
        path
        for path in MODELS_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".pt", ".pth", ".ckpt"}
    ]

    available: dict[str, Path] = {}
    for model_key, spec in MODEL_SPECS.items():
        matches = [
            path
            for path in checkpoints
            if any(token in path.name.lower() for token in spec["tokens"])
        ]
        if not matches:
            continue
        matches.sort(
            key=lambda path: (
                0 if "best" in path.name.lower() else 1,
                -path.stat().st_mtime,
                path.name.lower(),
            )
        )
        available[model_key] = matches[0]
    return available


def percentages_that_sum_to_100(probabilities: dict[str, float]) -> dict[str, float]:
    raw = {name: max(0.0, value) * 100.0 for name, value in probabilities.items()}
    floors = {name: float(np.floor(value)) for name, value in raw.items()}
    remainder = int(round(100 - sum(floors.values())))
    order = sorted(raw, key=lambda name: raw[name] - floors[name], reverse=True)
    for name in order[:remainder]:
        floors[name] += 1.0
    return floors


@st.cache_resource(show_spinner="Loading model...")
def load_explainer(
    checkpoint_path: str,
    architecture: str,
    checkpoint_mtime: float,
) -> XAIExplainer:
    # checkpoint_mtime is part of the cache key so a replaced checkpoint reloads.
    return XAIExplainer(
        checkpoint_path=checkpoint_path,
        architecture=architecture,
        device="auto",
        img_size=224,
        use_clahe=False,
    )


@st.cache_data(show_spinner=False)
def run_explanation(
    image_bytes: bytes,
    checkpoint_path: str,
    architecture: str,
    checkpoint_mtime: float,
):
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    explainer = load_explainer(checkpoint_path, architecture, checkpoint_mtime)
    start = time.perf_counter()
    explanation = explainer.explain(image)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return explanation, elapsed_ms


def result_texts(
    predicted_class: str,
    confidence: float,
    probabilities: dict[str, float],
) -> tuple[str, str, str, str | None]:
    confidence_text = (
        f"{confidence * 100:.0f}% is the model's score for this class. "
        "It is not a guarantee that the result is correct."
    )
    ordered = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    top_class, top_probability = ordered[0]
    second_class, second_probability = ordered[1]
    uncertainty = None
    if (top_probability - second_probability) * 100.0 < 15.0:
        uncertainty = (
            f"The model is unsure between these two classes: "
            f"{top_class} and {second_class}."
        )
    return (
        RESULT_TEXT[predicted_class],
        confidence_text,
        HEATMAP_TEXT,
        uncertainty,
    )


def probability_bars(probabilities: dict[str, float]) -> str:
    percentages = percentages_that_sum_to_100(probabilities)
    rows = []
    for class_name in CLASSES:
        color = CLASS_COLORS[class_name]
        percent = percentages[class_name]
        rows.append(
            f"""
            <div class="prob-row">
                <div class="prob-head">
                    <span style="color: {color};">{class_name}</span>
                    <span style="color: #0F172A;">{percent:.1f}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill" style="width: {percent:.1f}%; background: {color};"></div>
                </div>
            </div>
            """
        )
    return "".join(rows)


def render_info_sections() -> None:
    st.markdown('<div id="how-it-works" class="section-anchor"></div>', unsafe_allow_html=True)
    with card("how_it_works"):
        st.markdown("### How it works")
        st.markdown(
            "1. **Upload** a frontal chest X-ray. The image is converted to grayscale, "
            "resized to 224 × 224, and normalized the same way as the training data.\n"
            "2. **Predict** with the selected model. The app returns Normal, Bacterial, "
            "or Viral pneumonia and the class probabilities.\n"
            "3. **Explain** the prediction with Grad-CAM. The heatmap shows which image "
            "regions influenced the model most, and the automatic lung mask shows how "
            "much of that attention falls inside the lungs."
        )

    st.markdown('<div id="about-the-model" class="section-anchor"></div>', unsafe_allow_html=True)
    with card("about_model"):
        st.markdown("### About this model")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Training images", "5,216")
        col_b.metric("Held-out test images", "845")
        col_c.metric("Best binary accuracy", "> 0.98")
        st.markdown(
            "The models were trained on 5,216 chest X-rays from a public Kaggle dataset "
            "and evaluated on 845 held-out images. The best models separate Normal from "
            "Pneumonia very well (binary accuracy above 0.98), but bacterial versus viral "
            "pneumonia is much harder. The heatmap and lung mask are explanatory aids, "
            "not evidence of clinical validity."
        )


def validate_upload(uploaded) -> tuple[Image.Image | None, str | None]:
    if uploaded is None:
        return None, None

    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return (
            None,
            "That file type is not supported. Please upload a PNG, JPG, BMP, or TIFF image.",
        )

    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
        return None, f"The file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller image."

    try:
        image = Image.open(BytesIO(uploaded.getvalue()))
        image.load()
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return (
            None,
            "That file could not be read as an image. Please upload a valid chest X-ray image.",
        )

    if min(image.size) < MIN_IMAGE_SIDE:
        return (
            None,
            f"The image is too small ({image.size[0]} × {image.size[1]} px). "
            f"Please upload an image at least {MIN_IMAGE_SIDE} × {MIN_IMAGE_SIDE} px.",
        )

    return image, None


def reset_to_upload() -> None:
    st.session_state["reset_explaincxr"] = True
    st.rerun()


# Reset before any widgets are created so the uploader is cleared cleanly.
if st.session_state.pop("reset_explaincxr", False):
    for key in ("image_bytes", "image_name", "upload_time", "uploader"):
        st.session_state.pop(key, None)
    st.rerun()


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def render_upload_page() -> None:
    render_topbar()

    st.markdown('<div class="hero-title">Upload a chest X-ray</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">ExplainCXR predicts Normal, Bacterial pneumonia, or '
        "Viral pneumonia and shows which parts of the X-ray influenced the result. "
        "This is a research prototype, not a medical diagnosis.</div>",
        unsafe_allow_html=True,
    )

    with card("upload"):
        uploaded = st.file_uploader(
            "Choose a chest X-ray image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            key="uploader",
            help=f"PNG, JPG, BMP, or TIFF. Maximum {MAX_UPLOAD_MB} MB. "
            f"Minimum {MIN_IMAGE_SIDE} × {MIN_IMAGE_SIDE} px.",
        )
        st.caption(
            f"Accepted formats: PNG, JPG, BMP, TIFF · up to {MAX_UPLOAD_MB} MB · "
            f"minimum {MIN_IMAGE_SIDE} × {MIN_IMAGE_SIDE} px."
        )

        if uploaded is not None:
            image, error = validate_upload(uploaded)
            if error:
                st.error(error)
            elif image is not None:
                st.session_state["image_bytes"] = uploaded.getvalue()
                st.session_state["image_name"] = uploaded.name
                st.session_state["upload_time"] = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                st.rerun()

    render_warning_box()
    render_info_sections()


def render_result_page() -> None:
    image_bytes = st.session_state["image_bytes"]
    file_name = st.session_state["image_name"]
    upload_time = st.session_state["upload_time"]

    render_topbar()

    title_col, file_col, action_col = st.columns(
        [2.0, 2.2, 1.35],
        gap="large",
        vertical_alignment="center",
    )
    with title_col:
        st.markdown('<div class="page-title">Result</div>', unsafe_allow_html=True)
    with file_col:
        st.markdown(
            f'<div class="file-name">{html.escape(file_name)}</div>'
            f'<div class="file-meta">Uploaded {html.escape(upload_time)}</div>',
            unsafe_allow_html=True,
        )
    with action_col:
        if st.button("Upload another image", width="stretch"):
            reset_to_upload()

    available_models = find_available_models()
    if not available_models:
        st.error(
            "No model checkpoints found in `models/`. Add at least one trained `.pt` "
            "file, for example `models/best_convnextv2_tiny.pt`, then reload the app."
        )
        render_warning_box()
        render_info_sections()
        return

    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    left_col, right_col = st.columns([1.06, 0.94], gap="large")

    # The right column is built first because it selects the model and runs the
    # explanation, which the left image panel then displays.
    with right_col:
        model_key = st.selectbox(
            "Model",
            options=list(available_models.keys()),
            format_func=lambda key: MODEL_SPECS[key]["label"],
            index=0,
        )
        spec = MODEL_SPECS[model_key]
        checkpoint_path = available_models[model_key]

        st.caption(f"{spec['note']} · {spec['metrics']}")

        try:
            explanation, measured_ms = run_explanation(
                image_bytes,
                str(checkpoint_path),
                spec["architecture"],
                checkpoint_path.stat().st_mtime,
            )
        except Exception as exc:
            st.error(f"Could not run the selected model: {exc}")
            render_warning_box()
            render_info_sections()
            return

        class_color = CLASS_COLORS[explanation.predicted_class]
        percentages = percentages_that_sum_to_100(explanation.probabilities)
        result_text, confidence_text, heatmap_text, uncertainty_text = result_texts(
            explanation.predicted_class,
            explanation.confidence,
            explanation.probabilities,
        )

        with card("prediction"):
            st.markdown("#### Prediction")
            st.markdown(
                f'<div class="prediction-value" style="color: {class_color};">'
                f"{PREDICTION_LABELS[explanation.predicted_class]}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="prediction-sub">'
                f"{explanation.confidence:.1%} confidence</div>",
                unsafe_allow_html=True,
            )
            st.markdown(probability_bars(explanation.probabilities), unsafe_allow_html=True)
            st.caption(
                f"Benchmark inference time: {spec['inference_ms']:.2f} ms/image "
                f"(first analysis of this image: {measured_ms:.1f} ms)"
            )

        with card("attention"):
            st.markdown("#### Inside-lung attention")
            st.markdown(
                f'<div class="attention-value">{explanation.e_in:.2f}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="attention-track">'
                f'<div class="attention-fill" style="width: {explanation.e_in * 100:.0f}%;"></div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.caption(
                "Share of the Grad-CAM heatmap that falls inside the automatic pseudo-lung "
                "mask. A low value may mean the model is looking outside the lungs. "
                "Exploratory only."
            )

        with card("explanation"):
            st.markdown("#### What does this result mean?")
            st.markdown(result_text)
            st.markdown(f"**Confidence.** {confidence_text}")
            st.markdown(f"**Heatmap.** {heatmap_text}")
            st.markdown(f"**Inside-lung attention.** {ATTENTION_TEXT}")
            if uncertainty_text:
                st.info(uncertainty_text)

        safe_stem = "".join(
            char if char.isalnum() or char in {"-", "_"} else "_"
            for char in Path(file_name).stem
        )[:60] or "xray"
        pdf_bytes = build_pdf_report(
            explanation,
            file_name=file_name,
            upload_time=upload_time,
            model_label=spec["label"],
            model_note=spec["note"],
            inference_ms=spec["inference_ms"],
            result_text=result_text,
            confidence_text=confidence_text,
            heatmap_text=heatmap_text,
            attention_text=ATTENTION_TEXT,
            uncertainty_text=uncertainty_text,
        )
        st.download_button(
            "Download report (PDF)",
            data=pdf_bytes,
            file_name=f"ExplainCXR_{safe_stem}.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )

        render_warning_box()

    with left_col:
        with card("image_view"):
            view = st.segmented_control(
                "Image view",
                options=["Original", "Grad-CAM", "Lung mask"],
                default="Grad-CAM",
                label_visibility="collapsed",
                width="stretch",
            )
            view = view or "Grad-CAM"

            if view == "Original":
                st.image(
                    image,
                    caption="Original chest X-ray",
                    width="stretch",
                )
            elif view == "Grad-CAM":
                st.image(
                    explanation.overlay,
                    caption=f"Grad-CAM for {PREDICTION_LABELS[explanation.predicted_class]}",
                    width="stretch",
                )
                st.caption(
                    "Red and yellow areas show the regions that most influenced the prediction."
                )
            else:
                st.image(
                    np.uint8(np.clip(explanation.mask, 0, 1) * 255),
                    caption="Automatic pseudo-lung mask",
                    clamp=True,
                    width="stretch",
                )
                st.caption(
                    "Generated with CLAHE + Otsu + largest contour. This is not an expert "
                    "lung annotation."
                )

    render_info_sections()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if "image_bytes" in st.session_state:
    render_result_page()
else:
    render_upload_page()
