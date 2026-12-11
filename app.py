"""ExplainCXR web app (Streamlit).  Run with:  streamlit run app.py"""
import io
from datetime import datetime

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src import ensemble as ens
from src import inference as inf
from src.report_pdf import build_report

st.set_page_config(page_title="ExplainCXR", page_icon="🫁", layout="wide")

COLORS = {"Normal": "#15803D", "Bacterial": "#B45309", "Viral": "#1D4ED8"}
FULL_NAME = {"Normal": "Normal", "Bacterial": "Bacterial pneumonia", "Viral": "Viral pneumonia"}
MEANING = {
    "Normal": "The model did not find signs of pneumonia in this image.",
    "Bacterial": "The model thinks this X-ray looks most like bacterial pneumonia.",
    "Viral": ("The model thinks this X-ray looks most like viral pneumonia. Viral is the "
              "hardest class for this model, so be extra careful with this result."),
}
WARNING = "Research prototype. Not a medical diagnosis. Always confirm with a doctor."
ENSEMBLE_KEY = "ensemble"

# ------------------------------------------------------------------ style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
html, body, .stApp, [data-testid="stAppViewContainer"] { overflow-x: hidden; }
[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border:1px solid #D9E2E2 !important; border-radius:16px; padding:8px; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { max-width: 1080px; padding-top: 0; }
.topbar { background:#fff; border-bottom:1px solid #D9E2E2; padding:14px 0; margin-bottom:28px;
  width:100vw; position:relative; left:50%; margin-left:-50vw; }
.topbar-in { max-width:1080px; margin:0 auto; padding:0 24px; display:flex;
  justify-content:space-between; align-items:center; }
.topbar .logo { font-weight:700; font-size:20px; color:#1F2937; }
.topbar a { color:#0F766E; margin-left:24px; font-size:15px; text-decoration:none; }
.card { background:#fff; border:1px solid #D9E2E2; border-radius:16px; padding:22px; margin-bottom:16px; }
.lbl { font-size:13px; font-weight:600; color:#4B5563; letter-spacing:.04em; text-transform:uppercase; }
.big { font-size:30px; font-weight:700; line-height:1.2; margin:4px 0 10px; }
.muted { color:#4B5563; font-size:14px; line-height:1.5; }
.row { display:flex; justify-content:space-between; font-size:15px; margin-top:10px; }
.track { height:10px; background:#E5E7EB; border-radius:6px; }
.fill { height:10px; border-radius:6px; }
.warn { background:#FEF3C7; border:1px solid #D97706; border-radius:12px; padding:14px;
  font-size:14px; color:#78350F; line-height:1.45; margin-bottom:16px; }
.note { background:#E0F2F1; border:1px solid #0F766E; border-radius:12px; padding:12px;
  font-size:14px; color:#134E4A; margin-bottom:12px; }
.cls { display:flex; gap:12px; align-items:center; padding:14px 16px; }
.dot { width:12px; height:12px; border-radius:50%; flex:none; }
.stButton > button, .stDownloadButton > button { min-height:44px; border-radius:10px; font-weight:600; }
.stDownloadButton > button, .stButton > button[kind="primary"] { background:#0F766E; color:#fff; border:0; }
[data-testid="stFileUploaderDropzone"] { background:#fff; border:2px dashed #0F766E; border-radius:16px; padding:36px; }
</style>
<div class="topbar"><div class="topbar-in"><div class="logo">🫁 ExplainCXR</div>
<div><a href="#how-it-works">How it works</a><a href="#about-the-model">About the models</a></div></div></div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ state
ss = st.session_state
ss.setdefault("img_bytes", None)
ss.setdefault("file_name", "")
ss.setdefault("uploaded_at", "")
ss.setdefault("uploader_key", 0)


@st.cache_resource(show_spinner="Loading model...")
def get_model(key):
    if key == ENSEMBLE_KEY:
        return ens.load_ensemble()
    return inf.load_model(key)


@st.cache_data(show_spinner="Analysing image...")
def run(img_bytes: bytes, key: str):
    pil = Image.open(io.BytesIO(img_bytes))
    if key == ENSEMBLE_KEY:
        return ens.predict(pil, models=get_model(key))
    return inf.predict(pil, key, model=get_model(key))


def model_label(key):
    if key == ENSEMBLE_KEY:
        return ens.ENSEMBLE_INFO["label"]
    return inf.MODEL_INFO[key]["label"]


def model_info(key):
    if key == ENSEMBLE_KEY:
        return ens.ENSEMBLE_INFO
    return inf.MODEL_INFO[key]


def class_card(name, text):
    return (f'<div class="card cls"><span class="dot" style="background:{COLORS[name]}"></span>'
            f'<div><b>{FULL_NAME[name]}</b><div class="muted">{text}</div></div></div>')


models = inf.available_models()
if ens.is_ready():
    models = [ENSEMBLE_KEY] + models
default_key = ENSEMBLE_KEY if ENSEMBLE_KEY in models else inf.DEFAULT_MODEL
default_index = models.index(default_key) if default_key in models else 0

# ================================================================ SCREEN 1: upload
if ss.img_bytes is None:
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        st.markdown("# Check a chest X-ray")
        st.markdown('<p class="muted" style="font-size:17px">Upload a frontal chest X-ray. The model '
                    'tells you if it looks Normal, Bacterial pneumonia or Viral pneumonia.</p>',
                    unsafe_allow_html=True)
        up = st.file_uploader("Drag and drop an image here", type=["png", "jpg", "jpeg"],
                              key=f"up{ss.uploader_key}", help="JPEG or PNG, up to 10 MB")
        if up is not None:
            data = up.getvalue()
            try:
                im = Image.open(io.BytesIO(data)); im.load()
                if min(im.size) < 100:
                    st.error("This image is too small (under 100 px). Please upload a larger X-ray.")
                else:
                    ss.img_bytes, ss.file_name = data, up.name
                    ss.uploaded_at = datetime.now().strftime("%Y-%m-%d %H:%M")
                    st.rerun()
            except (UnidentifiedImageError, OSError):
                st.error("This file could not be read as an image. Please upload a JPEG or PNG.")
    with right:
        st.markdown('<div class="lbl" style="margin-bottom:10px">Three possible results</div>',
                    unsafe_allow_html=True)
        st.markdown(class_card("Normal", "No pneumonia found")
                    + class_card("Bacterial", "Pneumonia, likely bacterial")
                    + class_card("Viral", "Pneumonia, likely viral")
                    + f'<div class="warn">{WARNING} Viral cases are the hardest for the model.</div>',
                    unsafe_allow_html=True)
    if not models:
        st.error("No model files found. Copy your trained .pt checkpoints into the models/ folder. "
                 "The ensemble appears when ConvNeXtV2-Tiny, MaxViT-Tiny and DeiT III-Small are all present.")

# ================================================================ SCREEN 2: result
else:
    if not models:
        st.error("No model files found. Copy your trained .pt checkpoints into the models/ folder. "
                 "The ensemble appears when ConvNeXtV2-Tiny, MaxViT-Tiny and DeiT III-Small are all present.")
        st.stop()

    head_l, head_r = st.columns([3, 1])
    with head_l:
        st.markdown("# Result")
        st.markdown(f'<div class="muted">{ss.file_name} · uploaded {ss.uploaded_at}</div>',
                    unsafe_allow_html=True)
    with head_r:
        if st.button("Upload another image", use_container_width=True):
            ss.img_bytes = None
            ss.uploader_key += 1
            st.rerun()

    left, right = st.columns([1.1, 1], gap="large")

    with right:
        key = st.selectbox("Model", models, index=default_index, format_func=model_label)
        info = model_info(key)
        st.markdown(f'<div class="note">{info["note"]} Test macro-F1 {info["macro_f1"]:.3f}, '
                    f'accuracy {info["accuracy"]:.3f}.</div>', unsafe_allow_html=True)

    res = run(ss.img_bytes, key)
    probs, pred = res["probs"], res["pred"]
    name = inf.CLASSES[pred]
    order = np.argsort(probs)[::-1]
    unsure = (probs[order[0]] - probs[order[1]]) < 0.15

    orig = inf.gray_rgb(res["gray"])

    with left:
        with st.container(border=True):
            st.image(orig, use_container_width=True,
                     caption="Input X-ray (grayscale, 224 x 224).")

    bars = "".join(
        f'<div class="row"><span>{c}</span><b>{probs[i] * 100:.0f}%</b></div>'
        f'<div class="track"><div class="fill" style="width:{probs[i] * 100:.0f}%;background:{COLORS[c]}"></div></div>'
        for i, c in enumerate(inf.CLASSES))
    with right:
        st.markdown(f'<div class="card"><div class="lbl">Prediction</div>'
                    f'<div class="big" style="color:{COLORS[name]}">{FULL_NAME[name]}</div>{bars}'
                    f'<div class="muted" style="margin-top:12px">Inference time: {res["ms"]:.0f} ms</div></div>',
                    unsafe_allow_html=True)
        if unsure:
            a, b = inf.CLASSES[order[0]], inf.CLASSES[order[1]]
            st.markdown(f'<div class="warn">The model is unsure between {a} and {b}.</div>',
                        unsafe_allow_html=True)

        lines = [
            MEANING[name],
            f"<b>Confidence:</b> {probs[pred] * 100:.0f}% is the model's score for this class. "
            "It is not a guarantee that the result is correct.",
            f"<b>Model:</b> {info['label']}.",
        ]
        if key == ENSEMBLE_KEY:
            lines.append(
                "<b>Ensemble:</b> the class probabilities from ConvNeXtV2-Tiny, MaxViT-Tiny and "
                "DeiT III-Small are averaged; horizontal-flip averaging is used at test time."
            )
        st.markdown('<div class="card"><div class="lbl">What does this result mean?</div>'
                    + "".join(f'<p class="muted" style="margin:10px 0 0">{l}</p>' for l in lines)
                    + "</div>", unsafe_allow_html=True)

        pdf = build_report(ss.file_name, info["label"], inf.CLASSES, probs, pred, res["ms"],
                           orig, lines)
        st.download_button("Download report (PDF)", pdf, file_name="explaincxr_report.pdf",
                           mime="application/pdf", use_container_width=True)
        st.markdown(f'<div class="warn" style="margin-top:16px">{WARNING}</div>', unsafe_allow_html=True)

    # ---------------------------------------------------------- extra info
    st.markdown('<a id="about-the-model"></a>', unsafe_allow_html=True)
    st.markdown(
        '<div class="card"><div class="lbl">About the models</div>'
        '<p class="muted" style="margin:10px 0 0">Trained on 5,216 chest X-rays (public Kaggle Chest X-Ray '
        'Pneumonia dataset) and tested on 845 held-out images from the same source. The models separate '
        'Normal from Pneumonia very well (binary accuracy above 0.98 for the best models), but telling '
        'bacterial from viral pneumonia is much harder: about 31% of viral images were predicted as '
        'bacterial by the best individual model. The ensemble averages the class probabilities of '
        'ConvNeXtV2-Tiny, MaxViT-Tiny and DeiT III-Small. Its exploratory paper run reached 0.8414 '
        'accuracy and 0.8451 macro-F1.</p></div>', unsafe_allow_html=True)
    st.markdown('<a id="how-it-works"></a>', unsafe_allow_html=True)
    st.markdown(
        '<div class="card"><div class="lbl">How it works</div>'
        '<p class="muted" style="margin:10px 0 0">The image is converted to grayscale, resized to 224 x 224 '
        'and passed to the chosen model. If the ensemble is selected, the class probabilities from '
        'ConvNeXtV2-Tiny, MaxViT-Tiny and DeiT III-Small are averaged, with horizontal-flip averaging at '
        'test time. The predicted class is the one with the highest averaged probability. Grad-CAM and '
        'lung-mask views are not part of this app version.</p></div>', unsafe_allow_html=True)