import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
SAVED_MODELS_DIR = RESULTS_DIR / "saved_models"
PLOTS_DIR = RESULTS_DIR / "plots"

IMG_SIZE = (96, 96)
DISPLAY_SIZE = (224, 224)

DEFAULT_CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

PLOT_TITLES = {
    "confusion_matrices_comparison.png": ("Normalized Confusion Matrix (Custom CNN vs. MobileNetV2)", "Evaluasi"),
    "per_class_f1_comparison.png": ("Perbandingan F1-Score per Kelas Tutupan Lahan", "Evaluasi"),
    "gradcam_comparison.png": ("Visualisasi Grad-CAM pada Kelas Pertanian & Irigasi", "Evaluasi"),
    "cnn_learning_curves.png": ("Kurva Pelatihan Model 1: Custom CNN", "Evaluasi"),
    "mobilenetv2_learning_curves.png": ("Kurva Pelatihan Model 2: MobileNetV2", "Evaluasi"),
    "eda_class_distribution.png": ("EDA: Distribusi Jumlah Citra per Kelas & Split", "EDA"),
    "eda_sample_images.png": ("EDA: Sampel Citra Sentinel-2 EuroSAT per Kelas", "EDA"),
    "eda_rgb_distribution.png": ("EDA: Distribusi Intensitas Kanal RGB", "EDA"),
    "misclassified_samples.png": ("Error Analysis: Sampel Kesalahan Prediksi", "Evaluasi"),
}

_KERAS_COMPAT_DROP_KEYS = {
    "input_axes",
    "output_axes",
    "renorm",
    "renorm_clipping",
    "renorm_momentum",
    "quantization_config",
}

FARM_BG_SVG_URI = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 900' preserveAspectRatio='none'%3E"
    "%3Cdefs%3E"
    "%3ClinearGradient id='sky' x1='0' y1='0' x2='0' y2='1'%3E"
    "%3Cstop offset='0%25' stop-color='%23f3f9ef'/%3E"
    "%3Cstop offset='100%25' stop-color='%23e3f0dc'/%3E"
    "%3C/linearGradient%3E"
    "%3Cpattern id='rows' width='28' height='28' patternUnits='userSpaceOnUse' patternTransform='rotate(-12)'%3E"
    "%3Cline x1='0' y1='0' x2='0' y2='28' stroke='%2384cc16' stroke-opacity='0.09' stroke-width='2'/%3E"
    "%3C/pattern%3E"
    "%3C/defs%3E"
    "%3Crect width='1440' height='900' fill='url(%23sky)'/%3E"
    "%3Crect width='1440' height='900' fill='url(%23rows)'/%3E"
    "%3Cpath d='M0,720 Q360,640 720,700 T1440,660 L1440,900 L0,900 Z' fill='%23cbe5bc' fill-opacity='0.45'/%3E"
    "%3Cpath d='M0,790 Q420,730 880,785 T1440,750 L1440,900 L0,900 Z' fill='%23a7d38d' fill-opacity='0.35'/%3E"
    "%3C/svg%3E"
)

APP_CSS = f"""<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
<style>
@keyframes fadeInUp {{
from {{ opacity: 0; transform: translateY(12px); }}
to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes pulseDot {{
0%, 100% {{ transform: scale(1); box-shadow: 0 0 0 0 rgba(200, 241, 105, 0.7); }}
50% {{ transform: scale(1.15); box-shadow: 0 0 0 7px rgba(200, 241, 105, 0); }}
}}
@keyframes growBar {{
from {{ width: 0%; }}
}}
html, body, [class*="css"], .stApp {{
font-family: "Plus Jakarta Sans", "Segoe UI", system-ui, -apple-system, sans-serif !important;
background-color: #eef6e8 !important;
background-image: url("{FARM_BG_SVG_URI}") !important;
background-size: cover !important;
background-attachment: fixed !important;
color: #111812 !important;
}}
.block-container {{
padding-top: 4.2rem !important;
padding-bottom: 0 !important;
max-width: 1320px !important;
}}
header[data-testid="stHeader"] {{
background: rgba(243, 249, 239, 0.85) !important;
backdrop-filter: blur(8px) !important;
}}
section[data-testid="stSidebar"] {{
background-color: #f4f9f0 !important;
border-right: 1px solid #d7e6cf !important;
}}
[data-testid="stVerticalBlockBorderWrapper"] {{
background-color: rgba(255, 255, 255, 0.95) !important;
backdrop-filter: blur(8px);
border: 1px solid #dce8d6 !important;
border-radius: 20px !important;
padding: 16px 18px !important;
box-shadow: 0 8px 24px rgba(20, 56, 28, 0.06) !important;
transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.25s ease, border-color 0.25s ease !important;
animation: fadeInUp 0.45s ease both;
}}
[data-testid="stVerticalBlockBorderWrapper"]:hover {{
transform: translateY(-3px);
box-shadow: 0 14px 30px rgba(20, 83, 45, 0.11) !important;
border-color: #84cc16 !important;
}}
div.stButton > button {{
border-radius: 999px !important;
font-weight: 700 !important;
font-size: 0.85rem !important;
padding: 0.48rem 1.05rem !important;
border: 1px solid #d4e3cc !important;
background: rgba(255, 255, 255, 0.95) !important;
color: #111812 !important;
transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
box-shadow: 0 2px 8px rgba(17, 24, 18, 0.05) !important;
}}
div.stButton > button:hover {{
transform: translateY(-2px) scale(1.02) !important;
border-color: #84cc16 !important;
background: #f0fce0 !important;
color: #111812 !important;
box-shadow: 0 8px 18px rgba(132, 204, 22, 0.24) !important;
}}
div.stButton > button:active {{
transform: scale(0.97) !important;
background: #a3e635 !important;
border-color: #65a30d !important;
}}
div.stButton > button[kind="primary"],
div.stButton > button[data-testid="stBaseButton-primary"] {{
background: #c8f169 !important;
color: #111812 !important;
border: 1.5px solid #84cc16 !important;
box-shadow: 0 6px 16px rgba(132, 204, 22, 0.28) !important;
}}
div.stButton > button[kind="primary"]:hover,
div.stButton > button[data-testid="stBaseButton-primary"]:hover {{
background: #b7ea47 !important;
box-shadow: 0 10px 22px rgba(163, 230, 53, 0.38) !important;
}}
/* Compact Farm Banner */
.farm-banner {{
position: relative;
border-radius: 22px;
overflow: hidden;
background: linear-gradient(120deg, #123522 0%, #1f5a33 55%, #3d7d2c 100%);
color: #ffffff;
padding: 18px 26px;
margin: 8px 0 16px 0;
display: flex;
align-items: center;
justify-content: space-between;
flex-wrap: wrap;
gap: 16px;
box-shadow: 0 14px 32px rgba(18, 53, 34, 0.16);
animation: fadeInUp 0.4s ease both;
}}
.farm-banner-svg {{
position: absolute;
inset: 0;
width: 100%;
height: 100%;
opacity: 0.34;
pointer-events: none;
}}
.farm-banner-left {{
position: relative;
z-index: 2;
max-width: 720px;
}}
.farm-banner-title {{
font-size: 1.45rem;
font-weight: 800;
line-height: 1.2;
margin: 0 0 4px 0;
color: #ffffff;
}}
.farm-banner-sub {{
font-size: 0.88rem;
color: rgba(255, 255, 255, 0.88);
margin: 0;
}}
.farm-banner-pills {{
position: relative;
z-index: 2;
display: flex;
gap: 10px;
flex-wrap: wrap;
}}
.farm-stat-pill {{
background: rgba(17, 24, 18, 0.5);
backdrop-filter: blur(8px);
border: 1px solid rgba(200, 241, 105, 0.4);
border-radius: 14px;
padding: 8px 14px;
text-align: center;
}}
.farm-stat-pill b {{
display: block;
font-size: 1.05rem;
color: #c8f169;
line-height: 1.15;
}}
.farm-stat-pill span {{
font-size: 0.72rem;
color: rgba(255, 255, 255, 0.86);
}}
.advisory-card {{
background: linear-gradient(135deg, #c8f169 0%, #e1f9a7 100%);
border-radius: 20px;
padding: 20px 22px;
color: #111812;
box-shadow: 0 10px 24px rgba(163, 230, 53, 0.22);
animation: fadeInUp 0.4s ease both;
}}
.advisory-pill {{
display: inline-block;
background: #111812;
color: #c8f169;
font-size: 0.75rem;
font-weight: 700;
padding: 4px 12px;
border-radius: 999px;
margin-bottom: 8px;
}}
.prob-row {{
margin-bottom: 8px;
}}
.prob-label {{
display: flex;
justify-content: space-between;
font-size: 0.84rem;
font-weight: 600;
color: #111812;
margin-bottom: 3px;
}}
.prob-track {{
width: 100%;
height: 9px;
background: #e5eee0;
border-radius: 999px;
overflow: hidden;
}}
.prob-fill {{
height: 100%;
border-radius: 999px;
background: linear-gradient(90deg, #135d3b, #84cc16);
animation: growBar 0.75s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
[data-testid="stFileUploader"] {{
background: rgba(255, 255, 255, 0.96);
border: 2px dashed #7bc62d;
border-radius: 20px;
padding: 12px 16px;
transition: border-color 0.25s ease, box-shadow 0.25s ease;
}}
[data-testid="stFileUploader"]:hover {{
border-color: #135d3b;
box-shadow: 0 10px 24px rgba(132, 204, 22, 0.16);
}}
.features-grid {{
display: grid;
grid-template-columns: repeat(4, 1fr);
gap: 14px;
margin: 22px 0 10px 0;
}}
.feat-card {{
background: rgba(255, 255, 255, 0.94);
border: 1px solid #dce8d6;
border-radius: 18px;
padding: 16px 18px;
transition: transform 0.25s ease, box-shadow 0.25s ease;
}}
.feat-card:hover {{
transform: translateY(-4px);
box-shadow: 0 12px 26px rgba(19, 93, 59, 0.1);
}}
.feat-card.lime {{
background: #c8f169;
border-color: #a9db38;
}}
.sat-footer {{
background: #111812;
color: #ffffff;
border-radius: 22px 22px 0 0;
padding: 22px 28px;
margin-top: 28px;
display: flex;
justify-content: space-between;
align-items: center;
flex-wrap: wrap;
gap: 14px;
}}
@media (max-width: 960px) {{
.features-grid {{
grid-template-columns: repeat(2, 1fr) !important;
}}
}}
@media (max-width: 640px) {{
.features-grid {{
grid-template-columns: 1fr !important;
}}
.farm-banner-title {{
font-size: 1.2rem !important;
}}
}}
</style>"""

COMPACT_FARM_BANNER_HTML = """<div class="farm-banner">
<svg class="farm-banner-svg" viewBox="0 0 1200 200" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
<path d="M0,150 Q280,90 580,145 T1200,115 L1200,200 L0,200 Z" fill="#84cc16" fill-opacity="0.35"/>
<path d="M0,175 Q360,125 760,170 T1200,150 L1200,200 L0,200 Z" fill="#c8f169" fill-opacity="0.25"/>
<path d="M0,135 Q300,85 620,135 T1200,105" fill="none" stroke="rgba(255,255,255,0.28)" stroke-width="2" stroke-dasharray="6 6"/>
</svg>
<div class="farm-banner-left">
<div class="farm-banner-title">🌾 AgroSat AI — Smart Farm &amp; EuroSAT Land Cover</div>
<p class="farm-banner-sub">Klasifikasi tutupan lahan satelit Sentinel-2 terpadu (Custom CNN &amp; MobileNetV2) + Grad-CAM + Rekomendasi Pertanian.</p>
</div>
<div class="farm-banner-pills">
<div class="farm-stat-pill"><b>96.96%</b><span>Custom CNN</span></div>
<div class="farm-stat-pill"><b>95.41%</b><span>MobileNetV2</span></div>
<div class="farm-stat-pill"><b>10 Kelas</b><span>EuroSAT Farm</span></div>
</div>
</div>"""

BOTTOM_FEATURES_HTML = """<div class="features-grid">
<div class="feat-card">
<div style="font-weight:700; font-size:0.95rem; margin-bottom:4px;">⚡ Custom CNN (96.96%)</div>
<div style="font-size:0.82rem; color:#4b564d;">4-blok konvolusi ringan (~652K parameter) untuk inferensi cepat.</div>
</div>
<div class="feat-card lime">
<div style="font-weight:700; font-size:0.95rem; margin-bottom:4px;">🔍 MobileNetV2 &amp; Grad-CAM</div>
<div style="font-size:0.82rem; color:#1b2717;">Visualisasi fokus area citra secara interaktif dengan heatmap.</div>
</div>
<div class="feat-card">
<div style="font-weight:700; font-size:0.95rem; margin-bottom:4px;">🌱 Smart Farm Advisory</div>
<div style="font-size:0.82rem; color:#4b564d;">Rekomendasi pengelolaan lahan pertanian, irigasi, dan konservasi.</div>
</div>
<div class="feat-card">
<div style="font-weight:700; font-size:0.95rem; margin-bottom:4px;">📊 Evaluasi Lengkap</div>
<div style="font-size:0.82rem; color:#4b564d;">Confusion Matrix, F1-Score per kelas, dan analisis EDA EuroSAT.</div>
</div>
</div>"""

FOOTER_HTML = """<div class="sat-footer">
<div>
<div style="font-weight:800; font-size:1.05rem;">🌾 AgroSat AI — EuroSAT Smart Farm</div>
<div style="color:#9ca89e; font-size:0.82rem; margin-top:3px;">Unified Custom CNN &amp; MobileNetV2 &bull; Sentinel-2 Land Cover Classification</div>
</div>
<div style="background:#c8f169; color:#111812; font-weight:700; font-size:0.8rem; padding:6px 14px; border-radius:999px;">
Smart Farm Ready &bull; Grad-CAM Active
</div>
</div>"""


def load_json(path: Path, default):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def resolve_model_path(primary_name: str, fallback_name: str) -> Path:
    p1 = SAVED_MODELS_DIR / primary_name
    if p1.exists():
        return p1
    p2 = SAVED_MODELS_DIR / fallback_name
    if p2.exists():
        return p2
    raise FileNotFoundError(
        f"Model tidak ditemukan di {SAVED_MODELS_DIR}: {primary_name} / {fallback_name}"
    )


def _strip_compat_keys(obj):
    if isinstance(obj, dict):
        return {
            k: _strip_compat_keys(v)
            for k, v in obj.items()
            if k not in _KERAS_COMPAT_DROP_KEYS
        }
    if isinstance(obj, list):
        return [_strip_compat_keys(item) for item in obj]
    return obj


def load_keras_model_compat(model_path: Path) -> keras.Model:
    try:
        return keras.models.load_model(model_path, compile=False)
    except (TypeError, ValueError):
        with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            with zipfile.ZipFile(model_path, "r") as zin, zipfile.ZipFile(tmp_path, "w") as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename == "config.json":
                        cfg = _strip_compat_keys(json.loads(data.decode("utf-8")))
                        data = json.dumps(cfg).encode("utf-8")
                    zout.writestr(item, data)
            return keras.models.load_model(tmp_path, compile=False)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


@st.cache_resource(show_spinner="Memuat model Custom CNN dan MobileNetV2...")
def get_models():
    cnn_path = resolve_model_path("custom_cnn_eurosat.keras", "custom_cnn_best.keras")
    mnv2_path = resolve_model_path("mobilenetv2_eurosat.keras", "mobilenetv2_best.keras")
    return {
        "cnn": load_keras_model_compat(cnn_path),
        "mobilenetv2": load_keras_model_compat(mnv2_path),
    }


def get_jet_colormap():
    if hasattr(matplotlib, "colormaps"):
        return matplotlib.colormaps["jet"]
    return matplotlib.cm.get_cmap("jet")


def preprocess_pil_image(pil_img: Image.Image):
    rgb = pil_img.convert("RGB")
    resized = rgb.resize(IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    batch = tf.expand_dims(arr, axis=0)
    return resized, batch


def compute_gradcam_custom_cnn(img_batch: tf.Tensor, model: keras.Model, layer_name: str = "relu_b4"):
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_batch, training=False)
        pred_idx = int(tf.argmax(preds[0]))
        class_channel = preds[:, pred_idx]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), preds[0].numpy()


def compute_gradcam_mobilenetv2(img_batch: tf.Tensor, model: keras.Model):
    preprocess_layer = model.get_layer("mobilenet_preprocess")
    base_layer = next(layer for layer in model.layers if isinstance(layer, keras.Model))
    head_layers = [model.get_layer(name) for name in ["gap", "drop_1", "fc_1", "drop_2", "predictions"]]

    preprocessed = preprocess_layer(img_batch)
    with tf.GradientTape() as tape:
        conv_outputs = base_layer(preprocessed, training=False)
        tape.watch(conv_outputs)
        x = conv_outputs
        for hl in head_layers:
            x = hl(x, training=False)
        preds = x
        pred_idx = int(tf.argmax(preds[0]))
        class_channel = preds[:, pred_idx]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), preds[0].numpy()


def render_gradcam_overlay(base_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    upscaled_base = base_img.resize(DISPLAY_SIZE, Image.BICUBIC)
    base_arr = np.asarray(upscaled_base, dtype=np.float32) / 255.0

    hm_uint8 = np.uint8(255 * np.clip(heatmap, 0.0, 1.0))
    hm_resized = np.asarray(
        Image.fromarray(hm_uint8).resize(DISPLAY_SIZE, Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    jet = get_jet_colormap()(hm_resized)[:, :, :3]
    superimposed = np.clip((1.0 - alpha) * base_arr + alpha * jet, 0.0, 1.0)
    return Image.fromarray(np.uint8(superimposed * 255))


def run_single_model_prediction(
    model_key: str,
    model: keras.Model,
    resized_pil: Image.Image,
    img_batch: tf.Tensor,
    class_names: list[str],
    alpha: float = 0.45,
):
    t0 = time.perf_counter()
    if model_key == "cnn":
        heatmap, probs = compute_gradcam_custom_cnn(img_batch, model)
        model_label = "Custom CNN"
    else:
        heatmap, probs = compute_gradcam_mobilenetv2(img_batch, model)
        model_label = "MobileNetV2"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    top_indices = np.argsort(probs)[::-1][:3]
    pred_idx = int(top_indices[0])
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])
    top_k = [
        {"class_name": class_names[int(i)], "probability": float(probs[int(i)])}
        for i in top_indices
    ]
    gradcam_img = render_gradcam_overlay(resized_pil, heatmap, alpha=alpha)

    return {
        "model_key": model_key,
        "model_name": model_label,
        "predicted_class": pred_class,
        "confidence": confidence,
        "inference_ms": round(elapsed_ms, 2),
        "top_k": top_k,
        "gradcam_image": gradcam_img,
    }


def main():
    st.set_page_config(
        page_title="AgroSat AI — Smart Farm Land Cover Classification",
        page_icon="🌾",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)

    if "active_section" not in st.session_state:
        st.session_state["active_section"] = "predict"
    if "selected_class" not in st.session_state:
        st.session_state["selected_class"] = "AnnualCrop"
    if "model_mode" not in st.session_state:
        st.session_state["model_mode"] = "Gabungan (Custom CNN + MobileNetV2)"
    if "scroll_to_top" not in st.session_state:
        st.session_state["scroll_to_top"] = False
    if "toast_msg" not in st.session_state:
        st.session_state["toast_msg"] = ""

    if st.session_state["toast_msg"]:
        st.toast(st.session_state["toast_msg"], icon="✅")
        st.session_state["toast_msg"] = ""

    if st.session_state["scroll_to_top"]:
        st.components.v1.html(
            """<script>
            const mainEl = window.parent.document.querySelector('section.main') || window.parent.document.documentElement;
            mainEl.scrollTo({top: 0, behavior: 'smooth'});
            </script>""",
            height=0,
        )
        st.session_state["scroll_to_top"] = False

    class_names = load_json(SAVED_MODELS_DIR / "class_names.json", DEFAULT_CLASS_NAMES)
    farm_recommendations = load_json(SAVED_MODELS_DIR / "farm_recommendations.json", {})
    evaluation_summary = load_json(SAVED_MODELS_DIR / "evaluation_summary.json", {})

    # 1. Compact Clickable Top Nav Bar (Always visible at top)
    nav_cols = st.columns([1.3, 1, 1, 1, 1])
    with nav_cols[0]:
        st.markdown("### 🌾 AgroSat AI")
    with nav_cols[1]:
        if st.button(
            "🔍 Klasifikasi & Grad-CAM",
            type="primary" if st.session_state["active_section"] == "predict" else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_section"] = "predict"
            st.rerun()
    with nav_cols[2]:
        if st.button(
            "📊 Evaluasi Model",
            type="primary" if st.session_state["active_section"] == "eval" else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_section"] = "eval"
            st.rerun()
    with nav_cols[3]:
        if st.button(
            "🌱 10 Kelas Lahan",
            type="primary" if st.session_state["active_section"] == "classes" else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_section"] = "classes"
            st.rerun()
    with nav_cols[4]:
        if st.button(
            "❓ FAQ & Metodologi",
            type="primary" if st.session_state["active_section"] == "faq" else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_section"] = "faq"
            st.rerun()

    # 2. Compact Farm Banner (Does NOT cover the features below!)
    st.html(COMPACT_FARM_BANNER_HTML)

    # 3. Active Interactive Workspace Immediately Visible Above the Fold
    section = st.session_state["active_section"]

    if section == "predict":
        ctrl1, ctrl2 = st.columns([1.6, 1])
        with ctrl1:
            mode_options = ["Gabungan (Custom CNN + MobileNetV2)", "Custom CNN Saja", "MobileNetV2 Saja"]
            mode_choice = st.radio(
                "Mode Model",
                options=mode_options,
                index=mode_options.index(st.session_state["model_mode"]),
                horizontal=True,
            )
            st.session_state["model_mode"] = mode_choice
        with ctrl2:
            heatmap_alpha = st.slider(
                "Intensitas Heatmap Grad-CAM",
                min_value=0.15,
                max_value=0.85,
                value=0.45,
                step=0.05,
            )

        uploaded_file = st.file_uploader(
            "Unggah Citra Satelit Sentinel-2 (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is None:
            st.info("Unggah citra satelit di atas untuk menjalankan Custom CNN dan MobileNetV2 secara bersamaan, melihat Grad-CAM, serta rekomendasi Smart Farm.")
        else:
            try:
                pil_img = Image.open(uploaded_file)
            except Exception:
                st.error("File yang diunggah bukan citra yang valid (.jpg / .png).")
                st.stop()

            models = get_models()
            resized_pil, img_batch = preprocess_pil_image(pil_img)
            display_original = resized_pil.resize(DISPLAY_SIZE, Image.BICUBIC)

            predictions = []
            if mode_choice in {"Gabungan (Custom CNN + MobileNetV2)", "Custom CNN Saja"}:
                predictions.append(
                    run_single_model_prediction(
                        "cnn", models["cnn"], resized_pil, img_batch, class_names, alpha=heatmap_alpha
                    )
                )
            if mode_choice in {"Gabungan (Custom CNN + MobileNetV2)", "MobileNetV2 Saja"}:
                predictions.append(
                    run_single_model_prediction(
                        "mobilenetv2", models["mobilenetv2"], resized_pil, img_batch, class_names, alpha=heatmap_alpha
                    )
                )

            primary_class = predictions[0]["predicted_class"]
            advisory = farm_recommendations.get(
                primary_class,
                {
                    "kategori": "Tutupan Lahan",
                    "rekomendasi": "Belum ada catatan rekomendasi untuk kelas ini.",
                },
            )

            col_orig, col_adv = st.columns([1, 2])
            with col_orig:
                with st.container(border=True):
                    st.markdown("**🛰️ Citra Input**")
                    st.image(display_original, caption="Pratinjau 224x224 px", use_container_width=True)

            with col_adv:
                agreement_text = ""
                if len(predictions) == 2:
                    if predictions[0]["predicted_class"] == predictions[1]["predicted_class"]:
                        agreement_text = "✅ Kedua model sepakat pada kelas yang sama."
                    else:
                        agreement_text = (
                            f"⚖️ Custom CNN memilih **{predictions[0]['predicted_class']}**, "
                            f"MobileNetV2 memilih **{predictions[1]['predicted_class']}**."
                        )
                st.html(
                    f"""<div class="advisory-card">
<span class="advisory-pill">{advisory.get("kategori", "Tutupan Lahan")}</span>
<h3 style="margin: 2px 0 8px 0; color: #111812; font-weight: 800;">Kelas Terdeteksi: {primary_class}</h3>
<p style="color: #1b2717; margin: 0 0 8px 0; font-size: 0.96rem; line-height: 1.55;">{advisory.get("rekomendasi", "")}</p>
<div style="font-size: 0.84rem; font-weight: 700; color: #111812;">{agreement_text}</div>
</div>"""
                )

            cols = st.columns(len(predictions))
            for col, pred in zip(cols, predictions):
                with col:
                    with st.container(border=True):
                        st.markdown(f"### 🤖 {pred['model_name']}")
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Prediksi", pred["predicted_class"])
                        m2.metric("Confidence", f"{pred['confidence'] * 100:.2f}%")
                        m3.metric("Latensi", f"{pred['inference_ms']} ms")

                        st.image(
                            pred["gradcam_image"],
                            caption=f"Grad-CAM Overlay ({int(heatmap_alpha * 100)}%) — {pred['model_name']}",
                            use_container_width=True,
                        )

                        probs_html = "<div style='margin-top:8px; margin-bottom:6px;'><strong>Top-3 Probabilitas:</strong></div>"
                        for item in pred["top_k"]:
                            pct = item["probability"] * 100
                            probs_html += (
                                f'<div class="prob-row">'
                                f'<div class="prob-label"><span>{item["class_name"]}</span><span>{pct:.2f}%</span></div>'
                                f'<div class="prob-track"><div class="prob-fill" style="width: {min(max(pct, 0.0), 100.0):.2f}%;"></div></div>'
                                f"</div>"
                            )
                        st.html(probs_html)

    elif section == "eval":
        st.markdown("### 📊 Evaluasi & Perbandingan Performa Model")
        if evaluation_summary:
            if "models" in evaluation_summary:
                with st.container(border=True):
                    st.markdown("**📈 Ringkasan Metrik Test Set (2.700 Citra)**")
                    st.dataframe(pd.DataFrame(evaluation_summary["models"]), use_container_width=True)
            if "per_class_f1" in evaluation_summary:
                with st.container(border=True):
                    st.markdown("**🎯 Perbandingan F1-Score per Kelas**")
                    st.dataframe(pd.DataFrame(evaluation_summary["per_class_f1"]), use_container_width=True)

        if PLOTS_DIR.exists():
            plot_filter = st.radio(
                "Filter Grafik",
                options=["Semua Grafik", "Evaluasi", "EDA"],
                horizontal=True,
            )
            available_plots = [
                (fname, title, cat)
                for fname, (title, cat) in PLOT_TITLES.items()
                if (PLOTS_DIR / fname).exists() and (plot_filter == "Semua Grafik" or cat == plot_filter)
            ]
            for i in range(0, len(available_plots), 2):
                row_cols = st.columns(2)
                for col, (fname, title, _) in zip(row_cols, available_plots[i : i + 2]):
                    with col:
                        with st.container(border=True):
                            st.markdown(f"**{title}**")
                            st.image(str(PLOTS_DIR / fname), use_container_width=True)

    elif section == "classes":
        st.markdown("### 🌱 Eksplorasi 10 Kelas Tutupan Lahan EuroSAT")
        st.caption("Klik salah satu kelas untuk melihat rekomendasi Smart Farm dan skor F1-Score kedua model.")
        btn_rows = [class_names[:5], class_names[5:]]
        for row in btn_rows:
            cols = st.columns(len(row))
            for col, cname in zip(cols, row):
                with col:
                    if st.button(
                        cname,
                        type="primary" if st.session_state["selected_class"] == cname else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["selected_class"] = cname
                        st.rerun()

        sel = st.session_state["selected_class"]
        adv = farm_recommendations.get(sel, {})
        f1_row = next(
            (r for r in evaluation_summary.get("per_class_f1", []) if r.get("ClassName") == sel),
            None,
        )
        c1, c2 = st.columns([2, 1])
        with c1:
            st.html(
                f"""<div class="advisory-card">
<span class="advisory-pill">{adv.get("kategori", "Tutupan Lahan")}</span>
<h3 style="margin: 2px 0 8px 0; color: #111812; font-weight: 800;">{sel}</h3>
<p style="color: #1b2717; margin: 0; font-size: 0.96rem; line-height: 1.55;">{adv.get("rekomendasi", "Tidak ada catatan.")}</p>
</div>"""
            )
        with c2:
            with st.container(border=True):
                st.markdown("**Skor F1-Score Kelas Ini**")
                if f1_row:
                    st.metric("Custom CNN", f"{f1_row.get('Custom CNN', 0):.4f}")
                    st.metric("MobileNetV2", f"{f1_row.get('MobileNetV2', 0):.4f}")
                else:
                    st.write("Data F1 tidak tersedia.")

    elif section == "faq":
        st.markdown("### ❓ Pertanyaan Umum & Metodologi")
        with st.expander("1. Apa perbedaan Custom CNN dan MobileNetV2 pada proyek ini?", expanded=True):
            st.write(
                "Custom CNN dibangun dari awal dengan 4 blok konvolusi (~652 ribu parameter) dan mencapai "
                "Test Accuracy **96.96%** dengan latensi rata-rata ~3.31 ms/citra. MobileNetV2 menggunakan "
                "transfer learning (~2.58 juta parameter) dengan Test Accuracy **95.41%**."
            )
        with st.expander("2. Bagaimana cara kerja Grad-CAM pada aplikasi ini?"):
            st.write(
                "Grad-CAM menghitung gradien dari skor kelas prediksi terhadap feature map lapisan konvolusi terakhir "
                "(lapisan `relu_b4` pada Custom CNN dan output backbone pada MobileNetV2), lalu menampilkannya sebagai "
                "peta panas (heatmap) di atas citra satelit."
            )
        with st.expander("3. Dataset apa yang digunakan?"):
            st.write(
                "Dataset **EuroSAT (Sentinel-2 RGB)** yang terdiri dari 27.000 citra satelit dalam 10 kelas tutupan lahan "
                "(18.900 train, 5.400 validation, 2.700 test) berukuran `96 x 96` piksel."
            )
        with st.expander("4. Mengapa tema Smart Farm digunakan?"):
            st.write(
                "Pemetaan otomatis membantu memantau lahan pertanian aktif (`AnnualCrop`, `PermanentCrop`, `Pasture`), "
                "sumber irigasi (`River`, `SeaLake`), kawasan penyangga (`Forest`, `HerbaceousVegetation`), "
                "dan potensi alih fungsi lahan (`Residential`, `Industrial`, `Highway`)."
            )

    # 4. Interactive Clickable Feature Cards & Footer at the bottom
    st.markdown("### ✨ Akses Cepat Fitur")
    is_cnn_active = section == "predict" and st.session_state["model_mode"] == "Custom CNN Saja"
    is_mnv2_active = section == "predict" and st.session_state["model_mode"] == "MobileNetV2 Saja"
    is_farm_active = section == "classes"
    is_eval_active = section == "eval"

    f_cols = st.columns(4)
    with f_cols[0]:
        with st.container(border=True):
            st.markdown("**⚡ Custom CNN (96.96%)**")
            st.caption("4-blok konvolusi ringan (~652K parameter) untuk inferensi cepat.")
            if st.button(
                "Gunakan Custom CNN ↗",
                key="feat_cnn",
                type="primary" if is_cnn_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_section"] = "predict"
                st.session_state["model_mode"] = "Custom CNN Saja"
                st.session_state["scroll_to_top"] = True
                st.session_state["toast_msg"] = "Beralih ke Mode Custom CNN"
                st.rerun()
    with f_cols[1]:
        with st.container(border=True):
            st.markdown("**🔍 MobileNetV2 & Grad-CAM**")
            st.caption("Visualisasi fokus area citra secara interaktif dengan heatmap.")
            if st.button(
                "Gunakan MobileNetV2 ↗",
                key="feat_mnv2",
                type="primary" if is_mnv2_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_section"] = "predict"
                st.session_state["model_mode"] = "MobileNetV2 Saja"
                st.session_state["scroll_to_top"] = True
                st.session_state["toast_msg"] = "Beralih ke Mode MobileNetV2 & Grad-CAM"
                st.rerun()
    with f_cols[2]:
        with st.container(border=True):
            st.markdown("**🌱 Smart Farm Advisory**")
            st.caption("Rekomendasi pengelolaan lahan pertanian, irigasi, dan konservasi.")
            if st.button(
                "Lihat 10 Kelas Lahan ↗",
                key="feat_farm",
                type="primary" if is_farm_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_section"] = "classes"
                st.session_state["scroll_to_top"] = True
                st.session_state["toast_msg"] = "Membuka Eksplorasi 10 Kelas Lahan"
                st.rerun()
    with f_cols[3]:
        with st.container(border=True):
            st.markdown("**📊 Evaluasi Lengkap**")
            st.caption("Confusion Matrix, F1-Score per kelas, dan analisis EDA EuroSAT.")
            if st.button(
                "Buka Evaluasi Model ↗",
                key="feat_eval",
                type="primary" if is_eval_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_section"] = "eval"
                st.session_state["scroll_to_top"] = True
                st.session_state["toast_msg"] = "Membuka Evaluasi & Grafik Performa"
                st.rerun()

    st.html(FOOTER_HTML)


if __name__ == "__main__":
    main()
