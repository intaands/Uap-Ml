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
    "confusion_matrices_comparison.png": "Normalized Confusion Matrix (Custom CNN vs. MobileNetV2)",
    "per_class_f1_comparison.png": "Perbandingan F1-Score per Kelas Tutupan Lahan",
    "gradcam_comparison.png": "Visualisasi Grad-CAM pada Kelas Pertanian & Irigasi",
    "cnn_learning_curves.png": "Kurva Pelatihan Model 1: Custom CNN",
    "mobilenetv2_learning_curves.png": "Kurva Pelatihan Model 2: MobileNetV2",
    "eda_class_distribution.png": "EDA: Distribusi Jumlah Citra per Kelas & Split",
    "eda_sample_images.png": "EDA: Sampel Citra Sentinel-2 EuroSAT per Kelas",
    "eda_rgb_distribution.png": "EDA: Distribusi Intensitas Kanal RGB",
    "misclassified_samples.png": "Error Analysis: Sampel Kesalahan Prediksi",
}

_KERAS_COMPAT_DROP_KEYS = {
    "input_axes",
    "output_axes",
    "renorm",
    "renorm_clipping",
    "renorm_momentum",
    "quantization_config",
}

FARMIO_CSS = """<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
<style>
html, body, [class*="css"], .stApp {
font-family: "Plus Jakarta Sans", "Segoe UI", system-ui, -apple-system, sans-serif !important;
background-color: #ffffff !important;
color: #111812 !important;
}
.block-container {
padding-top: 1.2rem !important;
padding-bottom: 0 !important;
max-width: 1320px !important;
}
section[data-testid="stSidebar"] {
background-color: #f6f8f5 !important;
border-right: 1px solid #e7ece4 !important;
}
[data-testid="stVerticalBlockBorderWrapper"] {
background-color: #f8faf7 !important;
border: 1px solid #e7ece4 !important;
border-radius: 20px !important;
padding: 18px 20px !important;
}
.farmio-hero {
position: relative;
border-radius: 26px;
overflow: hidden;
min-height: 360px;
background: linear-gradient(135deg, #102a1c 0%, #1d4d2f 45%, #376d2b 100%);
color: #ffffff;
padding: 24px 34px 34px 34px;
margin-bottom: 28px;
display: flex;
flex-direction: column;
justify-content: space-between;
box-shadow: 0 18px 42px rgba(16, 42, 28, 0.14);
}
.farmio-hero-bg {
position: absolute;
inset: 0;
opacity: 0.36;
pointer-events: none;
}
.farmio-nav {
position: relative;
z-index: 2;
display: flex;
align-items: center;
justify-content: space-between;
flex-wrap: wrap;
gap: 12px;
margin-bottom: 28px;
}
.farmio-brand {
display: flex;
align-items: center;
gap: 10px;
font-weight: 800;
font-size: 1.15rem;
letter-spacing: -0.02em;
color: #ffffff;
}
.farmio-brand-icon {
width: 34px;
height: 34px;
border-radius: 10px;
background: #c8f169;
color: #111812;
display: flex;
align-items: center;
justify-content: center;
font-weight: 800;
}
.farmio-nav-pills {
display: inline-flex;
align-items: center;
gap: 6px;
background: rgba(255, 255, 255, 0.16);
backdrop-filter: blur(10px);
padding: 5px;
border-radius: 999px;
border: 1px solid rgba(255, 255, 255, 0.22);
font-size: 0.82rem;
font-weight: 600;
}
.farmio-pill-active {
background: #c8f169;
color: #111812;
padding: 6px 14px;
border-radius: 999px;
}
.farmio-pill-item {
color: #f3f7f2;
padding: 6px 12px;
}
.farmio-cta-dark {
background: #111812;
color: #ffffff;
padding: 7px 14px 7px 16px;
border-radius: 999px;
font-size: 0.82rem;
font-weight: 600;
display: inline-flex;
align-items: center;
gap: 8px;
}
.farmio-cta-circle {
width: 24px;
height: 24px;
border-radius: 50%;
background: #c8f169;
color: #111812;
display: inline-flex;
align-items: center;
justify-content: center;
font-weight: 800;
font-size: 0.8rem;
}
.farmio-hero-body {
position: relative;
z-index: 2;
display: flex;
align-items: flex-end;
justify-content: space-between;
flex-wrap: wrap;
gap: 24px;
}
.farmio-hero-left {
max-width: 600px;
}
.farmio-hero-h1 {
font-size: 2.35rem;
font-weight: 800;
line-height: 1.12;
letter-spacing: -0.03em;
margin: 0 0 12px 0;
color: #ffffff;
}
.farmio-hero-p {
font-size: 0.96rem;
line-height: 1.55;
color: rgba(255, 255, 255, 0.86);
margin: 0 0 20px 0;
}
.farmio-btn-lime {
display: inline-flex;
align-items: center;
gap: 10px;
background: #c8f169;
color: #111812;
font-weight: 700;
font-size: 0.88rem;
padding: 9px 10px 9px 18px;
border-radius: 999px;
}
.farmio-btn-lime-circle {
width: 26px;
height: 26px;
border-radius: 50%;
background: #111812;
color: #ffffff;
display: inline-flex;
align-items: center;
justify-content: center;
font-size: 0.85rem;
}
.farmio-glass-card {
background: rgba(17, 24, 18, 0.56);
backdrop-filter: blur(12px);
border: 1px solid rgba(255, 255, 255, 0.22);
border-radius: 18px;
padding: 16px 18px;
min-width: 250px;
max-width: 290px;
color: #ffffff;
}
.farmio-glass-tag {
display: inline-block;
background: rgba(200, 241, 105, 0.2);
color: #c8f169;
font-size: 0.74rem;
font-weight: 700;
padding: 3px 10px;
border-radius: 999px;
margin-bottom: 8px;
}
.farmio-intro-grid {
display: grid;
grid-template-columns: 1.1fr 1fr;
gap: 28px;
align-items: center;
margin: 10px 0 24px 0;
padding: 8px 4px;
}
.farmio-section-title {
font-size: 1.85rem;
font-weight: 800;
letter-spacing: -0.025em;
line-height: 1.18;
color: #111812;
margin: 0 0 18px 0;
}
.farmio-stats-row {
display: flex;
gap: 28px;
flex-wrap: wrap;
}
.farmio-stat-num {
font-size: 1.65rem;
font-weight: 800;
color: #111812;
line-height: 1.1;
}
.farmio-stat-label {
font-size: 0.8rem;
color: #5a655c;
margin-top: 3px;
}
.farmio-features-grid {
display: grid;
grid-template-columns: repeat(4, 1fr);
gap: 16px;
margin-bottom: 26px;
}
.farmio-feat-card {
background: #f7f9f6;
border: 1px solid #e7ece4;
border-radius: 20px;
padding: 20px;
color: #111812;
}
.farmio-feat-card.lime {
background: #c8f169;
border-color: #b7e352;
}
.farmio-feat-icon {
width: 36px;
height: 36px;
border-radius: 10px;
background: #ffffff;
display: flex;
align-items: center;
justify-content: center;
font-size: 1.1rem;
margin-bottom: 14px;
border: 1px solid #e7ece4;
}
.farmio-feat-card.lime .farmio-feat-icon {
background: rgba(17, 24, 18, 0.08);
border-color: transparent;
}
.farmio-feat-title {
font-size: 1rem;
font-weight: 700;
margin-bottom: 6px;
color: #111812;
}
.farmio-feat-desc {
font-size: 0.84rem;
line-height: 1.5;
color: #4b564d;
margin: 0;
}
.farmio-feat-card.lime .farmio-feat-desc {
color: #1c2818;
}
.farmio-advisory-card {
background: #c8f169;
border-radius: 20px;
padding: 22px 24px;
color: #111812;
margin-bottom: 14px;
}
.farmio-advisory-pill {
display: inline-block;
background: #111812;
color: #c8f169;
font-size: 0.76rem;
font-weight: 700;
padding: 4px 12px;
border-radius: 999px;
margin-bottom: 10px;
}
.prob-row {
margin-bottom: 9px;
}
.prob-label {
display: flex;
justify-content: space-between;
font-size: 0.84rem;
font-weight: 600;
color: #111812;
margin-bottom: 4px;
}
.prob-track {
width: 100%;
height: 9px;
background: #e7ece4;
border-radius: 999px;
overflow: hidden;
}
.prob-fill {
height: 100%;
border-radius: 999px;
background: linear-gradient(90deg, #111812, #84cc16);
}
[data-testid="stFileUploader"] {
background: #f8faf7;
border: 1.5px dashed #84cc16;
border-radius: 20px;
padding: 12px 16px;
}
.stTabs [data-baseweb="tab-list"] {
gap: 8px;
background: #f6f8f5;
padding: 6px;
border-radius: 999px;
border: 1px solid #e7ece4;
width: fit-content;
margin-bottom: 14px;
}
.stTabs [data-baseweb="tab"] {
border-radius: 999px;
padding: 8px 18px;
font-weight: 600;
color: #4b564d;
}
.stTabs [aria-selected="true"] {
background-color: #c8f169 !important;
color: #111812 !important;
}
.farmio-footer {
background: #111812;
color: #ffffff;
border-radius: 24px 24px 0 0;
padding: 28px 32px;
margin-top: 36px;
display: flex;
justify-content: space-between;
align-items: center;
flex-wrap: wrap;
gap: 16px;
}
.farmio-footer-sub {
color: #9ca89e;
font-size: 0.84rem;
margin-top: 4px;
}
@media (max-width: 900px) {
.farmio-intro-grid, .farmio-features-grid {
grid-template-columns: 1fr !important;
}
.farmio-hero-h1 {
font-size: 1.7rem !important;
}
}
</style>"""

HERO_HTML = """<div class="farmio-hero">
<svg class="farmio-hero-bg" viewBox="0 0 1200 420" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
<defs>
<linearGradient id="g1" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#84cc16" stop-opacity="0.45"/><stop offset="100%" stop-color="#14532d" stop-opacity="0.1"/></linearGradient>
<pattern id="gridP" width="48" height="48" patternUnits="userSpaceOnUse"><path d="M 48 0 L 0 0 0 48" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="1"/></pattern>
</defs>
<rect width="1200" height="420" fill="url(#gridP)"/>
<circle cx="920" cy="140" r="220" fill="url(#g1)"/>
<path d="M0,330 Q300,250 620,320 T1200,280 L1200,420 L0,420 Z" fill="rgba(200,241,105,0.15)"/>
</svg>
<div class="farmio-nav">
<div class="farmio-brand">
<div class="farmio-brand-icon">🌿</div>
<span>AgroSat AI</span>
</div>
<div class="farmio-nav-pills">
<span class="farmio-pill-active">Home</span>
<span class="farmio-pill-item">Klasifikasi</span>
<span class="farmio-pill-item">Grad-CAM</span>
<span class="farmio-pill-item">Evaluasi</span>
</div>
<div class="farmio-cta-dark">
<span>EuroSAT Sentinel-2</span>
<span class="farmio-cta-circle">↗</span>
</div>
</div>
<div class="farmio-hero-body">
<div class="farmio-hero-left">
<h1 class="farmio-hero-h1">Smart Technology Driving the Agriculture Revolution</h1>
<p class="farmio-hero-p">Klasifikasi tutupan lahan berbasis citra satelit Sentinel-2 menggunakan Custom CNN &amp; MobileNetV2 dengan Explainable AI (Grad-CAM) untuk pertanian presisi.</p>
<div class="farmio-btn-lime">
<span>Mulai Analisis Lahan</span>
<span class="farmio-btn-lime-circle">↗</span>
</div>
</div>
<div class="farmio-glass-card">
<div class="farmio-glass-tag">Satellite AI 2026</div>
<div style="font-weight:700; font-size:0.98rem; margin-bottom:4px;">Explainable Grad-CAM</div>
<div style="font-size:0.82rem; color:rgba(255,255,255,0.82); line-height:1.45;">Deteksi area pertanian, irigasi, hutan, hingga alih fungsi lahan secara transparan &amp; real-time.</div>
</div>
</div>
</div>"""

INTRO_AND_CARDS_HTML = """<div class="farmio-intro-grid">
<div>
<h2 class="farmio-section-title">Empowering Farmers with Satellite AI</h2>
<div class="farmio-stats-row">
<div>
<div class="farmio-stat-num">27.000+</div>
<div class="farmio-stat-label">Citra Sentinel-2</div>
</div>
<div>
<div class="farmio-stat-num">10 Kelas</div>
<div class="farmio-stat-label">Tutupan Lahan</div>
</div>
<div>
<div class="farmio-stat-num">96.96%</div>
<div class="farmio-stat-label">Akurasi Custom CNN</div>
</div>
</div>
</div>
<div>
<p style="color:#4b564d; font-size:0.96rem; line-height:1.65; margin:0 0 14px 0;">
AgroSat AI membandingkan arsitektur <strong>Custom CNN</strong> dan <strong>MobileNetV2</strong> pada dataset EuroSAT untuk membantu pemetaan lahan produktif, sumber irigasi, serta konservasi ekosistem pertanian berkelanjutan.
</p>
<div class="farmio-btn-lime" style="padding:7px 8px 7px 16px; font-size:0.82rem;">
<span>10 Kelas EuroSAT</span>
<span class="farmio-btn-lime-circle" style="width:22px;height:22px;font-size:0.75rem;">✓</span>
</div>
</div>
</div>
<div class="farmio-features-grid">
<div class="farmio-feat-card">
<div class="farmio-feat-icon">⚡</div>
<div class="farmio-feat-title">Custom CNN Ringan</div>
<p class="farmio-feat-desc">4-blok konvolusi dengan ~652 ribu parameter, latensi cepat, dan akurasi uji 96.96%.</p>
</div>
<div class="farmio-feat-card lime">
<div class="farmio-feat-icon">🔍</div>
<div class="farmio-feat-title">MobileNetV2 &amp; Grad-CAM</div>
<p class="farmio-feat-desc">Transfer learning dengan peta panas Grad-CAM untuk melihat fokus visual model.</p>
</div>
<div class="farmio-feat-card">
<div class="farmio-feat-icon">🌱</div>
<div class="farmio-feat-title">Smart Farm Advisory</div>
<p class="farmio-feat-desc">Rekomendasi pengelolaan lahan otomatis berdasarkan kelas tutupan lahan terdeteksi.</p>
</div>
<div class="farmio-feat-card">
<div class="farmio-feat-icon">📊</div>
<div class="farmio-feat-title">Evaluasi Komprehensif</div>
<p class="farmio-feat-desc">Dilengkapi Confusion Matrix, F1-Score per kelas, dan kurva pelatihan lengkap.</p>
</div>
</div>"""

FOOTER_HTML = """<div class="farmio-footer">
<div>
<div style="font-weight:800; font-size:1.15rem;">🌿 AgroSat AI — EuroSAT Smart Farm</div>
<div class="farmio-footer-sub">Transform Your Farm with Modern Satellite AI &bull; Custom CNN &amp; MobileNetV2</div>
</div>
<div class="farmio-btn-lime">
<span>Ready for Inference</span>
<span class="farmio-btn-lime-circle">↗</span>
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
    gradcam_img = render_gradcam_overlay(resized_pil, heatmap)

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
        page_title="AgroSat AI — Smart Agriculture Land Cover Classification",
        page_icon="🌿",
        layout="wide",
    )
    st.markdown(FARMIO_CSS, unsafe_allow_html=True)

    class_names = load_json(SAVED_MODELS_DIR / "class_names.json", DEFAULT_CLASS_NAMES)
    farm_recommendations = load_json(SAVED_MODELS_DIR / "farm_recommendations.json", {})
    evaluation_summary = load_json(SAVED_MODELS_DIR / "evaluation_summary.json", {})

    with st.sidebar:
        st.markdown("### ⚙️ Pengaturan Model")
        mode_label = st.radio(
            "Pilih Arsitektur",
            options=["Keduanya (Custom CNN & MobileNetV2)", "Custom CNN", "MobileNetV2"],
            index=0,
        )
        mode_map = {
            "Keduanya (Custom CNN & MobileNetV2)": "both",
            "Custom CNN": "cnn",
            "MobileNetV2": "mobilenetv2",
        }
        mode = mode_map[mode_label]
        st.divider()
        st.markdown("### 🛰️ EuroSAT Sentinel-2")
        st.markdown(
            "- **Resolusi:** `96 x 96` px\n"
            "- **Total Citra:** 27.000 RGB\n"
            "- **Split:** 18.900 / 5.400 / 2.700"
        )

    st.html(HERO_HTML)
    st.html(INTRO_AND_CARDS_HTML)

    tab_pred, tab_eval = st.tabs(
        ["🔍 Klasifikasi & Grad-CAM", "📊 Evaluasi & Grafik Performa"]
    )

    with tab_pred:
        uploaded_file = st.file_uploader(
            "Unggah Citra Satelit Sentinel-2 (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is None:
            st.info("Unggah citra satelit di atas untuk melihat hasil prediksi Custom CNN, MobileNetV2, peta panas Grad-CAM, dan rekomendasi Smart Farm.")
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
            if mode in {"both", "cnn"}:
                predictions.append(
                    run_single_model_prediction("cnn", models["cnn"], resized_pil, img_batch, class_names)
                )
            if mode in {"both", "mobilenetv2"}:
                predictions.append(
                    run_single_model_prediction(
                        "mobilenetv2", models["mobilenetv2"], resized_pil, img_batch, class_names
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
                st.html(
                    f"""<div class="farmio-advisory-card">
<span class="farmio-advisory-pill">{advisory.get("kategori", "Tutupan Lahan")}</span>
<h3 style="margin: 2px 0 8px 0; color: #111812; font-weight: 800;">Kelas Terdeteksi: {primary_class}</h3>
<p style="color: #1c2818; margin: 0; font-size: 0.96rem; line-height: 1.55;">{advisory.get("rekomendasi", "")}</p>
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
                            caption=f"Grad-CAM Overlay — {pred['model_name']}",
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

    with tab_eval:
        if evaluation_summary:
            if "models" in evaluation_summary:
                with st.container(border=True):
                    st.markdown("**📈 Perbandingan Performa Model (Test Set)**")
                    st.dataframe(pd.DataFrame(evaluation_summary["models"]), use_container_width=True)

            if "per_class_f1" in evaluation_summary:
                with st.container(border=True):
                    st.markdown("**🎯 Perbandingan F1-Score per Kelas**")
                    st.dataframe(pd.DataFrame(evaluation_summary["per_class_f1"]), use_container_width=True)

        if PLOTS_DIR.exists():
            st.markdown("### 🖼️ Grafik Evaluasi & Exploratory Data Analysis")
            available_plots = [
                (fname, title)
                for fname, title in PLOT_TITLES.items()
                if (PLOTS_DIR / fname).exists()
            ]
            for i in range(0, len(available_plots), 2):
                row_cols = st.columns(2)
                for col, (fname, title) in zip(row_cols, available_plots[i : i + 2]):
                    with col:
                        with st.container(border=True):
                            st.markdown(f"**{title}**")
                            st.image(str(PLOTS_DIR / fname), use_container_width=True)

    st.html(FOOTER_HTML)


if __name__ == "__main__":
    main()
