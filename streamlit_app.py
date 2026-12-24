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

APP_CSS = """<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
<style>
@keyframes fadeInUp {
from { opacity: 0; transform: translateY(18px); }
to { opacity: 1; transform: translateY(0); }
}
@keyframes floatSlow {
0%, 100% { transform: translateY(0px); }
50% { transform: translateY(-6px); }
}
@keyframes pulseDot {
0%, 100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(200, 241, 105, 0.7); }
50% { transform: scale(1.15); box-shadow: 0 0 0 8px rgba(200, 241, 105, 0); }
}
@keyframes scanSweep {
0% { transform: translateX(-100%); }
100% { transform: translateX(220%); }
}
@keyframes growBar {
from { width: 0%; }
}
html, body, [class*="css"], .stApp {
font-family: "Plus Jakarta Sans", "Segoe UI", system-ui, -apple-system, sans-serif !important;
background-color: #fafcf9 !important;
background-image: radial-gradient(#d7e4d1 1.1px, transparent 1.1px) !important;
background-size: 26px 26px !important;
color: #111812 !important;
}
.block-container {
padding-top: 1rem !important;
padding-bottom: 0 !important;
max-width: 1320px !important;
}
section[data-testid="stSidebar"] {
background-color: #f4f7f2 !important;
border-right: 1px solid #e2eadf !important;
}
[data-testid="stVerticalBlockBorderWrapper"] {
background-color: rgba(255, 255, 255, 0.94) !important;
backdrop-filter: blur(8px);
border: 1px solid #e2eadf !important;
border-radius: 22px !important;
padding: 18px 20px !important;
box-shadow: 0 8px 24px rgba(17, 24, 18, 0.04) !important;
transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease, border-color 0.28s ease !important;
animation: fadeInUp 0.55s ease both;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
transform: translateY(-4px);
box-shadow: 0 16px 34px rgba(19, 93, 59, 0.09) !important;
border-color: #a3e635 !important;
}
/* Interactive Buttons */
div.stButton > button {
border-radius: 999px !important;
font-weight: 700 !important;
font-size: 0.86rem !important;
padding: 0.52rem 1.2rem !important;
border: 1px solid #dce6d8 !important;
background: #ffffff !important;
color: #111812 !important;
transition: all 0.24s cubic-bezier(0.22, 1, 0.36, 1) !important;
box-shadow: 0 2px 8px rgba(17, 24, 18, 0.04) !important;
}
div.stButton > button:hover {
transform: translateY(-2px) scale(1.02) !important;
border-color: #84cc16 !important;
background: #f2fce2 !important;
color: #111812 !important;
box-shadow: 0 8px 20px rgba(132, 204, 22, 0.22) !important;
}
div.stButton > button[kind="primary"] {
background: #c8f169 !important;
color: #111812 !important;
border: 1px solid #a3e635 !important;
}
div.stButton > button[kind="primary"]:hover {
background: #b7ea47 !important;
box-shadow: 0 10px 24px rgba(163, 230, 53, 0.35) !important;
}
/* Hero Satellite Farmland Banner */
.sat-hero {
position: relative;
border-radius: 28px;
overflow: hidden;
min-height: 350px;
background: linear-gradient(135deg, #0b2216 0%, #164429 48%, #2e6b29 100%);
color: #ffffff;
padding: 28px 34px;
margin: 10px 0 22px 0;
display: flex;
flex-direction: column;
justify-content: space-between;
box-shadow: 0 20px 46px rgba(11, 34, 22, 0.18);
animation: fadeInUp 0.55s ease both;
}
.sat-hero-svg {
position: absolute;
inset: 0;
width: 100%;
height: 100%;
opacity: 0.42;
pointer-events: none;
}
.sat-scan-line {
position: absolute;
top: 0;
bottom: 0;
width: 35%;
background: linear-gradient(90deg, transparent, rgba(200, 241, 105, 0.14), transparent);
animation: scanSweep 6s linear infinite;
pointer-events: none;
}
.sat-hero-top {
position: relative;
z-index: 2;
display: flex;
align-items: center;
justify-content: space-between;
flex-wrap: wrap;
gap: 12px;
}
.sat-badge {
display: inline-flex;
align-items: center;
gap: 8px;
background: rgba(255, 255, 255, 0.14);
backdrop-filter: blur(10px);
border: 1px solid rgba(255, 255, 255, 0.24);
padding: 6px 14px;
border-radius: 999px;
font-size: 0.8rem;
font-weight: 600;
color: #ffffff;
}
.sat-dot {
width: 8px;
height: 8px;
border-radius: 50%;
background: #c8f169;
animation: pulseDot 2.2s infinite;
}
.sat-hero-body {
position: relative;
z-index: 2;
display: flex;
align-items: flex-end;
justify-content: space-between;
flex-wrap: wrap;
gap: 24px;
margin-top: 22px;
}
.sat-hero-h1 {
font-size: 2.35rem;
font-weight: 800;
line-height: 1.12;
letter-spacing: -0.03em;
margin: 0 0 12px 0;
color: #ffffff;
max-width: 630px;
}
.sat-hero-p {
font-size: 0.96rem;
line-height: 1.6;
color: rgba(255, 255, 255, 0.88);
margin: 0;
max-width: 580px;
}
.sat-glass-card {
background: rgba(11, 24, 16, 0.6);
backdrop-filter: blur(12px);
border: 1px solid rgba(200, 241, 105, 0.35);
border-radius: 20px;
padding: 16px 20px;
min-width: 250px;
max-width: 300px;
color: #ffffff;
animation: floatSlow 4.5s ease-in-out infinite;
}
.sat-glass-tag {
display: inline-block;
background: #c8f169;
color: #111812;
font-size: 0.72rem;
font-weight: 800;
padding: 3px 10px;
border-radius: 999px;
margin-bottom: 8px;
}
/* Intro & Feature Cards */
.intro-grid {
display: grid;
grid-template-columns: 1.1fr 1fr;
gap: 26px;
align-items: center;
margin: 12px 0 22px 0;
animation: fadeInUp 0.65s ease both;
}
.stats-row {
display: flex;
gap: 28px;
flex-wrap: wrap;
margin-top: 14px;
}
.stat-num {
font-size: 1.7rem;
font-weight: 800;
color: #111812;
line-height: 1.1;
}
.stat-label {
font-size: 0.8rem;
color: #556358;
}
.features-grid {
display: grid;
grid-template-columns: repeat(4, 1fr);
gap: 16px;
margin-bottom: 24px;
}
.feat-card {
background: rgba(255, 255, 255, 0.94);
border: 1px solid #e2eadf;
border-radius: 22px;
padding: 20px;
transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease, border-color 0.28s ease;
animation: fadeInUp 0.7s ease both;
}
.feat-card:hover {
transform: translateY(-6px);
box-shadow: 0 16px 32px rgba(19, 93, 59, 0.1);
border-color: #a3e635;
}
.feat-card.lime {
background: #c8f169;
border-color: #b2e246;
}
.feat-icon {
width: 38px;
height: 38px;
border-radius: 12px;
background: #f2f6ef;
display: flex;
align-items: center;
justify-content: center;
font-size: 1.15rem;
margin-bottom: 12px;
}
.feat-card.lime .feat-icon {
background: rgba(17, 24, 18, 0.1);
}
.feat-title {
font-size: 1rem;
font-weight: 700;
color: #111812;
margin-bottom: 6px;
}
.feat-desc {
font-size: 0.84rem;
line-height: 1.5;
color: #4b564d;
margin: 0;
}
.feat-card.lime .feat-desc {
color: #1b2717;
}
.advisory-card {
background: linear-gradient(135deg, #c8f169 0%, #ddf89a 100%);
border-radius: 22px;
padding: 22px 24px;
color: #111812;
box-shadow: 0 10px 26px rgba(163, 230, 53, 0.22);
animation: fadeInUp 0.45s ease both;
}
.advisory-pill {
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
background: linear-gradient(90deg, #135d3b, #84cc16);
animation: growBar 0.8s cubic-bezier(0.22, 1, 0.36, 1) both;
}
[data-testid="stFileUploader"] {
background: rgba(255, 255, 255, 0.96);
border: 2px dashed #84cc16;
border-radius: 22px;
padding: 14px 18px;
transition: border-color 0.25s ease, box-shadow 0.25s ease;
}
[data-testid="stFileUploader"]:hover {
border-color: #135d3b;
box-shadow: 0 10px 24px rgba(132, 204, 22, 0.14);
}
.sat-footer {
background: #111812;
color: #ffffff;
border-radius: 24px 24px 0 0;
padding: 26px 32px;
margin-top: 34px;
display: flex;
justify-content: space-between;
align-items: center;
flex-wrap: wrap;
gap: 16px;
}
@media (max-width: 960px) {
.intro-grid, .features-grid {
grid-template-columns: repeat(2, 1fr) !important;
}
}
@media (max-width: 640px) {
.intro-grid, .features-grid {
grid-template-columns: 1fr !important;
}
.sat-hero {
padding: 20px;
min-height: 290px;
}
.sat-hero-h1 {
font-size: 1.6rem !important;
}
}
</style>"""

HERO_HTML = """<div class="sat-hero">
<svg class="sat-hero-svg" viewBox="0 0 1200 420" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
<defs>
<linearGradient id="fg1" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#84cc16" stop-opacity="0.55"/><stop offset="100%" stop-color="#14532d" stop-opacity="0.1"/></linearGradient>
<pattern id="satGrid" width="44" height="44" patternUnits="userSpaceOnUse"><path d="M 44 0 L 0 0 0 44" fill="none" stroke="rgba(255,255,255,0.14)" stroke-width="1"/></pattern>
</defs>
<rect width="1200" height="420" fill="url(#satGrid)"/>
<polygon points="0,420 0,250 280,190 540,260 880,170 1200,230 1200,420" fill="url(#fg1)"/>
<path d="M0,290 Q320,210 640,275 T1200,235" fill="none" stroke="rgba(200,241,105,0.45)" stroke-width="2.5" stroke-dasharray="8 6"/>
<circle cx="910" cy="145" r="140" fill="none" stroke="rgba(200,241,105,0.28)" stroke-width="1.5"/>
<circle cx="910" cy="145" r="85" fill="none" stroke="rgba(200,241,105,0.4)" stroke-width="1.5" stroke-dasharray="4 4"/>
</svg>
<div class="sat-scan-line"></div>
<div class="sat-hero-top">
<div class="sat-badge"><span class="sat-dot"></span> AgroSat AI &bull; EuroSAT Sentinel-2</div>
<div class="sat-badge">Custom CNN + MobileNetV2 Unified</div>
</div>
<div class="sat-hero-body">
<div>
<h1 class="sat-hero-h1">Smart Satellite AI Driving Precision Agriculture</h1>
<p class="sat-hero-p">Platform terpadu untuk klasifikasi tutupan lahan satelit Sentinel-2 menggunakan Custom CNN dan MobileNetV2, dilengkapi peta panas Grad-CAM serta rekomendasi pengelolaan lahan Smart Farm.</p>
</div>
<div class="sat-glass-card">
<div class="sat-glass-tag">Explainable AI</div>
<div style="font-weight:700; font-size:0.98rem; margin-bottom:4px;">Dual-Model + Grad-CAM</div>
<div style="font-size:0.82rem; color:rgba(255,255,255,0.84); line-height:1.45;">Bandingkan prediksi kedua model secara bersamaan lengkap dengan intensitas heatmap interaktif.</div>
</div>
</div>
</div>"""

INTRO_AND_CARDS_HTML = """<div class="intro-grid">
<div>
<h2 style="font-size:1.8rem; font-weight:800; letter-spacing:-0.025em; margin:0; color:#111812;">Empowering Farmers with Satellite AI</h2>
<div class="stats-row">
<div><div class="stat-num">27.000+</div><div class="stat-label">Citra Sentinel-2</div></div>
<div><div class="stat-num">10 Kelas</div><div class="stat-label">Tutupan Lahan</div></div>
<div><div class="stat-num">96.96%</div><div class="stat-label">Akurasi Custom CNN</div></div>
</div>
</div>
<div>
<p style="color:#4b564d; font-size:0.95rem; line-height:1.65; margin:0;">
Semua model kini tergabung dalam satu aplikasi web interaktif: unggah citra satelit sekali untuk mendapatkan prediksi gabungan <strong>Custom CNN</strong> &amp; <strong>MobileNetV2</strong>, peta fokus <strong>Grad-CAM</strong>, dan rekomendasi <strong>Smart Farm</strong>.
</p>
</div>
</div>
<div class="features-grid">
<div class="feat-card">
<div class="feat-icon">⚡</div>
<div class="feat-title">Custom CNN (96.96%)</div>
<p class="feat-desc">Arsitektur 4-blok ringan (~652K parameter) dengan inferensi cepat untuk klasifikasi lahan.</p>
</div>
<div class="feat-card lime">
<div class="feat-icon">🔍</div>
<div class="feat-title">MobileNetV2 &amp; Grad-CAM</div>
<p class="feat-desc">Transfer learning dengan visualisasi heatmap interaktif untuk melihat fokus keputusan AI.</p>
</div>
<div class="feat-card">
<div class="feat-icon">🌱</div>
<div class="feat-title">Smart Farm Advisory</div>
<p class="feat-desc">Rekomendasi praktis pengelolaan pertanian, irigasi, dan konservasi secara otomatis.</p>
</div>
<div class="feat-card">
<div class="feat-icon">📊</div>
<div class="feat-title">Evaluasi &amp; EDA Lengkap</div>
<p class="feat-desc">Confusion Matrix, F1-Score per kelas, dan kurva pelatihan dalam satu dashboard.</p>
</div>
</div>"""

FOOTER_HTML = """<div class="sat-footer">
<div>
<div style="font-weight:800; font-size:1.1rem;">🌿 AgroSat AI — EuroSAT Smart Farm</div>
<div style="color:#9ca89e; font-size:0.83rem; margin-top:4px;">Unified Custom CNN &amp; MobileNetV2 &bull; Sentinel-2 Land Cover Classification</div>
</div>
<div style="background:#c8f169; color:#111812; font-weight:700; font-size:0.82rem; padding:7px 16px; border-radius:999px;">
10 Kelas Tutupan Lahan &bull; Grad-CAM Aktif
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
        page_title="AgroSat AI — Smart Satellite Land Cover Classification",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)

    if "active_section" not in st.session_state:
        st.session_state["active_section"] = "predict"
    if "selected_class" not in st.session_state:
        st.session_state["selected_class"] = "AnnualCrop"

    class_names = load_json(SAVED_MODELS_DIR / "class_names.json", DEFAULT_CLASS_NAMES)
    farm_recommendations = load_json(SAVED_MODELS_DIR / "farm_recommendations.json", {})
    evaluation_summary = load_json(SAVED_MODELS_DIR / "evaluation_summary.json", {})

    # Interactive Top Navigation Bar (All buttons clickable!)
    nav_cols = st.columns([1.4, 1, 1, 1, 1])
    with nav_cols[0]:
        st.markdown("### 🌿 AgroSat AI")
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

    st.html(HERO_HTML)

    # Interactive Quick Action CTA Buttons right below Hero
    cta_cols = st.columns([1.2, 1.2, 2.6])
    with cta_cols[0]:
        if st.button("🚀 Mulai Klasifikasi Citra ↗", type="primary", use_container_width=True):
            st.session_state["active_section"] = "predict"
            st.rerun()
    with cta_cols[1]:
        if st.button("📈 Lihat Performa Model ↗", use_container_width=True):
            st.session_state["active_section"] = "eval"
            st.rerun()

    st.html(INTRO_AND_CARDS_HTML)

    section = st.session_state["active_section"]

    if section == "predict":
        st.markdown("## 🔍 Klasifikasi Terpadu (Custom CNN & MobileNetV2)")
        ctrl1, ctrl2 = st.columns([1.5, 1])
        with ctrl1:
            mode_choice = st.radio(
                "Tampilan Model",
                options=["Gabungan (Custom CNN + MobileNetV2)", "Custom CNN Saja", "MobileNetV2 Saja"],
                horizontal=True,
            )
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
            st.info("Unggah citra satelit di atas untuk menjalankan Custom CNN dan MobileNetV2 secara bersamaan dalam satu tampilan interaktif.")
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
                            f"⚖️ Perbedaan prediksi: Custom CNN memilih **{predictions[0]['predicted_class']}**, "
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
        st.markdown("## 📊 Evaluasi & Perbandingan Performa Model")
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
        st.markdown("## 🌱 Eksplorasi 10 Kelas Tutupan Lahan EuroSAT")
        st.caption("Klik salah satu tombol kelas di bawah untuk melihat kategori Smart Farm, rekomendasi pengelolaan, dan skor F1 kedua model.")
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
        st.markdown("## ❓ Pertanyaan Umum & Metodologi")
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

    st.html(FOOTER_HTML)


if __name__ == "__main__":
    main()
