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

AGROSAT_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
<style>
  html, body, [class*="css"], .stApp {
    font-family: "Plus Jakarta Sans", "Segoe UI", system-ui, -apple-system, sans-serif !important;
    background-color: #eef2ef !important;
    color: #161d18 !important;
  }

  .block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1380px !important;
  }

  section[data-testid="stSidebar"] {
    background-color: #ffffff !important;
    border-right: 1px solid #e5eae6 !important;
  }

  /* Header Bar */
  .agrosat-header {
    background: #ffffff;
    border: 1px solid #e5eae6;
    border-radius: 18px;
    padding: 16px 22px;
    box-shadow: 0 6px 20px rgba(19, 44, 30, 0.045);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 16px;
  }
  .agrosat-brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .agrosat-logo {
    width: 44px;
    height: 44px;
    border-radius: 14px;
    background: #f1f7f3;
    border: 1px solid #dce9e0;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .agrosat-title {
    font-size: 1.25rem;
    font-weight: 800;
    color: #161d18;
    margin: 0;
    line-height: 1.2;
  }
  .agrosat-subtitle {
    font-size: 0.85rem;
    color: #4e5b52;
    margin: 2px 0 0 0;
  }
  .agrosat-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #e6f4ea;
    color: #135d3b;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 7px 14px;
    border-radius: 999px;
    border: 1px solid #cbe7d3;
  }
  .agrosat-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #278556;
    display: inline-block;
  }

  /* Hero Map Banner */
  .map-hero-banner {
    position: relative;
    border-radius: 18px;
    overflow: hidden;
    border: 1px solid #e5eae6;
    box-shadow: 0 6px 20px rgba(19, 44, 30, 0.045);
    height: 250px;
    margin-bottom: 16px;
    background: #4f772d;
  }
  .map-hero-banner svg.aerial-svg {
    width: 100%;
    height: 100%;
    display: block;
  }
  .map-hero-overlay {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    color: #ffffff;
    background: rgba(19, 44, 30, 0.18);
    padding: 16px;
  }
  .map-hero-overlay .zone-title {
    font-size: 1.35rem;
    font-weight: 800;
    text-shadow: 0 2px 10px rgba(0,0,0,0.35);
    margin-top: 6px;
  }
  .map-hero-overlay .zone-sub {
    font-size: 0.88rem;
    opacity: 0.95;
    text-shadow: 0 1px 6px rgba(0,0,0,0.35);
    margin-top: 2px;
  }

  /* Cards */
  .agrosat-card {
    background: #ffffff;
    border: 1px solid #e5eae6;
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 6px 20px rgba(19, 44, 30, 0.045);
    margin-bottom: 14px;
  }
  .agrosat-card-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #135d3b;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .advisory-badge {
    display: inline-block;
    background: #e6f4ea;
    color: #135d3b;
    font-weight: 700;
    font-size: 0.78rem;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 8px;
  }
  .prob-row {
    margin-bottom: 8px;
  }
  .prob-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    font-weight: 600;
    color: #161d18;
    margin-bottom: 3px;
  }
  .prob-track {
    width: 100%;
    height: 8px;
    background: #eef2ef;
    border-radius: 999px;
    overflow: hidden;
  }
  .prob-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #135d3b, #52b765);
  }

  /* File uploader styling */
  [data-testid="stFileUploader"] {
    background: #ffffff;
    border: 1.5px dashed #8fd460;
    border-radius: 18px;
    padding: 10px 14px;
    box-shadow: 0 6px 20px rgba(19, 44, 30, 0.045);
  }

  /* Tabs styling */
  .stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #ffffff;
    padding: 6px;
    border-radius: 14px;
    border: 1px solid #e5eae6;
    box-shadow: 0 4px 12px rgba(19, 44, 30, 0.03);
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 8px 16px;
    font-weight: 600;
    color: #4e5b52;
  }
  .stTabs [aria-selected="true"] {
    background-color: #e6f4ea !important;
    color: #135d3b !important;
  }
</style>
"""

AERIAL_HERO_HTML = """
<div class="map-hero-banner">
  <svg class="aerial-svg" viewBox="0 0 900 460" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
    <defs>
      <linearGradient id="fieldA" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#87a93b" />
        <stop offset="100%" stop-color="#5d8428" />
      </linearGradient>
      <linearGradient id="fieldB" x1="0" y1="1" x2="1" y2="0">
        <stop offset="0%" stop-color="#4e7929" />
        <stop offset="100%" stop-color="#7fa43c" />
      </linearGradient>
      <linearGradient id="fieldC" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#2c5f2d" />
        <stop offset="100%" stop-color="#497d36" />
      </linearGradient>
      <radialGradient id="thermalGlow1" cx="50%" cy="45%" r="48%">
        <stop offset="0%" stop-color="#f95716" stop-opacity="0.88" />
        <stop offset="52%" stop-color="#f59e0b" stop-opacity="0.48" />
        <stop offset="100%" stop-color="#f59e0b" stop-opacity="0" />
      </radialGradient>
      <radialGradient id="thermalGlow2" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="#ea580c" stop-opacity="0.72" />
        <stop offset="100%" stop-color="#ea580c" stop-opacity="0" />
      </radialGradient>
      <pattern id="cropRows" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(26)">
        <line x1="0" y1="0" x2="0" y2="14" stroke="rgba(255,255,255,0.08)" stroke-width="3" />
      </pattern>
    </defs>
    <rect width="900" height="460" fill="#4f772d" />
    <polygon points="0,0 380,0 260,210 0,180" fill="url(#fieldA)" />
    <polygon points="390,0 900,0 900,190 540,140 275,205" fill="url(#fieldB)" />
    <polygon points="0,190 250,220 120,460 0,460" fill="#6d9333" />
    <polygon points="560,150 900,200 900,460 470,460" fill="url(#fieldC)" />
    <rect width="900" height="460" fill="url(#cropRows)" />
    <path d="M0,185 L265,212 L555,145 L900,196" fill="none" stroke="#99b664" stroke-width="5" opacity="0.7" />
    <path d="M265,212 L115,460" fill="none" stroke="#99b664" stroke-width="5" opacity="0.7" />
    <path d="M555,145 L465,460" fill="none" stroke="#85a654" stroke-width="4" opacity="0.7" />
    <path d="M135,280 C165,215 290,155 445,150 C520,148 565,180 545,255 C525,335 455,410 330,420 C210,430 110,360 135,280 Z"
          fill="#5b842b" stroke="#ffffff" stroke-width="2.5" stroke-dasharray="6 5" opacity="0.95" />
    <ellipse cx="365" cy="245" rx="145" ry="95" fill="url(#thermalGlow1)" />
    <ellipse cx="220" cy="365" rx="75" ry="52" fill="url(#thermalGlow2)" />
  </svg>
  <div class="map-hero-overlay">
    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M12 22v-9" />
      <path d="M12 13c-3.5 0-6-2.5-6-6 3.5 0 6 2.5 6 6Z" />
      <path d="M12 13c3.5 0 6-2.5 6-6-3.5 0-6 2.5-6 6Z" />
    </svg>
    <div class="zone-title">Zone EuroSAT — Smart Farm Monitoring</div>
    <div class="zone-sub">Unggah citra satelit Sentinel-2 di bawah untuk melihat klasifikasi &amp; peta panas Grad-CAM</div>
  </div>
</div>
"""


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


def render_top_header():
    st.markdown(
        """
        <div class="agrosat-header">
          <div class="agrosat-brand">
            <div class="agrosat-logo">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                <path d="M13 2L4 13h7l-1 9 10-12h-7l0-8z" fill="#136f45" />
                <path d="M13 2L13 10h7L10 22" fill="#52b765" opacity="0.55" />
              </svg>
            </div>
            <div>
              <div class="agrosat-title">AgroSat AI — Pemantauan Lahan Satelit EuroSAT</div>
              <div class="agrosat-subtitle">
                Klasifikasi Tutupan Lahan Sentinel-2 (Custom CNN vs MobileNetV2) + Explainable AI (Grad-CAM)
              </div>
            </div>
          </div>
          <div class="agrosat-pill">
            <span class="agrosat-dot"></span>
            Smart Farm &bull; 10 Kelas EuroSAT
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="AgroSat AI — Pemantauan Lahan Satelit EuroSAT (CNN & MobileNetV2)",
        page_icon="🌿",
        layout="wide",
    )
    st.markdown(AGROSAT_CSS, unsafe_allow_html=True)

    class_names = load_json(SAVED_MODELS_DIR / "class_names.json", DEFAULT_CLASS_NAMES)
    farm_recommendations = load_json(SAVED_MODELS_DIR / "farm_recommendations.json", {})
    evaluation_summary = load_json(SAVED_MODELS_DIR / "evaluation_summary.json", {})

    render_top_header()

    with st.sidebar:
        st.markdown("### ⚙️ Pengaturan Inferensi")
        mode_label = st.radio(
            "Pilih Model",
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
        st.markdown("### 🛰️ Ringkasan Dataset")
        st.markdown(
            "- **Dataset:** EuroSAT Sentinel-2 RGB\n"
            "- **Jumlah Kelas:** 10 tutupan lahan\n"
            "- **Resolusi Input:** `96 x 96` px\n"
            "- **Split:** 18.900 train / 5.400 val / 2.700 test"
        )
        st.divider()
        st.markdown("### 🌱 Kelas Pertanian & Ekologi")
        st.caption(
            "AnnualCrop, PermanentCrop, Pasture, HerbaceousVegetation, "
            "Forest, River, SeaLake, Residential, Industrial, Highway"
        )

    tab_pred, tab_eval, tab_about = st.tabs(
        [
            "🗺️ Peta & Klasifikasi Lahan",
            "📊 Perbandingan & Evaluasi Model",
            "📄 Metodologi & Info Modul",
        ]
    )

    with tab_pred:
        if "uploaded_flag" not in st.session_state:
            st.session_state["uploaded_flag"] = False

        uploaded_file = st.file_uploader(
            "Unggah Citra Satelit (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is None:
            st.markdown(AERIAL_HERO_HTML, unsafe_allow_html=True)
            col_i1, col_i2, col_i3 = st.columns(3)
            with col_i1:
                st.markdown(
                    '<div class="agrosat-card"><div class="agrosat-card-title">1. Unggah Citra</div>'
                    "Pilih citra satelit EuroSAT atau citra tutupan lahan berformat JPG/PNG.</div>",
                    unsafe_allow_html=True,
                )
            with col_i2:
                st.markdown(
                    '<div class="agrosat-card"><div class="agrosat-card-title">2. Bandingkan Model</div>'
                    "Custom CNN dan MobileNetV2 memprediksi kelas beserta skor keyakinan &amp; latensi.</div>",
                    unsafe_allow_html=True,
                )
            with col_i3:
                st.markdown(
                    '<div class="agrosat-card"><div class="agrosat-card-title">3. Grad-CAM &amp; Farm Advisory</div>'
                    "Lihat area citra yang paling memengaruhi keputusan model dan rekomendasi lahan.</div>",
                    unsafe_allow_html=True,
                )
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
                st.markdown(
                    '<div class="agrosat-card"><div class="agrosat-card-title">🛰️ Citra Input</div>',
                    unsafe_allow_html=True,
                )
                st.image(display_original, caption="Resolusi pratinjau 224x224 px", use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with col_adv:
                st.markdown(
                    f"""
                    <div class="agrosat-card">
                      <div class="agrosat-card-title">🌱 Rekomendasi Pengelolaan Lahan (Smart Farm)</div>
                      <span class="advisory-badge">{advisory.get("kategori", "Tutupan Lahan")}</span>
                      <h3 style="margin: 2px 0 8px 0; color: #161d18;">Kelas Terdeteksi: {primary_class}</h3>
                      <p style="color: #4e5b52; margin: 0; font-size: 0.96rem;">
                        {advisory.get("rekomendasi", "")}
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            cols = st.columns(len(predictions))
            for col, pred in zip(cols, predictions):
                with col:
                    st.markdown(
                        f'<div class="agrosat-card"><div class="agrosat-card-title">🤖 {pred["model_name"]}</div>',
                        unsafe_allow_html=True,
                    )
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Prediksi", pred["predicted_class"])
                    m2.metric("Confidence", f"{pred['confidence'] * 100:.2f}%")
                    m3.metric("Latensi", f"{pred['inference_ms']} ms")

                    st.image(
                        pred["gradcam_image"],
                        caption=f"Grad-CAM Overlay — {pred['model_name']}",
                        use_container_width=True,
                    )

                    probs_html = "<div style='margin-top:8px;'><strong>Top-3 Probabilitas:</strong></div>"
                    for item in pred["top_k"]:
                        pct = item["probability"] * 100
                        probs_html += f"""
                        <div class="prob-row">
                          <div class="prob-label">
                            <span>{item['class_name']}</span>
                            <span>{pct:.2f}%</span>
                          </div>
                          <div class="prob-track">
                            <div class="prob-fill" style="width: {min(max(pct, 0.0), 100.0):.2f}%;"></div>
                          </div>
                        </div>
                        """
                    st.markdown(probs_html + "</div>", unsafe_allow_html=True)

    with tab_eval:
        if evaluation_summary:
            if "models" in evaluation_summary:
                st.markdown(
                    '<div class="agrosat-card"><div class="agrosat-card-title">📈 Perbandingan Performa Model (Test Set)</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(pd.DataFrame(evaluation_summary["models"]), use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            if "per_class_f1" in evaluation_summary:
                st.markdown(
                    '<div class="agrosat-card"><div class="agrosat-card-title">🎯 Perbandingan F1-Score per Kelas</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(pd.DataFrame(evaluation_summary["per_class_f1"]), use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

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
                        st.markdown(
                            f'<div class="agrosat-card"><div class="agrosat-card-title">{title}</div>',
                            unsafe_allow_html=True,
                        )
                        st.image(str(PLOTS_DIR / fname), use_container_width=True)
                        st.markdown("</div>", unsafe_allow_html=True)

    with tab_about:
        st.markdown(
            """
            <div class="agrosat-card">
              <div class="agrosat-card-title">📄 Metodologi &amp; Informasi Proyek</div>
              <p style="color:#4e5b52;">
                <strong>AgroSat AI</strong> membandingkan dua arsitektur Deep Learning untuk klasifikasi
                tutupan lahan pada dataset <strong>EuroSAT (Sentinel-2 RGB)</strong> yang terdiri dari
                27.000 citra dan 10 kelas tutupan lahan:
              </p>
              <ul style="color:#4e5b52; margin-left: 18px;">
                <li><strong>Custom CNN:</strong> Arsitektur konvolusi kustom 4-blok yang ringan (~652 ribu parameter) dan cepat saat inferensi.</li>
                <li><strong>MobileNetV2:</strong> Transfer learning berbasis <em>depthwise separable convolutions</em> (~2,58 juta parameter).</li>
                <li><strong>Explainable AI (Grad-CAM):</strong> Memvisualisasikan area citra yang paling berkontribusi terhadap prediksi kelas lahan.</li>
                <li><strong>Smart Farm Advisory:</strong> Memberikan rekomendasi pengelolaan lahan pertanian dan konservasi berdasarkan hasil klasifikasi.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
