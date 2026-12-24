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
        page_title="EuroSAT Farm Land Cover Classifier",
        page_icon="🛰️",
        layout="wide",
    )

    class_names = load_json(SAVED_MODELS_DIR / "class_names.json", DEFAULT_CLASS_NAMES)
    farm_recommendations = load_json(SAVED_MODELS_DIR / "farm_recommendations.json", {})
    evaluation_summary = load_json(SAVED_MODELS_DIR / "evaluation_summary.json", {})

    st.title("🛰️ Klasifikasi Citra Tutupan Lahan Satelit (EuroSAT)")
    st.caption(
        "Perbandingan **Custom CNN** dan **MobileNetV2** dengan **Grad-CAM** "
        "serta rekomendasi pengelolaan lahan bertema *Smart Farming*."
    )

    with st.sidebar:
        st.header("Pengaturan Inferensi")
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
        st.subheader("Informasi Dataset")
        st.markdown(
            "- **Dataset:** EuroSAT Sentinel-2 RGB (10 kelas)\n"
            "- **Ukuran Input:** `96 x 96` px\n"
            "- **Pembagian Data:** 18.900 train / 5.400 val / 2.700 test"
        )

    tab_pred, tab_eval = st.tabs(["🔍 Prediksi & Grad-CAM", "📊 Evaluasi & Grafik Model"])

    with tab_pred:
        uploaded_file = st.file_uploader(
            "Unggah citra satelit (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is None:
            st.info("Silakan unggah citra satelit untuk memulai klasifikasi dan visualisasi Grad-CAM.")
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
                st.subheader("Citra Input")
                st.image(display_original, caption="Citra (224x224 display)", use_container_width=True)
            with col_adv:
                st.subheader("Rekomendasi Pengelolaan Lahan (Farm)")
                st.success(f"**Kelas Utama:** {primary_class} — *{advisory.get('kategori', '-') }*")
                st.write(advisory.get("rekomendasi", ""))

            st.divider()
            cols = st.columns(len(predictions))
            for col, pred in zip(cols, predictions):
                with col:
                    st.subheader(pred["model_name"])
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Prediksi", pred["predicted_class"])
                    m2.metric("Confidence", f"{pred['confidence'] * 100:.2f}%")
                    m3.metric("Latensi", f"{pred['inference_ms']} ms")

                    st.image(
                        pred["gradcam_image"],
                        caption=f"Grad-CAM Overlay ({pred['model_name']})",
                        use_container_width=True,
                    )

                    st.markdown("**Top-3 Probabilitas:**")
                    for item in pred["top_k"]:
                        pct = item["probability"] * 100
                        st.write(f"{item['class_name']}: **{pct:.2f}%**")
                        st.progress(min(max(item["probability"], 0.0), 1.0))

    with tab_eval:
        if evaluation_summary:
            st.subheader("Perbandingan Performa Model (Test Set)")
            if "models" in evaluation_summary:
                st.dataframe(pd.DataFrame(evaluation_summary["models"]), use_container_width=True)

            if "per_class_f1" in evaluation_summary:
                st.subheader("Perbandingan F1-Score per Kelas")
                st.dataframe(pd.DataFrame(evaluation_summary["per_class_f1"]), use_container_width=True)

        if PLOTS_DIR.exists():
            st.subheader("Visualisasi Evaluasi & EDA")
            available_plots = [
                (fname, title)
                for fname, title in PLOT_TITLES.items()
                if (PLOTS_DIR / fname).exists()
            ]
            for i in range(0, len(available_plots), 2):
                row_cols = st.columns(2)
                for col, (fname, title) in zip(row_cols, available_plots[i : i + 2]):
                    with col:
                        st.image(str(PLOTS_DIR / fname), caption=title, use_container_width=True)


if __name__ == "__main__":
    main()
