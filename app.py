import base64
import io
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
SAVED_MODELS_DIR = RESULTS_DIR / "saved_models"
PLOTS_DIR = RESULTS_DIR / "plots"
SAMPLES_DIR = BASE_DIR / "static" / "samples"

IMG_SIZE = (96, 96)
DISPLAY_SIZE = (224, 224)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # Max 10 MB upload


def load_json(path: Path, default):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


class_names = load_json(
    SAVED_MODELS_DIR / "class_names.json",
    [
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
    ],
)
farm_recommendations = load_json(SAVED_MODELS_DIR / "farm_recommendations.json", {})
evaluation_summary = load_json(SAVED_MODELS_DIR / "evaluation_summary.json", {})


def resolve_model_path(primary_name: str, fallback_name: str) -> Path:
    p1 = SAVED_MODELS_DIR / primary_name
    if p1.exists():
        return p1
    p2 = SAVED_MODELS_DIR / fallback_name
    if p2.exists():
        return p2
    raise FileNotFoundError(f"Model tidak ditemukan di {SAVED_MODELS_DIR}: {primary_name} / {fallback_name}")


_models_cache = {}
_KERAS_COMPAT_DROP_KEYS = {
    "input_axes",
    "output_axes",
    "renorm",
    "renorm_clipping",
    "renorm_momentum",
    "quantization_config",
}


def _strip_compat_keys(obj):
    if isinstance(obj, dict):
        return {k: _strip_compat_keys(v) for k, v in obj.items() if k not in _KERAS_COMPAT_DROP_KEYS}
    if isinstance(obj, list):
        return [_strip_compat_keys(item) for item in obj]
    return obj


def load_keras_model_compat(model_path: Path) -> keras.Model:
    try:
        return keras.models.load_model(model_path, compile=False)
    except (TypeError, ValueError):
        # Kompatibilitas lintas versi Keras (mis. model disimpan di Keras 3.15+ Colab, dimuat di Keras 3.12 Python 3.10)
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


def get_models():
    if not _models_cache:
        cnn_path = resolve_model_path("custom_cnn_eurosat.keras", "custom_cnn_best.keras")
        mnv2_path = resolve_model_path("mobilenetv2_eurosat.keras", "mobilenetv2_best.keras")
        _models_cache["cnn"] = load_keras_model_compat(cnn_path)
        _models_cache["mobilenetv2"] = load_keras_model_compat(mnv2_path)
    return _models_cache


def get_jet_colormap():
    if hasattr(matplotlib, "colormaps"):
        return matplotlib.colormaps["jet"]
    return matplotlib.cm.get_cmap("jet")


def image_to_base64_png(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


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
    base_layer = next(l for l in model.layers if isinstance(l, keras.Model))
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


def render_gradcam_overlay(base_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> str:
    upscaled_base = base_img.resize(DISPLAY_SIZE, Image.BICUBIC)
    base_arr = np.asarray(upscaled_base, dtype=np.float32) / 255.0

    hm_uint8 = np.uint8(255 * np.clip(heatmap, 0.0, 1.0))
    hm_resized = np.asarray(
        Image.fromarray(hm_uint8).resize(DISPLAY_SIZE, Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    jet = get_jet_colormap()(hm_resized)[:, :, :3]
    superimposed = np.clip((1.0 - alpha) * base_arr + alpha * jet, 0.0, 1.0)
    out_img = Image.fromarray(np.uint8(superimposed * 255))
    return image_to_base64_png(out_img)


def run_single_model_prediction(model_key: str, model: keras.Model, resized_pil: Image.Image, img_batch: tf.Tensor):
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
    gradcam_b64 = render_gradcam_overlay(resized_pil, heatmap)

    return {
        "model_key": model_key,
        "model_name": model_label,
        "predicted_class": pred_class,
        "confidence": confidence,
        "inference_ms": round(elapsed_ms, 2),
        "top_k": top_k,
        "gradcam_image": gradcam_b64,
    }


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


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    try:
        models = get_models()
        loaded = list(models.keys())
    except Exception as exc:
        return jsonify({"status": "error", "detail": str(exc)}), 500
    return jsonify({
        "status": "ok",
        "tensorflow_version": tf.__version__,
        "loaded_models": loaded,
        "num_classes": len(class_names),
    })


@app.route("/api/evaluation")
def get_evaluation():
    plots = []
    if PLOTS_DIR.exists():
        for fname, title in PLOT_TITLES.items():
            if (PLOTS_DIR / fname).exists():
                plots.append({"filename": fname, "title": title, "url": f"/results/plots/{fname}"})
    return jsonify({
        "summary": evaluation_summary,
        "farm_recommendations": farm_recommendations,
        "plots": plots,
    })


@app.route("/results/plots/<path:filename>")
def serve_plot(filename):
    return send_from_directory(PLOTS_DIR, filename)


@app.route("/api/samples")
def list_samples():
    samples = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                label = p.stem.replace("_", " ")
                samples.append({
                    "filename": p.name,
                    "label": label,
                    "url": f"/static/samples/{p.name}",
                })
    return jsonify({"samples": samples})


@app.route("/api/predict", methods=["POST"])
def predict():
    mode = request.form.get("mode", "both").lower()
    pil_img = None

    if "file" in request.files and request.files["file"].filename:
        try:
            pil_img = Image.open(request.files["file"].stream)
        except Exception:
            return jsonify({"error": "File bukan citra yang valid (.jpg / .png)."}), 400
    elif request.form.get("sample_name"):
        sample_name = os.path.basename(request.form.get("sample_name"))
        sample_path = SAMPLES_DIR / sample_name
        if not sample_path.exists():
            return jsonify({"error": f"Sampel tidak ditemukan: {sample_name}"}), 404
        pil_img = Image.open(sample_path)
    else:
        return jsonify({"error": "Harap unggah citra atau pilih sampel uji terlebih dahulu."}), 400

    try:
        models = get_models()
        resized_pil, img_batch = preprocess_pil_image(pil_img)
        original_b64 = image_to_base64_png(resized_pil.resize(DISPLAY_SIZE, Image.BICUBIC))

        predictions = []
        if mode in {"both", "cnn"}:
            predictions.append(run_single_model_prediction("cnn", models["cnn"], resized_pil, img_batch))
        if mode in {"both", "mobilenetv2"}:
            predictions.append(run_single_model_prediction("mobilenetv2", models["mobilenetv2"], resized_pil, img_batch))

        if not predictions:
            return jsonify({"error": f"Mode model tidak dikenali: {mode}"}), 400

        primary_class = predictions[0]["predicted_class"]
        advisory = farm_recommendations.get(
            primary_class,
            {"kategori": "Tutupan Lahan", "rekomendasi": "Belum ada catatan rekomendasi untuk kelas ini."},
        )

        return jsonify({
            "original_image": original_b64,
            "primary_class": primary_class,
            "farm_advisory": advisory,
            "predictions": predictions,
        })
    except Exception as exc:
        return jsonify({"error": f"Kesalahan saat inferensi: {str(exc)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
