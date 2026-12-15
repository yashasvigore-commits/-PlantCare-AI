import os, json
from datetime import datetime
from flask import Flask, render_template, request
from PIL import Image
import numpy as np
import tensorflow as tf

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
MODEL_PATH = os.environ.get("MODEL_PATH", "weighted_finetuned_mobilenetv2.keras")
CONFIG_PATH = os.environ.get("CONFIG_PATH", "final_model_config.json")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

CATEGORIES = config["output_categories"]
THRESHOLDS = config["decision_thresholds"]
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# Temporary in-memory history. It resets whenever the Colab runtime restarts.
history = []

def prepare_image(file_storage):
    image = Image.open(file_storage.stream).convert("RGB")
    image = image.resize((224, 224))
    array = np.asarray(image, dtype=np.float32)
    array = (array / 127.5) - 1.0
    return np.expand_dims(array, axis=0)

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", history_count=len(history))

@app.route("/predict", methods=["POST"])
def predict():
    uploaded = request.files.get("plant_image")
    if not uploaded or uploaded.filename == "":
        return render_template("index.html", error="Please choose a plant image.", history_count=len(history))
    try:
        batch = prepare_image(uploaded)
        probabilities = model.predict(batch, verbose=0)[0]
        scores = [
            {
                "name": category,
                "score": float(probabilities[i]),
                "percent": round(float(probabilities[i]) * 100, 1),
                "threshold": float(THRESHOLDS[category]),
                "detected": bool(probabilities[i] >= float(THRESHOLDS[category]))
            }
            for i, category in enumerate(CATEGORIES)
        ]
        detected = [x["name"] for x in scores if x["detected"]]
        history.insert(0, {
            "time": datetime.now().strftime("%d %b %Y, %I:%M %p"),
            "result": ", ".join(detected) if detected else "No category crossed its threshold"
        })
        del history[20:]
        return render_template(
            "result.html",
            scores=scores,
            detected=detected,
            filename=uploaded.filename
        )
    except Exception as exc:
        return render_template("index.html", error=f"Could not process this image: {exc}", history_count=len(history))

@app.route("/dashboard")
def dashboard():
    metrics_path = "final_category_metrics.csv"
    metrics = []
    if os.path.exists(metrics_path):
        import csv
        with open(metrics_path, newline="", encoding="utf-8") as f:
            metrics = list(csv.DictReader(f))
    return render_template("dashboard.html", metrics=metrics, history=history)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
