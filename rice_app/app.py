import json
import numpy as np
import keras
from flask import Flask, request, jsonify, render_template
from PIL import Image, ImageOps

app = Flask(__name__)

# Load the trained model once, when the server starts
model = keras.models.load_model("model/rice_model.keras")
with open("model/class_names.json") as f:
    class_names = json.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None:
        return jsonify(error="No image received."), 400
    try:
        img = ImageOps.exif_transpose(Image.open(file.stream))  # fix phone rotation
        img = img.convert("RGB").resize((224, 224), Image.BILINEAR)
    except Exception:
        return jsonify(error="This file is not a readable image."), 400

    batch = np.expand_dims(np.array(img, dtype="float32"), axis=0)
    probs = model.predict(batch, verbose=0)[0]
    top3 = probs.argsort()[::-1][:3]
    return jsonify(results=[
        {"name": class_names[i], "confidence": round(float(probs[i]) * 100, 2)}
        for i in top3])

if __name__ == "__main__":
    app.run(debug=False)
