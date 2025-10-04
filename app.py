from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io, os

app = Flask(__name__)

# 🔹 Load your trained model (replace with your own model path)
MODEL_PATH = "efficient_net_lite.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# 🔹 Preprocess image
def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).resize((224, 224))  # adjust size to model input
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

@app.route("/", methods=["GET"])
def home():
    return "🚀 Classification API is running!", 200

# 🔹 API endpoint for manual classification (for testing)
@app.route("/classify", methods=["POST"])
def classify():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    img_bytes = file.read()

    # Preprocess
    x = preprocess_image(img_bytes)

    # Predict
    preds = model.predict(x)
    class_id = int(np.argmax(preds))
    confidence = float(np.max(preds))

    return jsonify({
        "class_id": class_id,
        "confidence": confidence
    })

# 🔹 Webhook endpoint for Google Drive notifications
@app.route("/drive-webhook", methods=["POST"])
def drive_webhook():
    """
    This will be triggered by Google Drive when a new image is uploaded.
    For now, it just prints the request.
    Later we will extend it to download file -> classify -> upload result.
    """
    data = request.json
    print("Webhook received:", data)
    return "OK", 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

#comment