from flask import Flask, request, jsonify
import numpy as np
from PIL import Image
import tensorflow as tf
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# -----------------------------
# Load TFLite model
# -----------------------------
interpreter = tf.lite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("✅ Model loaded")
print("Model input shape:", input_details[0]['shape'])
print("Model output shape:", output_details[0]['shape'])

# -----------------------------
# Load class labels (FIXED)
# -----------------------------
with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines() if line.strip()]

print("✅ Labels loaded:", len(labels))

# -----------------------------
# Preprocess image
# -----------------------------
def preprocess_image(image: Image.Image):
    image = image.resize((224, 224))  # adjust if needed
    image = np.array(image).astype(np.float32) / 255.0

    if len(image.shape) == 3:
        image = np.expand_dims(image, axis=0)

    return image

# -----------------------------
# Home route (for testing)
# -----------------------------
@app.route("/", methods=["GET"])
def home():
    return "✅ Plant Disease API is running"

# -----------------------------
# Prediction route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400

        file = request.files["file"]
        image = Image.open(file.stream).convert("RGB")
        input_data = preprocess_image(image)

        # Run inference
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])[0]

        # Debug info
        print("Prediction output:", output_data)
        print("Output length:", len(output_data))
        print("Labels length:", len(labels))

        # Get top prediction
        top_idx = int(np.argmax(output_data))

        # Safety check (VERY IMPORTANT)
        if top_idx >= len(labels):
            return jsonify({
                "error": "Label index out of range",
                "top_idx": top_idx,
                "labels_length": len(labels),
                "output_length": len(output_data)
            }), 500

        result = {
            "label": labels[top_idx],
            "confidence": float(output_data[top_idx])
        }

        return jsonify(result)

    except Exception as e:
        print("❌ Error:", str(e))
        return jsonify({"error": str(e)}), 500

# -----------------------------
# Run server
# -----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)