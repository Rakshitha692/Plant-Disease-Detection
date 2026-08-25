from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
from werkzeug.utils import secure_filename
import os

# --------------------------------------------------
# 1. Flask application
# --------------------------------------------------

app = Flask(__name__)

# --------------------------------------------------
# 2. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "plant_disease_model.keras"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

# --------------------------------------------------
# 3. TensorFlow settings
# --------------------------------------------------

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

IMAGE_SIZE = (128, 128)

CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy"
]

# --------------------------------------------------
# 4. Load trained model
# --------------------------------------------------

print("Loading plant disease model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# --------------------------------------------------
# 5. Home page
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")

# --------------------------------------------------
# 6. Prediction
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        if "file" not in request.files:
            return render_template(
                "index.html",
                error="Please select an image."
            )

        file = request.files["file"]

        if file.filename == "":
            return render_template(
                "index.html",
                error="Please select an image."
            )

        # --------------------------------------------------
        # Save uploaded image safely
        # --------------------------------------------------

        filename = secure_filename(file.filename)

        image_path = UPLOAD_FOLDER / filename

        file.save(image_path)

        print("Image uploaded:", filename)

        # --------------------------------------------------
        # Open and preprocess image
        # --------------------------------------------------

        with Image.open(image_path) as image:

            image = image.convert("RGB")
            image = image.resize(IMAGE_SIZE)

            image_array = np.asarray(
                image,
                dtype=np.float32
            )

        # Normalize image
        image_array = image_array / 255.0

        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        print("Image preprocessing completed.")

        # --------------------------------------------------
        # Prediction
        # --------------------------------------------------

        print("Starting prediction...")

        predictions = model.predict(
            image_array,
            verbose=0
        )

        print("Prediction completed.")

        # --------------------------------------------------
        # Get result
        # --------------------------------------------------

        predicted_index = int(
            np.argmax(predictions[0])
        )

        predicted_class = CLASS_NAMES[predicted_index]

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        disease_name = (
            predicted_class
            .replace("___", " - ")
            .replace("_", " ")
        )

        print("Prediction:", disease_name)
        print("Confidence:", confidence)

        # --------------------------------------------------
        # Display result
        # --------------------------------------------------

        return render_template(
            "index.html",
            prediction=disease_name,
            confidence=round(confidence, 2),
            image_path=f"/static/uploads/{filename}"
        )

    except Exception as e:

        print("ERROR DURING PREDICTION:")
        print(str(e))

        return render_template(
            "index.html",
            error=f"Prediction error: {str(e)}"
        )

# --------------------------------------------------
# 7. Run application
# --------------------------------------------------

if __name__ == "__main__":

    port = int(
        os.environ.get("PORT", 5000)
    )

    app.run(
        host="0.0.0.0",
        port=port
    )