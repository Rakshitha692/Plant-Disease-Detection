
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path
import os
import uuid

# --------------------------------------------------
# 1. Flask application
# --------------------------------------------------

app = Flask(__name__)

# Maximum upload size: 5 MB
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# --------------------------------------------------
# 2. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "plant_disease_model.keras"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

# --------------------------------------------------
# 3. Model settings
# --------------------------------------------------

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
# 4. TensorFlow CPU settings
# --------------------------------------------------

# Render may have limited CPU resources.
# Limiting TensorFlow threads helps prevent
# excessive CPU/memory usage.

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except Exception as e:
    print("TensorFlow threading configuration warning:", e)

# --------------------------------------------------
# 5. Load trained model
# --------------------------------------------------

print("Loading plant disease model...")
print("Model path:", MODEL_PATH)

model = None

try:

    if not MODEL_PATH.exists():
        print("ERROR: Model file not found!")
        print("Expected location:", MODEL_PATH)

    else:
        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        print("Model loaded successfully!")

except Exception as e:

    print("ERROR loading model:")
    print(repr(e))

    model = None


# --------------------------------------------------
# 6. Home page
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# 7. Prediction route
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    print("======================================")
    print("Prediction request received")
    print("======================================")

    # --------------------------------------------------
    # Check model
    # --------------------------------------------------

    if model is None:

        print("ERROR: Model is not available")

        return render_template(
            "index.html",
            error="Model could not be loaded. Please try again later."
        )

    # --------------------------------------------------
    # Check uploaded file
    # --------------------------------------------------

    if "file" not in request.files:

        print("ERROR: No file field found")

        return render_template(
            "index.html",
            error="Please select an image."
        )

    file = request.files["file"]

    if file.filename == "":

        print("ERROR: Empty filename")

        return render_template(
            "index.html",
            error="Please select an image."
        )

    # --------------------------------------------------
    # Check extension
    # --------------------------------------------------

    file_extension = Path(file.filename).suffix.lower()

    allowed_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    }

    if file_extension not in allowed_extensions:

        print("ERROR: Invalid file type:", file_extension)

        return render_template(
            "index.html",
            error="Please upload JPG, JPEG, PNG, or WEBP image."
        )

    try:

        # --------------------------------------------------
        # Open image directly from upload
        # --------------------------------------------------

        print("Opening uploaded image...")

        image = Image.open(file)

        # Correct image orientation
        image = ImageOps.exif_transpose(image)

        # Convert to RGB
        image = image.convert("RGB")

        print(
            "Original image size:",
            image.size
        )

        # --------------------------------------------------
        # Resize image
        # --------------------------------------------------

        image = image.resize(
            IMAGE_SIZE,
            Image.Resampling.LANCZOS
        )

        print(
            "Resized image:",
            image.size
        )

        # --------------------------------------------------
        # Convert image to NumPy array
        # --------------------------------------------------

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        print(
            "Input shape:",
            image_array.shape
        )

        print(
            "Input dtype:",
            image_array.dtype
        )

        # --------------------------------------------------
        # Run TensorFlow prediction
        # --------------------------------------------------

        print("Starting TensorFlow prediction...")

        # Direct model call is lighter than model.predict()
        prediction_tensor = model(
            image_array,
            training=False
        )

        predictions = prediction_tensor.numpy()

        print("TensorFlow prediction completed")

        # --------------------------------------------------
        # Find predicted class
        # --------------------------------------------------

        predicted_index = int(
            np.argmax(predictions[0])
        )

        # Safety check
        if predicted_index >= len(CLASS_NAMES):

            raise ValueError(
                f"Model returned invalid class index: {predicted_index}"
            )

        predicted_class = CLASS_NAMES[predicted_index]

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        print(
            "Predicted class:",
            predicted_class
        )

        print(
            "Confidence:",
            round(confidence, 2),
            "%"
        )

        # --------------------------------------------------
        # Convert class name to readable text
        # --------------------------------------------------

        disease_name = predicted_class.replace(
            "___",
            " - "
        ).replace(
            "_",
            " "
        )

        # --------------------------------------------------
        # Save image for displaying result
        # --------------------------------------------------

        filename = (
            f"{uuid.uuid4().hex}"
            f"{file_extension}"
        )

        image_path = UPLOAD_FOLDER / filename

        image.save(image_path)

        print(
            "Image saved:",
            image_path
        )

        # --------------------------------------------------
        # Return prediction result
        # --------------------------------------------------

        return render_template(
            "index.html",
            prediction=disease_name,
            confidence=round(confidence, 2),
            image_path=f"/static/uploads/{filename}"
        )

    except Exception as e:

        print("======================================")
        print("PREDICTION ERROR")
        print("======================================")

        print(
            type(e).__name__,
            ":",
            str(e)
        )

        return render_template(
            "index.html",
            error=(
                "Unable to process the image. "
                "Please try another image."
            )
        )


# --------------------------------------------------
# 8. Handle large files
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        error=(
            "Image is too large. "
            "Please upload an image smaller than 5 MB."
        )
    ), 413


# --------------------------------------------------
# 9. Health check
# --------------------------------------------------

@app.route("/health")
def health():

    if model is not None:
        return {
            "status": "healthy",
            "model": "loaded"
        }, 200

    return {
        "status": "error",
        "model": "not loaded"
    }, 500


# --------------------------------------------------
# 10. Run locally
# --------------------------------------------------

if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            5000
        )
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )