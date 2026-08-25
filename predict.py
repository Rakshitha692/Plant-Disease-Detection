import tensorflow as tf
import numpy as np
from pathlib import Path
from PIL import Image

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "plant_disease_model.keras"

# --------------------------------------------------
# 2. Settings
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
# 3. Load model
# --------------------------------------------------

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")


# --------------------------------------------------
# 4. Prediction function
# --------------------------------------------------

def predict_disease(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        print("Image not found:", image_path)
        return

    # Open image
    image = Image.open(image_path).convert("RGB")

    # Resize
    image = image.resize(IMAGE_SIZE)

    # Convert to NumPy array
    image_array = np.array(image)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Make prediction
    predictions = model.predict(image_array, verbose=0)

    # Get predicted class
    predicted_index = np.argmax(predictions[0])

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = predictions[0][predicted_index] * 100

    # Display result
    print("\n===================================")
    print("PLANT DISEASE PREDICTION")
    print("===================================")

    print("Image:", image_path.name)

    print("Prediction:", predicted_class)

    print("Confidence:", round(confidence, 2), "%")


# --------------------------------------------------
# 5. Test prediction
# --------------------------------------------------

if __name__ == "__main__":

    print("\nPlant Disease Detection System")

    image_path = input(
        "\nEnter the path of a leaf image: "
    )

    predict_disease(image_path)