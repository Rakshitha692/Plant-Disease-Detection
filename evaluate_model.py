import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TEST_DIR = BASE_DIR / "dataset" / "test"
MODEL_PATH = BASE_DIR / "model" / "plant_disease_model.keras"


# --------------------------------------------------
# 2. Settings
# --------------------------------------------------

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16


# --------------------------------------------------
# 3. Load model
# --------------------------------------------------

print("Loading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")


# --------------------------------------------------
# 4. Load test dataset
# --------------------------------------------------

print("\nLoading test dataset...")

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = test_dataset.class_names

print("\nClasses:")

for i, class_name in enumerate(class_names):
    print(i, "->", class_name)


# --------------------------------------------------
# 5. Evaluate model
# --------------------------------------------------

print("\n===================================")
print("MODEL EVALUATION")
print("===================================")

test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)

print("\nTest Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")


# --------------------------------------------------
# 6. Get predictions
# --------------------------------------------------

print("\nGenerating predictions...")

y_true = []
y_pred = []

for images, labels in test_dataset:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)


y_true = np.array(y_true)
y_pred = np.array(y_pred)


# --------------------------------------------------
# 7. Classification report
# --------------------------------------------------

print("\n===================================")
print("CLASSIFICATION REPORT")
print("===================================\n")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print(report)


# --------------------------------------------------
# 8. Confusion matrix
# --------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n===================================")
print("CONFUSION MATRIX")
print("===================================\n")

print(cm)


# --------------------------------------------------
# 9. Save confusion matrix image
# --------------------------------------------------

display_labels = [
    name.replace("___", "\n")
        .replace("_", " ")
    for name in class_names
]

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=display_labels
)

fig, ax = plt.subplots(
    figsize=(10, 8)
)

disp.plot(
    ax=ax,
    xticks_rotation=45
)

plt.title("Plant Disease Detection - Confusion Matrix")

plt.tight_layout()

output_path = BASE_DIR / "confusion_matrix.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion matrix saved at:")
print(output_path)


# --------------------------------------------------
# 10. Completed
# --------------------------------------------------

print("\n===================================")
print("PERFORMANCE REPORT COMPLETED")
print("===================================")