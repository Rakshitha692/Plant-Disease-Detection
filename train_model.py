import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

TRAIN_DIR = BASE_DIR / "dataset" / "train"
VAL_DIR = BASE_DIR / "dataset" / "validation"

MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "plant_disease_model.keras"


# --------------------------------------------------
# 2. Settings
# --------------------------------------------------

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 15


# --------------------------------------------------
# 3. Load datasets
# --------------------------------------------------

print("Loading training dataset...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("Loading validation dataset...")

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# --------------------------------------------------
# 4. Get class names
# --------------------------------------------------

class_names = train_dataset.class_names

print("\nClasses detected:")
for i, class_name in enumerate(class_names):
    print(i, "->", class_name)

NUM_CLASSES = len(class_names)

print("\nNumber of classes:", NUM_CLASSES)


# --------------------------------------------------
# 5. Improve dataset performance
# --------------------------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)


# --------------------------------------------------
# 6. Data augmentation
# --------------------------------------------------

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])


# --------------------------------------------------
# 7. Build CNN model
# --------------------------------------------------

model = models.Sequential([

    # Data augmentation
    data_augmentation,

    # Normalize pixels from 0-255 to 0-1
    layers.Rescaling(1.0 / 255),

    # CNN Layer 1
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    # CNN Layer 2
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    # CNN Layer 3
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    # Convert feature maps to vector
    layers.Flatten(),

    # Fully connected layer
    layers.Dense(128, activation="relu"),

    # Prevent overfitting
    layers.Dropout(0.5),

    # Output layer
    layers.Dense(NUM_CLASSES, activation="softmax")
])


# --------------------------------------------------
# 8. Compile model
# --------------------------------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# --------------------------------------------------
# 9. Display model architecture
# --------------------------------------------------

print("\nModel architecture:\n")

model.summary()


# --------------------------------------------------
# 10. Train model
# --------------------------------------------------

print("\n===================================")
print("STARTING CNN TRAINING")
print("===================================\n")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS
)


# --------------------------------------------------
# 11. Save model
# --------------------------------------------------

model.save(MODEL_PATH)

print("\n===================================")
print("MODEL TRAINING COMPLETED")
print("===================================")

print("\nModel saved at:")
print(MODEL_PATH)


# --------------------------------------------------
# 12. Final accuracy
# --------------------------------------------------

final_train_accuracy = history.history["accuracy"][-1]
final_val_accuracy = history.history["val_accuracy"][-1]

print("\nFinal Training Accuracy:",
      round(final_train_accuracy * 100, 2), "%")

print("Final Validation Accuracy:",
      round(final_val_accuracy * 100, 2), "%")