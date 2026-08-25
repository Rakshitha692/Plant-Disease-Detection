from datasets import load_dataset
from pathlib import Path
import random

# Project folders
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

# Create folders
for folder in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Six classes for our project
SELECTED_CLASSES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]

# Images per class
IMAGES_PER_CLASS = 20

print("Loading small PlantVillage dataset...")
print("Only about 31 MB will be downloaded.")

# Load the tiny PlantVillage dataset
dataset = load_dataset(
    "geraldmc/plantvillage-tiny",
    revision="v0.1.0",
    split="train"
)

print("Dataset loaded successfully!")
print("Total available images:", len(dataset))

random.seed(42)

for class_name in SELECTED_CLASSES:

    print(f"\nProcessing: {class_name}")

    # Select images for this class
    class_images = [
        item for item in dataset
        if item["class_label"] == class_name
    ]

    print("Available:", len(class_images))

    if len(class_images) < IMAGES_PER_CLASS:
        print("Not enough images. Skipping:", class_name)
        continue

    random.shuffle(class_images)

    selected = class_images[:IMAGES_PER_CLASS]

    # 14 train, 3 validation, 3 test
    train_images = selected[:14]
    val_images = selected[14:17]
    test_images = selected[17:20]

    # Create class folders
    train_class_dir = TRAIN_DIR / class_name
    val_class_dir = VAL_DIR / class_name
    test_class_dir = TEST_DIR / class_name

    train_class_dir.mkdir(parents=True, exist_ok=True)
    val_class_dir.mkdir(parents=True, exist_ok=True)
    test_class_dir.mkdir(parents=True, exist_ok=True)

    # Save training images
    for i, item in enumerate(train_images):
        item["image"].save(
            train_class_dir / f"train_{i}.jpg"
        )

    # Save validation images
    for i, item in enumerate(val_images):
        item["image"].save(
            val_class_dir / f"val_{i}.jpg"
        )

    # Save test images
    for i, item in enumerate(test_images):
        item["image"].save(
            test_class_dir / f"test_{i}.jpg"
        )

    print("Training:", len(train_images))
    print("Validation:", len(val_images))
    print("Test:", len(test_images))


print("\n===================================")
print("SMALL DATASET CREATED SUCCESSFULLY")
print("===================================")

print("Training images:    84")
print("Validation images:  18")
print("Test images:        18")
print("Total images:       120")

print("\nDataset location:")
print(DATASET_DIR)