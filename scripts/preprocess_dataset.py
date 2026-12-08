
import os
import json
import random
import shutil
import numpy as np
import tensorflow_datasets as tfds
from PIL import Image

# Configuration
DATA_DIR = "dataset/raw/tfds"
OUTPUT_DIR = "dataset/processed"
IMG_SIZE = 224
SEED = 42

random.seed(SEED)

SELECTED_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn___Common_rust",
    "Corn___healthy",
    "Corn___Northern_Leaf_Blight",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___healthy",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
]

# Load dataset
print("Loading PlantVillage dataset...")

dataset, info = tfds.load(
    "plant_village",
    split="train",
    data_dir=DATA_DIR,
    with_info=True,
    shuffle_files=False
)

class_names = info.features["label"].names

selected_ids = {
    class_names.index(name): name
    for name in SELECTED_CLASSES
}

# Prepare output folders
os.makedirs(OUTPUT_DIR, exist_ok=True)

staging = os.path.join(OUTPUT_DIR, "_staging")

for folder in ["train", "validation", "test", "_staging"]:
    path = os.path.join(OUTPUT_DIR, folder)
    if os.path.exists(path):
        shutil.rmtree(path)

for name in SELECTED_CLASSES:
    os.makedirs(os.path.join(staging, name), exist_ok=True)

# Process images one at a time
print("Processing selected images...")

counts = {name: 0 for name in SELECTED_CLASSES}

for item in tfds.as_numpy(dataset):
    label = int(item["label"])

    if label not in selected_ids:
        continue

    class_name = selected_ids[label]
    image = Image.fromarray(item["image"])
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))

    counts[class_name] += 1

    filename = f"{counts[class_name]:06d}.jpg"
    save_path = os.path.join(staging, class_name, filename)

    image.save(save_path, quality=95)

print("Image processing completed!")

# Split each class separately
total_counts = {"train": 0, "validation": 0, "test": 0}

for class_name in SELECTED_CLASSES:

    files = os.listdir(os.path.join(staging, class_name))
    random.shuffle(files)

    total = len(files)
    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    split_files = {
        "train": files[:train_end],
        "validation": files[train_end:val_end],
        "test": files[val_end:]
    }

    for split, filenames in split_files.items():

        target = os.path.join(OUTPUT_DIR, split, class_name)
        os.makedirs(target, exist_ok=True)

        for filename in filenames:
            source = os.path.join(staging, class_name, filename)
            destination = os.path.join(target, filename)
            shutil.move(source, destination)

        total_counts[split] += len(filenames)

    print(f"{class_name}: {total} images")

# Remove temporary staging folder
shutil.rmtree(staging)

# Save class names
with open(
    os.path.join(OUTPUT_DIR, "class_names.json"),
    "w"
) as f:
    json.dump(SELECTED_CLASSES, f, indent=4)

print("\nPreprocessing completed successfully!")
print("Total images:", sum(total_counts.values()))
print("Training:", total_counts["train"])
print("Validation:", total_counts["validation"])
print("Testing:", total_counts["test"])
print("Total classes:", len(SELECTED_CLASSES))
