
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Configuration
DATA_DIR = os.path.expanduser("~/PlantDoc-Dataset/test")
MODEL_PATH = "model/fine_tuned_best_model.keras"
RESULT_DIR = "reports/plantdoc_results"

IMG_SIZE = 224
BATCH_SIZE = 16

os.makedirs(RESULT_DIR, exist_ok=True)

# GPU memory configuration
gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Load model class names
with open("model/class_names.json") as f:
    model_classes = json.load(f)

# PlantDoc class to model class mapping
class_mapping = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Corn Gray leaf spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn rust leaf": "Corn___Common_rust",
    "Corn leaf blight": "Corn___Northern_Leaf_Blight",
    "grape leaf black rot": "Grape___Black_rot",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold"
}

# Keep only classes supported by the model
valid_classes = {
    folder: class_name
    for folder, class_name in class_mapping.items()
    if os.path.isdir(os.path.join(DATA_DIR, folder))
    and class_name in model_classes
}

print("Matching PlantDoc classes:", len(valid_classes))

# Load model
model = keras.models.load_model(MODEL_PATH)

y_true = []
y_pred = []
total_images = 0

# Evaluate each matching class
for folder, actual_class in valid_classes.items():

    folder_path = os.path.join(DATA_DIR, folder)
    actual_index = model_classes.index(actual_class)

    image_paths = [
        os.path.join(folder_path, filename)
        for filename in os.listdir(folder_path)
        if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ]

    for start in range(0, len(image_paths), BATCH_SIZE):

        batch_paths = image_paths[start:start + BATCH_SIZE]
        batch_images = []

        for image_path in batch_paths:
            image = keras.utils.load_img(
                image_path,
                target_size=(IMG_SIZE, IMG_SIZE),
                color_mode="rgb"
            )
            image_array = keras.utils.img_to_array(image)
            batch_images.append(image_array)

        batch_images = np.array(batch_images, dtype=np.float32)

        predictions = model.predict(batch_images, verbose=0)
        predicted_indices = np.argmax(predictions, axis=1)

        y_true.extend([actual_index] * len(predicted_indices))
        y_pred.extend(predicted_indices.tolist())
        total_images += len(predicted_indices)

    print(f"{folder}: {len(image_paths)} images evaluated")

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)

evaluated_indices = sorted(set(y_true))

evaluated_class_names = [
    model_classes[i] for i in evaluated_indices
]

report = classification_report(
    y_true,
    y_pred,
    labels=evaluated_indices,
    target_names=evaluated_class_names,
    zero_division=0
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(model_classes)))
)

print("\nPlantDoc External Test Results")
print("--------------------------------")
print("Total images:", total_images)
print("Matching classes:", len(valid_classes))
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")
print(report)

# Save classification report
with open(
    os.path.join(RESULT_DIR, "classification_report.txt"), "w"
) as f:
    f.write(report)

# Save confusion matrix
np.savetxt(
    os.path.join(RESULT_DIR, "confusion_matrix.csv"),
    cm,
    delimiter=",",
    fmt="%d"
)

# Save metrics
metrics = {
    "dataset": "PlantDoc",
    "total_test_images": total_images,
    "total_classes": len(valid_classes),
    "accuracy": float(accuracy),
    "class_mapping": valid_classes
}

with open(
    os.path.join(RESULT_DIR, "test_metrics.json"), "w"
) as f:
    json.dump(metrics, f, indent=4)

print("\nPlantDoc evaluation completed successfully!")
print("Results saved in:", RESULT_DIR)
