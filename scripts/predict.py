
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

MODEL_PATH = "model/fine_tuned_best_model.keras"
CLASS_PATH = "model/class_names.json"

IMG_SIZE = 224

IMAGE_PATHS = [
    "dataset/processed/test/Apple___Apple_scab/000007.jpg",
    "dataset/processed/test/Apple___Apple_scab/000026.jpg"
]

# GPU memory configuration
gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Load model
model = keras.models.load_model(MODEL_PATH)

# Load class names
with open(CLASS_PATH) as f:
    class_names = json.load(f)

print("\n========== PlantCare AI ==========")

for image_path in IMAGE_PATHS:

    # Load image
    image = Image.open(image_path).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    # Predict
    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = np.argmax(predictions)
    confidence = float(predictions[predicted_index]) * 100

    print("\nImage:", image_path)
    print("Predicted Disease:", class_names[predicted_index])
    print("Confidence:", round(confidence, 2), "%")

    # Top 5 predictions
    top_indices = np.argsort(predictions)[-5:][::-1]

    print("\nTop 5 Predictions:")

    for index in top_indices:
        print(
            class_names[index],
            ":",
            round(float(predictions[index]) * 100, 2),
            "%"
        )

    print("----------------------------------")
