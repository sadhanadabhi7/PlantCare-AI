
import os
import json
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Configuration
DATA_DIR = "dataset/processed"
MODEL_PATH = "model/fine_tuned_best_model.keras"
RESULT_DIR = "reports/results"

IMG_SIZE = 224
BATCH_SIZE = 16

os.makedirs(RESULT_DIR, exist_ok=True)

# GPU memory configuration
gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Load class names
with open("model/class_names.json") as f:
    class_names = json.load(f)

# Load test dataset
test_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "test"),
    class_names=class_names,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Load best trained model
model = keras.models.load_model(MODEL_PATH)

# Evaluate
test_loss, test_accuracy = model.evaluate(test_ds)

print("\nTest Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# Predictions
y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

predictions = model.predict(test_ds)
y_pred = np.argmax(predictions, axis=1)

# Classification report
report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

# Save report
with open(
    os.path.join(RESULT_DIR, "classification_report.txt"), "w"
) as f:
    f.write(report)

# Save confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

np.savetxt(
    os.path.join(RESULT_DIR, "confusion_matrix.csv"),
    cm,
    delimiter=",",
    fmt="%d"
)

# Save metrics
metrics = {
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "total_test_images": len(y_true),
    "total_classes": len(class_names)
}

with open(
    os.path.join(RESULT_DIR, "test_metrics.json"), "w"
) as f:
    json.dump(metrics, f, indent=4)

print("\nEvaluation completed successfully!")
print("Results saved in:", RESULT_DIR)
