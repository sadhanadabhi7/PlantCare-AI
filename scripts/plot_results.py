import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Paths
LOG_PATH = "model/fine_tuning_log.csv"
CM_PATH = "reports/results/confusion_matrix.csv"
CLASS_PATH = "model/class_names.json"

OUTPUT_DIR = "reports/graphs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load training history
history = pd.read_csv(LOG_PATH)

# Accuracy graph
plt.figure(figsize=(9, 5))
plt.plot(history["accuracy"], label="Training Accuracy")
plt.plot(history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/accuracy.png", dpi=300)
plt.close()

# Loss graph
plt.figure(figsize=(9, 5))
plt.plot(history["loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/loss.png", dpi=300)
plt.close()

# Confusion Matrix
with open(CLASS_PATH) as f:
    class_names = json.load(f)

cm = pd.read_csv(CM_PATH, header=None).values

plt.figure(figsize=(20, 16))
sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title("Confusion Matrix - PlantCare AI")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks(rotation=90, fontsize=7)
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=300)
plt.close()

print("All graphs generated successfully!")
print("Saved in:", OUTPUT_DIR)