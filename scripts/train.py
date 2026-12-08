
import os
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -----------------------------
# Configuration
# -----------------------------
DATA_DIR = "dataset/processed"
MODEL_DIR = "model"

IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 5
SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------
# GPU Configuration
# -----------------------------
gpus = tf.config.list_physical_devices("GPU")

if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU available:", gpus)
else:
    print("GPU not available. Using CPU.")

# -----------------------------
# Load Class Names
# -----------------------------
with open(os.path.join(DATA_DIR, "class_names.json")) as f:
    class_names = json.load(f)

NUM_CLASSES = len(class_names)

print("Total classes:", NUM_CLASSES)

# -----------------------------
# Load Training Dataset
# -----------------------------
train_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"),
    class_names=class_names,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

# -----------------------------
# Load Validation Dataset
# -----------------------------
val_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "validation"),
    class_names=class_names,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Verify Class Order
if train_ds.class_names != class_names:
    raise ValueError("Training class order does not match class_names.json")

if val_ds.class_names != class_names:
    raise ValueError("Validation class order does not match class_names.json")

# -----------------------------
# Dataset Performance
# -----------------------------
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# -----------------------------
# Load Existing Trained Model
# -----------------------------
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.keras")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Existing best_model.keras not found!")

model = keras.models.load_model(MODEL_PATH)

print("\nExisting trained model loaded successfully!")

# -----------------------------
# Find MobileNetV2
# -----------------------------
base_model = model.get_layer("mobilenetv2_1.00_224")

print("MobileNetV2 layer found successfully!")

# -----------------------------
# Fine-Tuning
# -----------------------------
base_model.trainable = True

# Freeze First 100 Layers
for layer in base_model.layers[:100]:
    layer.trainable = False

# Keep BatchNormalization Frozen
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

# -----------------------------
# Compile Model
# -----------------------------
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# Fine-Tuning Callbacks
# -----------------------------
fine_tune_callbacks = [

    keras.callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, "fine_tuned_best_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    keras.callbacks.CSVLogger(
        os.path.join(MODEL_DIR, "fine_tuning_log.csv")
    )
]

# -----------------------------
# Start Fine-Tuning
# -----------------------------
print("\nStarting Fine-Tuning...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=fine_tune_callbacks
)

# -----------------------------
# Save Fine-Tuned Model
# -----------------------------
model.save(
    os.path.join(MODEL_DIR, "final_model.keras")
)

# Save Class Names
with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
    json.dump(class_names, f, indent=4)

print("\nFine-Tuning completed successfully!")

print(
    "Original Best Model:",
    os.path.join(MODEL_DIR, "best_model.keras")
)

print(
    "Fine-Tuned Best Model:",
    os.path.join(MODEL_DIR, "fine_tuned_best_model.keras")
)

print(
    "Final Model:",
    os.path.join(MODEL_DIR, "final_model.keras")
)
