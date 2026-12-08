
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
BATCH_SIZE = 16
EPOCHS = 10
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
# Load class names
# -----------------------------
with open(os.path.join(DATA_DIR, "class_names.json")) as f:
    class_names = json.load(f)

NUM_CLASSES = len(class_names)

print("Total classes:", NUM_CLASSES)

# -----------------------------
# Load datasets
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

val_ds = keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "validation"),
    class_names=class_names,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Verify class order
if train_ds.class_names != class_names:
    raise ValueError("Training class order does not match class_names.json")

if val_ds.class_names != class_names:
    raise ValueError("Validation class order does not match class_names.json")

# Performance optimization
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# -----------------------------
# Data Augmentation
# -----------------------------
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# -----------------------------
# MobileNetV2 Base Model
# -----------------------------
base_model = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# Freeze the first 100 layers
for layer in base_model.layers[:100]:
    layer.trainable = False

# Keep BatchNormalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

# -----------------------------
# CNN Classification Head
# -----------------------------
inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

x = data_augmentation(inputs)

x = keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

x = layers.Dense(256, activation="relu")(x)

x = layers.Dropout(0.2)(x)

outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = keras.Model(inputs, outputs)

# -----------------------------
# Compile Model
# -----------------------------
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# Callbacks
# -----------------------------
callbacks = [
    keras.callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, "best_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max"
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    keras.callbacks.CSVLogger(
        os.path.join(MODEL_DIR, "training_log.csv")
    )
]

# -----------------------------
# Train Model
# -----------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# -----------------------------
# Save Final Model
# -----------------------------
model.save(os.path.join(MODEL_DIR, "final_model.keras"))

# Save class names
with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
    json.dump(class_names, f, indent=4)

# -----------------------------
# Phase 2: Fine Tuning
# -----------------------------

print("\nStarting Fine-Tuning...")

# Load best model from first training phase
model = keras.models.load_model(
    os.path.join(MODEL_DIR, "best_model.keras")
)

# Find MobileNetV2 base model
base_model = None

for layer in model.layers:
    if isinstance(layer, keras.Model):
        if "mobilenetv2" in layer.name.lower():
            base_model = layer
            break

if base_model is None:
    raise ValueError("MobileNetV2 base model not found")

base_model.trainable = True

# Freeze first 100 layers
for layer in base_model.layers[:100]:
    layer.trainable = False

# Keep BatchNormalization frozen
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

fine_tune_callbacks = [
    keras.callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, "best_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max"
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5,
    callbacks=fine_tune_callbacks
)

model.save(os.path.join(MODEL_DIR, "final_model.keras"))

print("\nTraining completed successfully!")
print("Best model:", os.path.join(MODEL_DIR, "best_model.keras"))
print("Final model:", os.path.join(MODEL_DIR, "final_model.keras"))
