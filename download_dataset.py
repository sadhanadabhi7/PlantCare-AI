import tensorflow_datasets as tfds

DATA_DIR = "dataset/raw/tfds"

dataset, info = tfds.load(
    "plant_village",
    split="train",
    data_dir=DATA_DIR,
    with_info=True,
    shuffle_files=False
)

print("Dataset downloaded successfully!")
print("Total images:", info.splits["train"].num_examples)
print("Total classes:", info.features["label"].num_classes)
