"""
evaluate_model.py - measure the real accuracy of malaria_model.h5

Put this file in the same folder as malaria_model.h5 and your dataset/ folder.
Install once:  pip install scikit-learn

Dataset layout expected (same as train_model.py):
    dataset/parasitized/*.png
    dataset/uninfected/*.png

OPTION A (best): a separate test folder the model never saw in training
    test_dataset/parasitized/*.png
    test_dataset/uninfected/*.png
OPTION B (fallback): the 20% validation split used in train_model.py.
    This is less strict because early stopping used it to pick the best weights.
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

IMG_SIZE = 224
BATCH_SIZE = 32
MODEL_PATH = "malaria_model.h5"
TEST_DIR = "test_dataset/"   # Option A
DATA_DIR = "dataset/"        # Option B

model = tf.keras.models.load_model(MODEL_PATH)

# No augmentation here: only rescale. shuffle=False keeps labels aligned with predictions.
if os.path.isdir(TEST_DIR):
    print("Evaluating on held-out TEST set:", TEST_DIR)
    gen = ImageDataGenerator(rescale=1.0 / 255)
    data = gen.flow_from_directory(
        TEST_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode="binary", shuffle=False,
    )
else:
    print("No test_dataset/ found. Evaluating on the 20% VALIDATION split of", DATA_DIR)
    gen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)
    data = gen.flow_from_directory(
        DATA_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode="binary", subset="validation", shuffle=False,
    )

print("Class mapping:", data.class_indices)  # expected {'parasitized': 0, 'uninfected': 1}

probs = model.predict(data).ravel()
preds = (probs >= 0.5).astype(int)   # 0 = parasitized, 1 = uninfected
true = data.classes

acc = (preds == true).mean() * 100
print(f"\nImages evaluated: {len(true)}")
print(f"Accuracy: {acc:.2f}%\n")
print("Confusion matrix (rows = true, cols = predicted):")
print(confusion_matrix(true, preds))
print()
print(classification_report(true, preds, target_names=list(data.class_indices.keys())))