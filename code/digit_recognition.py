# =========================
# HANDWRITTEN DIGIT RECOGNITION
# =========================

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

# =========================
# PATHS
# =========================
TRAIN_PATH = "trainingSet/trainingSet"
TEST_PATH = "testSet/testSet"
MY_DIGITS_PATH = "myDigits"

# =========================
# LOAD TRAINING DATASET
# =========================
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TRAIN_PATH,
    image_size=(28, 28),
    color_mode="grayscale",
    batch_size=32,
    shuffle=True
)

print("Class names:", train_ds.class_names)

# =========================
# PREPROCESS TRAINING DATA
# =========================
def preprocess_train(x, y):
    x = x / 255.0
    x = 1 - x
    return x, y

train_ds = train_ds.map(preprocess_train)

# =========================
# BUILD CNN MODEL
# =========================
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# =========================
# COMPILE MODEL
# =========================
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# =========================
# TRAIN MODEL
# =========================
#model.fit(train_ds, epochs=10) #can deactivate after initial training

# =========================
# SAVE MODEL
# =========================
#model.save("digit_model.h5") #can deactivate after initial saving 
print("Model saved as digit_model.h5")

# =========================
# IMAGE PREPROCESS (FOR TESTING)
# =========================
def preprocess_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (28, 28))
    img = img / 255.0
    img = 1 - img
    return img

# =========================
# PREDICTION FUNCTION
# =========================
def predict_image(img_path):
    img = preprocess_image(img_path)
    if img is None:
        print("Could not read image:", img_path)
        return None
    img = img.reshape(1, 28, 28, 1)
    prediction = model.predict(img, verbose=0)
    return np.argmax(prediction)

# =========================
# IMAGE EXTENSIONS
# =========================
valid_ext = (".png", ".jpg", ".jpeg", ".bmp")

# =========================
# TESTSET → ONLY 5 IMAGES
# =========================
print("Testing ONLY 5 images from testSet...")

test_images = [
    f for f in os.listdir(TEST_PATH)
    if f.lower().endswith(valid_ext)
]

test_images = test_images[:5]   # 🔒 ONLY 5

for img_name in test_images:
    img_path = os.path.join(TEST_PATH, img_name)
    result = predict_image(img_path)

    img = preprocess_image(img_path)
    plt.imshow(img, cmap="gray")
    plt.title(f"TestSet → Predicted: {result}")
    plt.axis("off")
    plt.show()

# =========================
# MYDIGITS → ALL IMAGES
# =========================
print("Testing ALL images from myDigits...")

if os.path.exists(MY_DIGITS_PATH):
    my_images = [
        f for f in os.listdir(MY_DIGITS_PATH)
        if f.lower().endswith(valid_ext)
    ]

    for img_name in my_images:   # 🔒 ALL images
        img_path = os.path.join(MY_DIGITS_PATH, img_name)
        result = predict_image(img_path)

        img = preprocess_image(img_path)
        plt.imshow(img, cmap="gray")
        plt.title(f"My Digit → Predicted: {result}")
        plt.axis("off")
        plt.show()
else:
    print("myDigits folder not found.")
 