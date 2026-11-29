import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
import matplotlib.pyplot as plt

# =====================================================
# Load Trained Model
# =====================================================

MODEL_PATH = "model/efficientnetb0_best.keras"

model = tf.keras.models.load_model(MODEL_PATH)

print("✅ EfficientNetB0 Model Loaded Successfully!")

# =====================================================
# Load Class Names
# =====================================================

CLASS_NAMES_PATH = "model/class_names.json"

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

print("✅ Class Names Loaded Successfully!")

# =====================================================
# Prediction Function
# =====================================================

def predict_disease(img_path):

    # Load Image
    img = image.load_img(img_path, target_size=(224, 224))

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)

    img_array = preprocess_input(img_array)

    predictions = model.predict(img_array, verbose=0)[0]

    predicted_index = np.argmax(predictions)

    confidence = float(predictions[predicted_index] * 100)

    predicted_class = class_names[predicted_index]

    # -----------------------------
    # Top 3 Predictions
    # -----------------------------

    top3_idx = predictions.argsort()[-3:][::-1]

    top3_predictions = []

    for idx in top3_idx:

        top3_predictions.append({

            "class": class_names[idx],

            "confidence": round(float(predictions[idx] * 100), 2)

        })

    return predicted_class, confidence, img, top3_predictions


# =====================================================
# Test Prediction
# =====================================================

if __name__ == "__main__":

    print("\n========================================")
    print("      Plant Disease Prediction")
    print("========================================")

    image_path = input("\nEnter image path: ")

    if not os.path.exists(image_path):
        print("\n❌ Image not found.")
        exit()

    disease, confidence, img = predict_disease(image_path)

    # Display Image
    plt.figure(figsize=(6,6))
    plt.imshow(img)
    plt.axis("off")
    plt.title("Uploaded Leaf")
    plt.show()

    print("\nPrediction Result")
    print("--------------------------------")
    print("Disease   :", disease)
    print("Confidence: {:.2f}%".format(confidence))

    # Confidence Threshold
    if confidence < 70:
        print("\n⚠️ Low confidence prediction.")
        print("Please upload a clearer leaf image or an image from the trained classes.")