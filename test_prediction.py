import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load the trained model
model = tf.keras.models.load_model("black_pepper_tf_model.h5")

# Class names (same order as training folders)
CLASS_NAMES = [
    "black_pepper_healthy",
    "black_pepper_leaf_blight",
    "black_pepper_yellow_mottle_virus",
    "Footrot",
    "Pollu_Disease",
    "Slow-Decline"
]

def predict(img_path):
    # Load image
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)

    # Expand and normalize
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Predict
    prediction = model.predict(img_array)
    class_id = np.argmax(prediction)
    confidence = float(np.max(prediction))

    print("\n===================================")
    print("Predicted Class:", CLASS_NAMES[class_id])
    print("Confidence:", round(confidence * 100, 2), "%")
    print("===================================")

    return CLASS_NAMES[class_id], confidence

# Example test
if __name__ == "__main__":
    img_path = "C:\Users\stiny\OneDrive\Desktop\4 test.jpg.crdownload"  # change this to your real image path
    predict(img_path)