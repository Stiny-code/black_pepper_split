import tensorflow as tf

model = tf.keras.models.load_model("black_pepper_tf_model.h5")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("black_pepper_model.tflite", "wb") as f:
    f.write(tflite_model)

print("SUCCESS: black_pepper_model.tflite created!")
