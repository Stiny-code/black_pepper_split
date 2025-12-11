import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -----------------------------
# PATHS & CONSTANTS
# -----------------------------
DATA_DIR = "C:/Users/stiny/OneDrive/Desktop/black_pepper_split"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30  # increased for better learning

train_dir = DATA_DIR + "/train"
val_dir = DATA_DIR + "/val"
test_dir = DATA_DIR + "/test"

# -----------------------------
# IMAGE AUGMENTATION
# -----------------------------
train_gen = ImageDataGenerator(
    rescale=1/255.0,
    rotation_range=30,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.7, 1.3]
)

val_gen = ImageDataGenerator(rescale=1/255.0)
test_gen = ImageDataGenerator(rescale=1/255.0)

train_data = train_gen.flow_from_directory(
    train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE
)
val_data = val_gen.flow_from_directory(
    val_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE
)
test_data = test_gen.flow_from_directory(
    test_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE
)

num_classes = train_data.num_classes

# -----------------------------
# MODEL: MobileNetV2
# -----------------------------
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# ---- FINE-TUNING (UNFREEZE TOP 30 LAYERS) ----
for layer in base_model.layers[:-30]:
    layer.trainable = False
for layer in base_model.layers[-30:]:
    layer.trainable = True

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.4)(x)
predictions = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=Adam(1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# CALLBACKS (VERY IMPORTANT!)
# -----------------------------
callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3)
]

# -----------------------------
# TRAINING
# -----------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

# -----------------------------
# TEST ACCURACY
# -----------------------------
test_loss, test_acc = model.evaluate(test_data)
print("\n======================")
print("Test Accuracy:", round(test_acc * 100, 2), "%")
print("======================")

# -----------------------------
# SAVE MODEL
# -----------------------------
model.save("black_pepper_tf_model.h5")
print("Model saved successfully as black_pepper_tf_model.h5")
