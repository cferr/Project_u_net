import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(package="Custom")
class ResizeLike(layers.Layer):
    """Resize the first tensor to the spatial size of the second tensor.

    TensorFlow operations are executed inside a Keras layer, which is required
    by Keras 3 when building a Functional model with symbolic KerasTensor
    objects.
    """

    def __init__(self, interpolation="bilinear", **kwargs):
        super().__init__(**kwargs)
        self.interpolation = interpolation

    def call(self, inputs):
        source, reference = inputs
        target_size = tf.shape(reference)[1:3]
        return tf.image.resize(
            source,
            size=target_size,
            method=self.interpolation,
        )

    def compute_output_shape(self, input_shape):
        source_shape, reference_shape = input_shape
        return (
            source_shape[0],
            reference_shape[1],
            reference_shape[2],
            source_shape[3],
        )

    def get_config(self):
        config = super().get_config()
        config.update({"interpolation": self.interpolation})
        return config


# Attention mechanism
def attention_block(x, g):
    theta_x = layers.Conv2D(1, (2, 2), padding="same")(x)
    phi_g = layers.Conv2D(1, (1, 1), padding="same")(g)

    # Keras 3 does not allow tf.image.resize directly on a KerasTensor.
    phi_g = ResizeLike()([phi_g, theta_x])

    add_xg = layers.Add()([theta_x, phi_g])
    relu_xg = layers.ReLU()(add_xg)
    psi = layers.Conv2D(1, (1, 1), activation="sigmoid")(relu_xg)
    return layers.Multiply()([x, psi])


# U-Net model with attention mechanism
def unet_model_with_attention(input_shape):
    inputs = keras.Input(shape=input_shape)

    # Encoding path
    c1 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(inputs)
    c1 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(p1)
    c2 = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = layers.Conv2D(256, (3, 3), activation="relu", padding="same")(p2)
    c3 = layers.Conv2D(256, (3, 3), activation="relu", padding="same")(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = layers.Conv2D(512, (3, 3), activation="relu", padding="same")(p3)
    c4 = layers.Conv2D(512, (3, 3), activation="relu", padding="same")(c4)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    # Bottom
    c5 = layers.Conv2D(1024, (3, 3), activation="relu", padding="same")(p4)
    c5 = layers.Conv2D(1024, (3, 3), activation="relu", padding="same")(c5)

    # Decoding path with attention blocks
    u6 = layers.Conv2DTranspose(512, (2, 2), strides=(2, 2), padding="same")(c5)
    c4_resized = ResizeLike()([c4, u6])
    c4_attended = attention_block(c4_resized, u6)
    u6 = layers.Concatenate()([u6, c4_attended])
    c6 = layers.Conv2D(512, (3, 3), activation="relu", padding="same")(u6)
    c6 = layers.Conv2D(512, (3, 3), activation="relu", padding="same")(c6)

    u7 = layers.Conv2DTranspose(256, (2, 2), strides=(2, 2), padding="same")(c6)
    c3_resized = ResizeLike()([c3, u7])
    c3_attended = attention_block(c3_resized, u7)
    u7 = layers.Concatenate()([u7, c3_attended])
    c7 = layers.Conv2D(256, (3, 3), activation="relu", padding="same")(u7)
    c7 = layers.Conv2D(256, (3, 3), activation="relu", padding="same")(c7)

    u8 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding="same")(c7)
    c2_resized = ResizeLike()([c2, u8])
    c2_attended = attention_block(c2_resized, u8)
    u8 = layers.Concatenate()([u8, c2_attended])
    c8 = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(u8)
    c8 = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(c8)

    u9 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding="same")(c8)
    c1_resized = ResizeLike()([c1, u9])
    c1_attended = attention_block(c1_resized, u9)
    u9 = layers.Concatenate()([u9, c1_attended])
    c9 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(u9)
    c9 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(c9)

    # Output layer. Resizing is a Keras layer, not a raw TensorFlow operation.
    outputs = layers.Conv2D(1, (1, 1), activation="sigmoid")(c9)
    outputs = layers.Resizing(
        height=input_shape[0],
        width=input_shape[1],
        interpolation="bilinear",
    )(outputs)

    return keras.Model(inputs=inputs, outputs=outputs)


@keras.utils.register_keras_serializable(package="Custom")
def custom_loss(y_true, y_pred):
    """Mean squared error plus structural dissimilarity."""
    mse = tf.reduce_mean(tf.math.squared_difference(y_true, y_pred))
    mean_ssim = tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
    return mse + (1.0 - mean_ssim)


# Load image data
def load_images_from_directory(
    directory, img_height, img_width, color_mode="grayscale"
):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory.resolve()}")

    images = []
    supported_extensions = {".jpg", ".jpeg", ".png"}

    for image_path in sorted(directory.iterdir()):
        if image_path.suffix.lower() not in supported_extensions:
            continue

        image = keras.utils.load_img(
            image_path,
            target_size=(img_height, img_width),
            color_mode=color_mode,
        )
        image_array = keras.utils.img_to_array(image, dtype="float32") / 255.0
        images.append(image_array)

    if not images:
        raise ValueError(f"No supported images found in: {directory.resolve()}")

    return np.asarray(images, dtype=np.float32)


def main():
    # Set the image data paths and related parameters.
    noisy_dir = Path("training_noisy_data")
    clean_dir = Path("training_clean_data")
    test_dir = Path("test_inputs")
    save_dir = Path("test_results")

    img_height = 1300
    img_width = 2000
    input_shape = (img_height, img_width, 1)
    color_mode = "grayscale"

    # Loading data
    x_train_noisy = load_images_from_directory(
        noisy_dir, img_height, img_width, color_mode
    )
    x_train_clean = load_images_from_directory(
        clean_dir, img_height, img_width, color_mode
    )

    if len(x_train_noisy) != len(x_train_clean):
        raise ValueError(
            "The noisy and clean training directories must contain the same "
            "number of images."
        )

    # Building and compiling the model
    model = unet_model_with_attention(input_shape)
    model.compile(optimizer=keras.optimizers.Adam(), loss=custom_loss)

    # Native Keras format is recommended for full-model checkpoints in Keras 3.
    checkpoint = keras.callbacks.ModelCheckpoint(
        filepath="unet_model_best.keras",
        save_best_only=True,
        monitor="val_loss",
        mode="min",
    )
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )

    # Training
    epochs = 10
    model.fit(
        x_train_noisy,
        x_train_clean,
        epochs=epochs,
        batch_size=1,
        validation_split=0.1,
        callbacks=[checkpoint, early_stopping, reduce_lr],
    )

    # Prediction
    x_test_noisy = load_images_from_directory(
        test_dir, img_height, img_width, color_mode
    )
    denoised_images = model.predict(x_test_noisy, batch_size=1)

    # Save result images
    save_dir.mkdir(parents=True, exist_ok=True)
    n = min(1, len(x_test_noisy), len(x_train_clean))

    for i in range(n):
        plt.imsave(
            save_dir / f"noisy_image_{i}.png",
            x_test_noisy[i, ..., 0],
            cmap="gray",
        )
        plt.imsave(
            save_dir / f"denoised_image_{i}.png",
            denoised_images[i, ..., 0],
            cmap="gray",
        )
        plt.imsave(
            save_dir / f"original_image_{i}.png",
            x_train_clean[i, ..., 0],
            cmap="gray",
        )


if __name__ == "__main__":
    main()
