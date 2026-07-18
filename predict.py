"""Denoise TIFF images with the trained attention U-Net model.

Compatible with TensorFlow 2.21.0 and Keras 3.15.0. The custom objects below
must match those used in train.py so that the native .keras model can be
loaded safely.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable(package="Custom")
class ResizeLike(keras.layers.Layer):
    """Resize the first tensor to the spatial size of the second tensor."""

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


@keras.utils.register_keras_serializable(package="Custom")
def custom_loss(y_true, y_pred):
    """Mean squared error plus structural dissimilarity.

    This definition matches train.py. It is retained for model
    deserialization, although the model is loaded with compile=False because
    prediction does not require the optimizer or loss configuration.
    """

    mse = tf.reduce_mean(tf.math.squared_difference(y_true, y_pred))
    mean_ssim = tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
    return mse + (1.0 - mean_ssim)


def load_model_for_prediction(model_path):
    """Load a Keras model without restoring its training configuration."""

    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path.resolve()}")

    custom_objects = {
        "ResizeLike": ResizeLike,
        "Custom>ResizeLike": ResizeLike,
        "custom_loss": custom_loss,
        "Custom>custom_loss": custom_loss,
    }

    return keras.models.load_model(
        model_path,
        custom_objects=custom_objects,
        compile=False,
        safe_mode=True,
    )


def get_model_image_shape(model):
    """Return the fixed model input height and width."""

    input_shape = model.input_shape
    if isinstance(input_shape, list):
        if len(input_shape) != 1:
            raise ValueError("The prediction script supports one model input only.")
        input_shape = input_shape[0]

    if len(input_shape) != 4:
        raise ValueError(
            f"Expected a 4-D model input (batch, height, width, channels), "
            f"got {input_shape}."
        )

    _, height, width, channels = input_shape
    if height is None or width is None:
        raise ValueError(
            "The model must have fixed input height and width for this script."
        )
    if channels != 1:
        raise ValueError(
            f"Expected a grayscale model with one input channel, got {channels}."
        )

    return int(height), int(width)


def read_grayscale_tiff(image_path):
    """Read a TIFF image, convert it to grayscale, and normalize to [0, 1]."""

    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(
                f"Unsupported channel count in {image_path}: {image.shape[2]}"
            )
    elif image.ndim != 2:
        raise ValueError(
            f"Expected a 2-D grayscale TIFF image, got shape {image.shape}."
        )

    source_dtype = image.dtype

    if np.issubdtype(source_dtype, np.integer):
        output_max = float(np.iinfo(source_dtype).max)
        normalized = image.astype(np.float32) / output_max
    elif np.issubdtype(source_dtype, np.floating):
        normalized = np.nan_to_num(
            image.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0
        )
        image_max = float(np.max(normalized)) if normalized.size else 0.0
        if image_max > 1.0:
            normalized /= image_max
        normalized = np.clip(normalized, 0.0, 1.0)
        output_max = 1.0
    else:
        raise TypeError(f"Unsupported TIFF data type: {source_dtype}")

    return normalized, source_dtype, output_max


def prediction_to_image(prediction, output_dtype, output_max):
    """Convert a normalized single-channel prediction to an image array."""

    output = np.asarray(prediction, dtype=np.float32)
    output = np.squeeze(output)

    if output.ndim != 2:
        raise ValueError(
            f"Expected a 2-D prediction after squeezing, got shape {output.shape}."
        )

    output = np.clip(output, 0.0, 1.0)

    if np.issubdtype(output_dtype, np.integer):
        output = np.rint(output * output_max).astype(output_dtype)
    else:
        output = output.astype(np.float32)

    return output


def load_and_predict(input_folder, model_path, output_folder):
    """Run prediction on every .tif or .tiff image in a directory."""

    input_folder = Path(input_folder)
    output_folder = Path(output_folder)

    if not input_folder.is_dir():
        raise NotADirectoryError(f"Input folder not found: {input_folder.resolve()}")

    model = load_model_for_prediction(model_path)
    expected_height, expected_width = get_model_image_shape(model)
    output_folder.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        path
        for path in input_folder.iterdir()
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    )
    if not image_paths:
        raise ValueError(f"No .tif or .tiff images found in {input_folder.resolve()}")

    for image_path in image_paths:
        image, source_dtype, output_max = read_grayscale_tiff(image_path)

        actual_height, actual_width = image.shape
        if (actual_height, actual_width) != (expected_height, expected_width):
            raise ValueError(
                f"Image {image_path.name} has size "
                f"{actual_width} x {actual_height}, but the model expects "
                f"{expected_width} x {expected_height}."
            )

        model_input = image[np.newaxis, ..., np.newaxis]

        # Direct model invocation avoids the progress display generated by
        # model.predict() for each individual image.
        prediction = model(model_input, training=False).numpy()
        output_image = prediction_to_image(
            prediction,
            output_dtype=source_dtype,
            output_max=output_max,
        )

        output_path = output_folder / f"{image_path.stem}_denoised.tif"
        if not cv2.imwrite(str(output_path), output_image):
            raise OSError(f"Unable to write output image: {output_path}")

        print(f"Processing complete: {output_path}")


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Denoise TIFF images with a trained Keras attention U-Net."
    )
    parser.add_argument("input_folder", type=Path, help="Folder containing TIFF images")
    parser.add_argument("output_folder", type=Path, help="Folder for denoised images")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("unet_model_best.keras"),
        help="Path to the trained .keras model (default: unet_model_best.keras)",
    )
    return parser


def main():
    args = build_argument_parser().parse_args()
    load_and_predict(args.input_folder, args.model, args.output_folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
