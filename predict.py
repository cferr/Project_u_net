import os
import cv2
import numpy as np
import tensorflow as tf
import sys
from tensorflow.keras.models import load_model

import argparse
from pathlib import Path

# Custom loss function
def custom_loss(y_true, y_pred):
    mse = tf.keras.losses.MeanSquaredError()(y_true, y_pred)
    ssim = tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
    return mse + (1 - ssim)

def load_and_predict(input_folder, model_path, output_folder):
    # Step 1: Loading Model
    model = load_model(model_path, custom_objects={'custom_loss': custom_loss})

    # Step 2: Create the output folder (if it does not exist).
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Step 3: Iterate through all .tif files in the input folder.
    for filename in sorted(os.listdir(input_folder)):
        if filename.endswith('.tif'):
            img_path = os.path.join(input_folder, filename)

            # Step 4: Load and preprocess the input image
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = img.astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=-1)  # Add channel dimension
            img = np.expand_dims(img, axis=0)   # Add batch dimension

            # Step 5: Make predictions
            prediction = model.predict(img)

            # Step 6: Processing and saving prediction results
            output_img = np.squeeze(prediction, axis=0)
            output_img = (output_img * 255).astype(np.uint8)
            output_path = os.path.join(output_folder, filename.replace('.tif', '_denoised.tif'))
            cv2.imwrite(output_path, output_img)

            print(f"Processing complete, results saved in {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_folder", type=Path, required=True)
    parser.add_argument("output_folder", type=Path, required=True)
    parser.add_argument("--model", type=Path)

    args = parser.parse_args()

    input_folder = args.input_folder  # Input image folder
    model_path = args.model or Path() / 'unet_model_best.h5'  # Model file path
    output_folder = args.output_folder  # Output folder

    # Call the prediction function
    load_and_predict(input_folder, model_path, output_folder)

    return 0


if __name__ == '__main__':
    sys.exit(main())
