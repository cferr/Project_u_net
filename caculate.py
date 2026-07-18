import argparse
import os
import cv2  # Used to load images
import numpy as np
import sys
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from pathlib import Path

def calculate_metrics(img1, img2):
    # Convert the image to a floating-point type.
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)

    # Calculate PSNR
    psnr_value = psnr(img1, img2, data_range=img1.max() - img1.min())

    # Calculate SSIM
    ssim_value, _ = ssim(img1, img2, full=True, data_range=img1.max() - img1.min())

    return psnr_value, ssim_value


def compare_images(original_images_folder, predicted_images_folder):
    original_images = sorted(os.listdir(original_images_folder))
    predicted_images = sorted(os.listdir(predicted_images_folder))

    psnr_values = []
    ssim_values = []

    for i in range(10):  # Suppose there are 10 pairs of images
        original_img_path = os.path.join(original_images_folder, original_images[i])
        predicted_img_path = os.path.join(predicted_images_folder, predicted_images[i])

        # Reading images
        original_img = cv2.imread(original_img_path, cv2.IMREAD_GRAYSCALE)
        predicted_img = cv2.imread(predicted_img_path, cv2.IMREAD_GRAYSCALE)

        # Ensure image sizes are consistent
        if original_img.shape != predicted_img.shape:
            print(f"Error: Image shapes do not match for {original_images[i]} and {predicted_images[i]}")
            continue

        # Calculate PSNR and SSIM
        psnr_value, ssim_value = calculate_metrics(original_img, predicted_img)

        psnr_values.append(psnr_value)
        ssim_values.append(ssim_value)

        print(f"Image {i + 1} - PSNR: {psnr_value:.2f}, SSIM: {ssim_value:.4f}")

    # Calculate the average PSNR and SSIM
    avg_psnr = np.mean(psnr_values)
    avg_ssim = np.mean(ssim_values)

    print(f"\nAverage PSNR: {avg_psnr:.2f}")
    print(f"Average SSIM: {avg_ssim:.4f}")



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original_images_folder", type=Path, required=True)
    parser.add_argument("predicted_images_folder", type=Path, required=True)

    args = parser.parse_args()

    # Set the image folder path
    original_images_folder = args.original_images_folder
    predicted_images_folder = args.predicted_images_folder

    # Comparison Images
    compare_images(original_images_folder, predicted_images_folder)

    return 0


if __name__ == '__main__':
    sys.exit(main())
