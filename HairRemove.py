import cv2
import numpy as np
import os
from skimage.filters import gabor

def apply_median_filter(image):
    return cv2.medianBlur(image, 5)

def apply_adaptive_threshold(image):
    return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 11, 2)

def apply_gabor_filter(image):
    gabor_filtered, _ = gabor(image, frequency=0.6)
    return (gabor_filtered * 255).astype(np.uint8)

def apply_inpainting(image, mask):
    return cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)

def apply_blackhat_transformation(image):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    return cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel)

def apply_tophat_transformation(image):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    return cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)

def process_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Skipping non-image file: {image_path}")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    median_filtered = apply_median_filter(gray)
    blackhat = apply_blackhat_transformation(median_filtered)
    mask_blackhat = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)[1]
    inpainted_blackhat = apply_inpainting(img, mask_blackhat)

    cv2.imwrite(image_path, inpainted_blackhat)

def process_images_in_folder(parent_folder):
    for subdir, _, files in os.walk(parent_folder):
        for file in files:
            file_path = os.path.join(subdir, file)
            # Only process image files (e.g., jpg, png)
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                print(f"Processing: {file_path}")
                process_image(file_path)

parent_folder = '/Users/harjotsingh/Desktop/Projects/SKIN_PROBLEM_DETECTION_SYSTEM/DATASET/TRAIN'

process_images_in_folder(parent_folder)

print("Processing complete.")