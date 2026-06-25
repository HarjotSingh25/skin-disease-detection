import cv2
import os

def apply_gaussian_blur(image):
    return cv2.GaussianBlur(image, (7, 7), 0)

def process_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Skipping non-image file: {image_path}")
        return
    
    gaussian_blurred = apply_gaussian_blur(img)
    cv2.imwrite(image_path, gaussian_blurred)

def process_images_in_folder(parent_folder):
    for subdir, _, files in os.walk(parent_folder):
        for file in files:
            file_path = os.path.join(subdir, file)

            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                print(f"Processing: {file_path}")
                process_image(file_path)

parent_folder = '/Users/harjotsingh/Desktop/Projects/SKIN_PROBLEM_DETECTION_SYSTEM/DATASET/TRAIN'

process_images_in_folder(parent_folder)

print("Processing complete.")
