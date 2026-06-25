import cv2
import numpy as np
import os

def segment_image_with_grabcut(image_path, save_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error loading image: {image_path}")
        return

    hsv_image = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    pixel_values = hsv_image.reshape((-1, 3))

    k = 3 
    _, labels, centers = cv2.kmeans(pixel_values.astype(np.float32), k, None, 
                                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
                                     10, cv2.KMEANS_RANDOM_CENTERS)

    centers = np.uint8(centers)

    segmented_image = centers[labels.flatten()].reshape(img.shape)

    mask = np.zeros(img.shape[:2], np.uint8)

    rect = (10, 10, img.shape[1]-10, img.shape[0]-10)

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

    mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')

    result = img * mask2[:, :, np.newaxis]

    cv2.imwrite(save_path, result)

def process_images_in_folder(parent_folder, output_folder):
    for subdir, _, files in os.walk(parent_folder):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(subdir, file)
                relative_path = os.path.relpath(subdir, parent_folder)
                save_dir = os.path.join(output_folder, relative_path)
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, file)
                print(f"Processing: {file} in folder: {relative_path}")
                print(f"Saving to: {save_path}")
                segment_image_with_grabcut(image_path, save_path)

parent_folder = '/Users/harjotsingh/Desktop/Projects/SKIN_PROBLEM_DETECTION_SYSTEM/DATASET/TRAIN' 
output_folder = '/Users/harjotsingh/Desktop/Projects/SKIN_PROBLEM_DETECTION_SYSTEM/DATASET/SEGMENTED_IMAGES' 

process_images_in_folder(parent_folder, output_folder)

