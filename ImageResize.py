from PIL import Image
import os

def resize_images(folder_path, new_width, new_height):

    for filename in os.listdir(folder_path):
        if filename.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            img_path = os.path.join(folder_path, filename)

            try:
                with Image.open(img_path) as img:
                    img = img.resize((new_width, new_height), Image.LANCZOS)
                    img.save(img_path)  
                    print(f"Resized {filename}")

            except Exception as e:
                print(f"Error resizing {filename}: {e}")

def resize_images_in_multiple_folders(parent_folder, new_width, new_height):

    for folder_name in os.listdir(parent_folder):
        folder_path = os.path.join(parent_folder, folder_name)
        if os.path.isdir(folder_path):
            print(f"Processing folder: {folder_path}")
            resize_images(folder_path, new_width, new_height)
        else:
            print(f"Skipping non-folder: {folder_name}")

if __name__ == "__main__":
    parent_folder = "/Users/harjotsingh/Desktop/Projects/SKIN_PROBLEM_DETECTION_SYSTEM/DATASET/TRAIN" 
    new_width = 512
    new_height = 512

    resize_images_in_multiple_folders(parent_folder, new_width, new_height)
