import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input
from sklearn.preprocessing import LabelEncoder

model_path = 'skin_disease_cnn_model.h5' 
model = load_model(model_path)
label_encoder = LabelEncoder()
label_encoder.classes_ = np.load('classes.npy', allow_pickle=True) 

def preprocess_image(image_path):

    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))  
    img = np.expand_dims(img, axis=0)  
    img = preprocess_input(img)     
    return img

def predict(image_path):
    img = preprocess_image(image_path)
    prediction = model.predict(img)
    class_idx = np.argmax(prediction, axis=1)
    class_label = label_encoder.inverse_transform(class_idx)
    return class_label[0], prediction[0][class_idx[0]]

if __name__ == "__main__":
    test_image_path = 'ISIC_7340926.jpg'

    if os.path.exists(test_image_path):
        predicted_class, confidence = predict(test_image_path)
        print(f"Predicted Class: {predicted_class}, Confidence: {confidence:.2f}")
    else:
        print(f"Error: The specified image path does not exist: {test_image_path}")
