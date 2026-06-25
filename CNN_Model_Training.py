import os
import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

parent_image_dir = '/Users/harjotsingh/Desktop/Projects/SKIN_PROBLEM_DETECTION_SYSTEM/DATASET/SEGMENTED_IMAGES'

image_data = []
labels = []
for subfolder_name in os.listdir(parent_image_dir):
    subfolder_path = os.path.join(parent_image_dir, subfolder_name)
    if os.path.isdir(subfolder_path):
        for image_name in os.listdir(subfolder_path):
            image_path = os.path.join(subfolder_path, image_name)
            image = cv2.imread(image_path)
            if image is not None:
                image_data.append(cv2.resize(image, (224, 224)))
                labels.append(subfolder_name)

X_cnn = np.array(image_data, dtype='float32')
X_cnn = preprocess_input(X_cnn)

label_encoder = LabelEncoder()
y_cnn = label_encoder.fit_transform(labels)
y_cnn = to_categorical(y_cnn)

X_train_cnn, X_test_cnn, y_train_cnn, y_test_cnn = train_test_split(X_cnn, y_cnn, test_size=0.2, random_state=42)

base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
cnn_model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(set(labels)), activation='softmax')
])

cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

batch_size = 32 
epochs = 25  

early_stopping = EarlyStopping(monitor='val_loss', patience=5)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

cnn_model.fit(datagen.flow(X_train_cnn, y_train_cnn, batch_size=batch_size), epochs=epochs, 
              validation_data=(X_test_cnn, y_test_cnn), callbacks=[early_stopping, reduce_lr])

cnn_accuracy = cnn_model.evaluate(X_test_cnn, y_test_cnn)[1]
print(f"CNN Model Accuracy: {cnn_accuracy * 100:.2f}%")

cnn_model.save('skin_disease_cnn_model.h5')
print("CNN model saved.")
