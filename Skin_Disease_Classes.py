import numpy as np
from sklearn.preprocessing import LabelEncoder

class_names = ['Acne', 'Basal Cell Carcinoma', 'Eczema', 
               'Melanocytic Nevi', 'Melanoma', 'Psoriasis', 
               'Ringworm', 'Seborrheic Keratosis', 
               'Vitiligo', 'Warts']

label_encoder = LabelEncoder()
label_encoder.fit(class_names)

np.save('classes.npy', label_encoder.classes_)
print("classes.npy file created with class labels.")
