from django.shortcuts import render, redirect
from .forms import UserInputForm
from .models import UserInput
import tensorflow as tf
import numpy as np
from PIL import Image
from django.http import HttpResponse
from django.template.loader import render_to_string
import pdfkit

model = tf.keras.models.load_model('/Users/harjotsingh/Desktop/Projects/skin disease detection/skin_disease_cnn_model.h5')

symptoms_precautions = {
    'ACNE': (
        'Symptoms: Pimples, blackheads, whiteheads, redness, and oily skin, primarily affecting the face, chest, and back.',
        'Precautions: Wash your face twice daily with a gentle cleanser, avoid greasy cosmetics, and maintain a healthy diet.'
    ),
    'BASAL CELL CARCINOMA': (
        'Symptoms: Pearly or waxy bump, flat flesh-colored or brown lesion, or bleeding or scabbing sore that heals and returns.',
        'Precautions: Use sunscreen regularly, avoid tanning beds, and seek shade during peak sunlight hours.'
    ),
    'ECZEMA': (
        'Symptoms: Itchy, red, and inflamed patches of skin, dryness, and sometimes oozing or crusting.',
        'Precautions: Moisturize daily, avoid triggers such as certain soaps, and wear soft, breathable fabrics.'
    ),
    'MELANOCYTIC NEVI': (
        'Symptoms: Moles that are usually brown or black, flat or raised, and round or oval-shaped.',
        'Precautions: Avoid excessive sun exposure, monitor changes in moles, and wear sunscreen with a high SPF.'
    ),
    'MELANOMA': (
        'Symptoms: Asymmetrical moles with irregular borders, changes in color, or growing in size; may bleed or become sore.',
        'Precautions: Regularly check your skin for changes, avoid prolonged sun exposure, and use broad-spectrum sunscreen.'
    ),
    'PSORIASIS': (
        'Symptoms: Red patches of skin covered with thick, silvery scales, dry and cracked skin, itching, and burning.',
        'Precautions: Keep your skin moisturized, avoid stress triggers, and avoid cold, dry climates when possible.'
    ),
    'RINGWORM': (
        'Symptoms: Red, itchy, circular rash with clearer skin in the middle, typically on the body or scalp.',
        'Precautions: Keep skin clean and dry, avoid sharing personal items, and wash hands regularly.'
    ),
    'SEBORRHEIC KERATOSIS': (
        'Symptoms: Waxy, scaly, slightly raised growths that are usually brown, black, or light tan.',
        'Precautions: Protect your skin from sun exposure and avoid scratching or picking at the growths.'
    ),
    'VITILIGO': (
        'Symptoms: Loss of skin color in patches, often affecting the face, hands, and areas around body openings like the mouth and eyes.',
        'Precautions: Protect your skin from sunburn, use concealing makeup if desired, and avoid skin trauma.'
    ),
    'WARTS': (
        'Symptoms: Small, grainy skin growths that are rough to the touch, often on the hands or feet.',
        'Precautions: Avoid direct contact with warts, keep your skin dry, and avoid walking barefoot in public areas like pools or gyms.'
    )
}

def upload_image(request):
    if request.method == 'POST':
        form = UserInputForm(request.POST, request.FILES)
        if form.is_valid():
            user_input = form.save(commit=False)
            image = request.FILES['image']

            img = preprocess_image(image)
            predictions = model.predict(img)
            detected_disease = decode_predictions(predictions)
            user_input.detected_disease = detected_disease
            user_input.symptoms, user_input.precautions = symptoms_precautions.get(detected_disease, ("Unknown", "Unknown"))
            user_input.save()
            return redirect('report', pk=user_input.pk)
    else:
        form = UserInputForm()
    return render(request, 'upload_image.html', {'form': form})

def report(request, pk):
    user_input = UserInput.objects.get(pk=pk)
    return render(request, 'report.html', {'user_input': user_input})

def preprocess_image(image):
    img = Image.open(image)
    img = img.resize((224, 224)) 
    img = np.array(img) / 255.0  
    img = np.expand_dims(img, axis=0)  
    return img

def decode_predictions(predictions):
    class_labels = ['ACNE', 'BASAL CELL CARCINOMA', 'ECZEMA', 
                    'MELANOCYTIC NEVI', 'MELANOMA', 'PSORIASIS', 'RINGWORM', 
                    'SEBORRHEIC KERATOSIS', 'VITILIGO', 'WARTS']
    predicted_class_index = np.argmax(predictions)
    return class_labels[predicted_class_index]

def download_report(request, pk):
    user_input = UserInput.objects.get(pk=pk)
    html = render_to_string('report.html', {'user_input': user_input})
    pdf = pdfkit.from_string(html, False)
    response = HttpResponse(pdf, content_type='application/pdf')
    response['Content-Disposition'] = 'attachment; filename="report.pdf"'
    return response

