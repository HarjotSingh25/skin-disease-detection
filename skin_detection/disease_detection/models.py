from django.db import models

class UserInput(models.Model):
    name = models.CharField(max_length=100)
    age = models.IntegerField()
    gender = models.CharField(max_length=10)
    image = models.ImageField(upload_to='images/')
    detected_disease = models.CharField(max_length=100)
    symptoms = models.TextField()
    precautions = models.TextField()
