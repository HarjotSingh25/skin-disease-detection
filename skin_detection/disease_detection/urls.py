from django.urls import path
from . import views

urlpatterns = [
    path('upload/', views.upload_image, name='upload_image'),
    path('report/<int:pk>/', views.report, name='report'),
    path('download_report/<int:pk>/', views.download_report, name='download_report'),
]
