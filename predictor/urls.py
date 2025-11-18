
from django.urls import path
from . import views

app_name = 'predictor'

urlpatterns = [
     path('', views.index, name='index'),
    path('predict/', views.predict, name='predict'),
    path('model-info/', views.model_info, name='model_info'),
]
