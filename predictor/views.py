from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import joblib
import numpy as np
import json
import os
from django.conf import settings

#Load the trained model and metrics
MODEL_PATH = os.path.join(settings.BASE_DIR, 'ml_models', 'gold_price_model.pkl')
METRICS_PATH = os.path.join(settings.BASE_DIR, 'ml_models', 'model_metrics.pkl')

try:
    model = joblib.load(MODEL_PATH)
    metrics = joblib.load(METRICS_PATH)
except:
    model = None
    metrics = None

def index(request):
    """Home page with prediction form"""
    context = {
        'metrics': metrics if metrics else {},
    }
    return render(request, 'predictor/index.html', context)

@csrf_exempt
def predict(request):
    """Handle prediction requests"""
    if request.method == 'POST':
        try:
            #Get input data from POST request
            data = json.loads(request.body)
            
            #Extract features
            usd_rate = float(data.get('usd_rate'))
            inflation_rate = float(data.get('inflation_rate'))
            gold_price_usd = float(data.get('gold_price_usd'))
            interest_rate = float(data.get('interest_rate'))
            festivals = int(data.get('festivals'))
            nepse_index = float(data.get('nepse_index'))
            
            #Prepare features for prediction
            features = np.array([[
                usd_rate,
                inflation_rate,
                gold_price_usd,
                interest_rate,
                festivals,
                nepse_index
            ]])
            
            # Make prediction
            if model:
                prediction = model.predict(features)[0]
                
                return JsonResponse({
                    'success': True,
                    'prediction': round(prediction, 2),
                    'features': {
                        'USD Rate': usd_rate,
                        'Inflation Rate': inflation_rate,
                        'Gold Price (USD)': gold_price_usd,
                        'Interest Rate': interest_rate,
                        'Festival': festivals,
                        'NEPSE Index': nepse_index
                    }
                })
            else:
                return JsonResponse({
                    'success': False,
                    'error': 'Model not loaded'
                })
                
        except Exception as e:
            return JsonResponse({
                'success': False,
                'error': str(e)
            })
    
    return JsonResponse({
        'success': False,
        'error': 'Invalid request method'
    })

def model_info(request):
    """Display model information and metrics"""
    context = {
        'metrics': metrics if metrics else {},
        'model_loaded': model is not None
    }
    return render(request, 'predictor/index.html', context)