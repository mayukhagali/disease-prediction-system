import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / 'data'
MODELS_DIR = PROJECT_ROOT / 'models'
NOTEBOOKS_DIR = PROJECT_ROOT / 'notebooks'

# Model configuration
MODEL_NAME = 'disease_predictor_model.pkl'
SCALER_NAME = 'scaler.pkl'

# Training parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

# Diseases to predict
DISEASES = [
    'Diabetes',
    'Heart Disease',
    'Kidney Disease',
    'Liver Disease',
    'Pneumonia',
    'Parkinsons Disease',
    'Stroke'
]

# Feature columns
SYMPTOMS = [
    'fever', 'cough', 'fatigue', 'difficulty_breathing', 'chest_pain',
    'high_blood_pressure', 'high_cholesterol', 'obesity', 'smoking',
    'physical_inactivity', 'poor_diet', 'alcohol_consumption',
    'family_history', 'age', 'gender', 'bmi', 'glucose_level',
    'blood_pressure_systolic', 'blood_pressure_diastolic', 'cholesterol_level'
]