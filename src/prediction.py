import numpy as np
import pandas as pd
from src.utils import load_model
import config

class DiseasePredictionEngine:
    def __init__(self, model_path=None, scaler_path=None):
        self.model_path = model_path or config.MODELS_DIR / config.MODEL_NAME
        self.scaler_path = scaler_path or config.MODELS_DIR / config.SCALER_NAME
        
        try:
            self.model = load_model(config.MODEL_NAME, str(config.MODELS_DIR))
            self.scaler = load_model(config.SCALER_NAME, str(config.MODELS_DIR))
            print("✅ Prediction Engine initialized successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
        
    def prepare_input(self, symptoms_dict):
        """Prepare input data for prediction."""
        # Create DataFrame with symptoms
        df = pd.DataFrame([symptoms_dict])
        
        # Scale features
        df_scaled = self.scaler.transform(df)
        
        return df_scaled
    
    def predict_disease(self, symptoms_dict):
        """Predict disease based on symptoms."""
        X = self.prepare_input(symptoms_dict)
        
        # Get prediction
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        
        # Get disease names
        disease_names = config.DISEASES
        
        # Create result dictionary
        result = {
            'predicted_disease': disease_names[prediction],
            'confidence': float(probabilities[prediction] * 100),
            'probabilities': {
                disease_names[i]: float(prob * 100) 
                for i, prob in enumerate(probabilities)
            }
        }
        
        return result