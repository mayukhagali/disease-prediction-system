import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
import xgboost as xgb
from src.utils import save_model
import config

class DiseasePredictor:
    def __init__(self, model_type='random_forest'):
        self.model_type = model_type
        self.model = self._initialize_model()
        self.metrics = {}
        print(f"✅ Initialized {model_type} model")
        
    def _initialize_model(self):
        """Initialize the selected model."""
        models = {
            'random_forest': RandomForestClassifier(
                n_estimators=100, max_depth=15, random_state=config.RANDOM_STATE
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.1, random_state=config.RANDOM_STATE
            ),
            'xgboost': xgb.XGBClassifier(
                n_estimators=100, learning_rate=0.1, random_state=config.RANDOM_STATE, verbosity=0
            ),
            'logistic_regression': LogisticRegression(
                max_iter=1000, random_state=config.RANDOM_STATE
            ),
            'svm': SVC(kernel='rbf', probability=True, random_state=config.RANDOM_STATE)
        }
        
        return models.get(self.model_type, models['random_forest'])
    
    def train(self, X_train, y_train):
        """Train the model."""
        print(f"\n🚀 Training {self.model_type} model...")
        self.model.fit(X_train, y_train)
        print("✅ Model training completed!")
        
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities."""
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance."""
        print(f"\n📊 Evaluating model...")
        y_pred = self.predict(X_test)
        
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }
        
        print("\n📈 Model Evaluation Metrics:")
        print(f"   Accuracy:  {self.metrics['accuracy']:.4f}")
        print(f"   Precision: {self.metrics['precision']:.4f}")
        print(f"   Recall:    {self.metrics['recall']:.4f}")
        print(f"   F1-Score:  {self.metrics['f1']:.4f}")
        
        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred))
        
        print("\n🔲 Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        return self.metrics
    
    def save(self, filename=config.MODEL_NAME):
        """Save trained model."""
        save_model(self.model, filename, str(config.MODELS_DIR))