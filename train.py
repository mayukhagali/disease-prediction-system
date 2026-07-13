"""
Script to train the disease prediction model
Run this script to train the model before using the web app
"""

import sys
from pathlib import Path
from src.data_preprocessing import DataPreprocessor
from src.model_training import DiseasePredictor
from src.utils import save_model
import config

def main():
    print("=" * 60)
    print("🏥 DISEASE PREDICTION MODEL TRAINING")
    print("=" * 60)
    
    # Step 1: Load and preprocess data
    print("\n📂 Step 1: Loading and preprocessing data...")
    print("-" * 60)
    
    preprocessor = DataPreprocessor()
    df = preprocessor.load_and_prepare_data('data/training_data.csv')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Step 2: Prepare train and test data
    print("\n📊 Step 2: Preparing train and test data...")
    print("-" * 60)
    
    X_train, X_test, y_train, y_test = preprocessor.prepare_train_test_data(df)
    
    # Step 3: Train the model
    print("\n🚀 Step 3: Training the model...")
    print("-" * 60)
    
    predictor = DiseasePredictor(model_type='random_forest')
    predictor.train(X_train, y_train)
    
    # Step 4: Evaluate the model
    print("\n📈 Step 4: Evaluating the model...")
    print("-" * 60)
    
    metrics = predictor.evaluate(X_test, y_test)
    
    # Step 5: Save the model and scaler
    print("\n💾 Step 5: Saving model and scaler...")
    print("-" * 60)
    
    predictor.save(config.MODEL_NAME)
    save_model(preprocessor.scaler, config.SCALER_NAME, str(config.MODELS_DIR))
    
    print("\n" + "=" * 60)
    print("✅ MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\n📝 Summary:")
    print(f"   Model: {config.MODEL_NAME}")
    print(f"   Scaler: {config.SCALER_NAME}")
    print(f"   Accuracy: {metrics['accuracy']:.4f}")
    print(f"   Location: {config.MODELS_DIR}")
    print("\n🎯 Next step: Run 'streamlit run app.py' to start the web app")
    print("=" * 60)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()