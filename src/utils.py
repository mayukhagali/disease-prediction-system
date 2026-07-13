import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

def create_directories():
    """Create necessary directories if they don't exist."""
    dirs = ['data', 'models', 'notebooks', 'logs']
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)

def save_model(model, filename, models_dir='models'):
    """Save trained model to disk."""
    Path(models_dir).mkdir(exist_ok=True)
    filepath = Path(models_dir) / filename
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"✅ Model saved to {filepath}")

def load_model(filename, models_dir='models'):
    """Load trained model from disk."""
    filepath = Path(models_dir) / filename
    if not filepath.exists():
        raise FileNotFoundError(f"❌ Model file not found: {filepath}")
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    print(f"✅ Model loaded from {filepath}")
    return model

def load_data(filepath):
    """Load CSV data."""
    return pd.read_csv(filepath)

def save_data(data, filepath):
    """Save data to CSV."""
    data.to_csv(filepath, index=False)
    print(f"✅ Data saved to {filepath}")