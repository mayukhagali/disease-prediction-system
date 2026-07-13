import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import config

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_and_prepare_data(self, filepath):
        """Load and prepare data for training."""
        df = pd.read_csv(filepath)
        print(f"✅ Loaded data with shape: {df.shape}")
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Encode categorical variables
        df = self.encode_categorical(df)
        
        return df
    
    def handle_missing_values(self, df):
        """Handle missing values in dataset."""
        print("🔧 Handling missing values...")
        
        # Fill numeric columns with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        
        # Fill categorical columns with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].mode()[0])
        
        print(f"✅ Missing values handled")
        return df
    
    def encode_categorical(self, df):
        """Encode categorical variables."""
        print("🔧 Encoding categorical variables...")
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col != 'disease':  # Don't encode target variable here
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        print(f"✅ Categorical variables encoded")
        return df
    
    def scale_features(self, X, fit=False):
        """Scale numerical features."""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            print("✅ Features scaled (fit mode)")
        else:
            X_scaled = self.scaler.transform(X)
            print("✅ Features scaled (transform mode)")
        return X_scaled
    
    def prepare_train_test_data(self, df, target_col='disease', test_size=0.2):
        """Prepare train and test data."""
        print(f"📊 Preparing train and test data...")
        
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # Encode target variable
        le = LabelEncoder()
        y = le.fit_transform(y)
        self.label_encoders['disease'] = le
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=config.RANDOM_STATE, stratify=y
        )
        
        print(f"📈 Training set size: {X_train.shape}")
        print(f"📉 Test set size: {X_test.shape}")
        
        # Scale features
        X_train_scaled = self.scale_features(X_train, fit=True)
        X_test_scaled = self.scale_features(X_test, fit=False)
        
        return X_train_scaled, X_test_scaled, y_train, y_test