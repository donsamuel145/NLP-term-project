"""
Feature Extraction Module
Converts text to numerical features for machine learning
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

class FeatureExtractor:
    def __init__(self):
        self.vectorizer = None
        
    def create_character_ngrams(self, texts, ngram_range=(2, 4), max_features=1000):
        """
        Create character n-gram features (best for language identification)
        """
        print("\n" + "="*50)
        print("CREATING CHARACTER N-GRAM FEATURES")
        print("="*50)
        
        self.vectorizer = TfidfVectorizer(
            analyzer='char',           # Use character n-grams
            ngram_range=ngram_range,   # 2-4 characters
            max_features=max_features, # Limit features
            lowercase=False            # Already lowercased
        )
        
        X = self.vectorizer.fit_transform(texts)
        
        print(f"✅ Feature matrix shape: {X.shape}")
        print(f"✅ Number of features: {X.shape[1]}")
        
        return X
    
    def save_vectorizer(self, filepath='models/vectorizer.pkl'):
        """Save the trained vectorizer"""
        if self.vectorizer:
            joblib.dump(self.vectorizer, filepath)
            print(f"✅ Vectorizer saved to {filepath}")
    
    def load_vectorizer(self, filepath='models/vectorizer.pkl'):
        """Load a saved vectorizer"""
        self.vectorizer = joblib.load(filepath)
        print(f"✅ Vectorizer loaded from {filepath}")
        return self.vectorizer

if __name__ == "__main__":
    from data_loader import load_dataset
    from preprocessing import TextPreprocessor
    
    # Load and preprocess data
    df = load_dataset()
    preprocessor = TextPreprocessor()
    df = preprocessor.preprocess_dataset(df)
    
    # Extract features
    extractor = FeatureExtractor()
    X = extractor.create_character_ngrams(df['processed_text'].values)
    
    # Save vectorizer
    extractor.save_vectorizer()
    
    # Get labels
    y = df['language'].values
    
    print(f"\n📊 Final feature shape: {X.shape}")
    print(f"🏷️ Labels shape: {y.shape}")