"""
Data Loader Module
Loads and validates the dataset
"""

import pandas as pd
import os

def load_dataset(filepath='data/dataset.csv'):
    """
    Load the dataset from CSV file
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"✅ Dataset loaded: {len(df)} samples")
    print(f"📊 Languages: {df['language'].unique()}")
    print(f"📈 Distribution:\n{df['language'].value_counts()}")
    
    return df

def validate_dataset(df):
    """
    Check if dataset is balanced and has no missing values
    """
    print("\n" + "="*50)
    print("VALIDATING DATASET")
    print("="*50)
    
    # Check for missing values
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(f"⚠️ Missing values found:\n{missing}")
        df = df.dropna()
    
    # Check language distribution
    lang_counts = df['language'].value_counts()
    print(f"\n📊 Language Distribution:")
    for lang, count in lang_counts.items():
        print(f"   {lang}: {count} samples")
    
    # Check text lengths
    df['text_length'] = df['text'].str.len()
    print(f"\n📏 Average text length: {df['text_length'].mean():.0f} characters")
    
    return df

if __name__ == "__main__":
    df = load_dataset()
    df = validate_dataset(df)