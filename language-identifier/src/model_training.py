"""
Model Training Module
Trains multiple models and selects the best one
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.models = {
            'Naive Bayes': MultinomialNB(),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'SVM': LinearSVC(random_state=42, max_iter=2000)
        }
        self.trained_models = {}
        self.results = {}
        
    def train_and_evaluate(self, X, y):
        """
        Train all models and evaluate
        """
        print("\n" + "="*50)
        print("MODEL TRAINING AND EVALUATION")
        print("="*50)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"📊 Training samples: {X_train.shape[0]}")
        print(f"📊 Testing samples: {X_test.shape[0]}")
        
        results = []
        
        for name, model in self.models.items():
            print(f"\n{'='*40}")
            print(f"Training {name}...")
            print(f"{'='*40}")
            
            # Train model
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X, y, cv=5)
            
            # Store results
            result = {
                'Model': name,
                'Accuracy': accuracy,
                'CV Mean': cv_scores.mean(),
                'CV Std': cv_scores.std()
            }
            results.append(result)
            
            print(f"✅ Test Accuracy: {accuracy:.4f}")
            print(f"✅ Cross-validation: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
            
            # Show classification report
            print(f"\nClassification Report for {name}:")
            print(classification_report(y_test, y_pred))
        
        # Create results dataframe
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('Accuracy', ascending=False)
        
        print("\n" + "="*50)
        print("MODEL COMPARISON RESULTS")
        print("="*50)
        print(results_df.to_string(index=False))
        
        return results_df
    
    def save_best_model(self, results_df):
        """Save the best performing model"""
        best_model_name = results_df.iloc[0]['Model']
        best_model = self.trained_models[best_model_name]
        
        joblib.dump(best_model, 'models/best_model.pkl')
        print(f"\n✅ Best model '{best_model_name}' saved to 'models/best_model.pkl'")
        print(f"   Accuracy: {results_df.iloc[0]['Accuracy']:.4f}")
        
        return best_model_name

if __name__ == "__main__":
    from data_loader import load_dataset
    from preprocessing import TextPreprocessor
    from feature_extraction import FeatureExtractor
    
    # Load and preprocess data
    df = load_dataset()
    preprocessor = TextPreprocessor()
    df = preprocessor.preprocess_dataset(df)
    
    # Extract features
    extractor = FeatureExtractor()
    X = extractor.create_character_ngrams(df['processed_text'].values)
    y = df['language'].values
    
    # Train models
    trainer = ModelTrainer()
    results = trainer.train_and_evaluate(X, y)
    
    # Save best model and vectorizer
    best_model = trainer.save_best_model(results)
    extractor.save_vectorizer()
    
    print("\n" + "="*50)
    print("✅ TRAINING COMPLETE!")
    print("="*50)