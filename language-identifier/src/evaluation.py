"""
Model Evaluation Module
Generates performance metrics and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support
import joblib

class ModelEvaluator:
    def __init__(self):
        self.results_dir = 'evaluation_results'
        
    def plot_confusion_matrix(self, y_true, y_pred, labels):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix - Language Identification')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/confusion_matrix.png')
        plt.show()
        
        return cm
    
    def plot_model_comparison(self, results_df):
        """Plot model comparison bar chart"""
        plt.figure(figsize=(10, 6))
        
        models = results_df['Model']
        accuracies = results_df['Accuracy']
        
        bars = plt.bar(models, accuracies, color=['#006233', '#FFD700', '#333333'])
        plt.ylim(0, 1)
        plt.ylabel('Accuracy')
        plt.title('Model Performance Comparison')
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/model_comparison.png')
        plt.show()
    
    def evaluate_model(self, model, X_test, y_test, labels):
        """Comprehensive model evaluation"""
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        
        print("\n" + "="*50)
        print("MODEL EVALUATION RESULTS")
        print("="*50)
        print(f"📊 Accuracy:  {accuracy:.4f}")
        print(f"📊 Precision: {precision:.4f}")
        print(f"📊 Recall:    {recall:.4f}")
        print(f"📊 F1-Score:  {f1:.4f}")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

if __name__ == "__main__":
    from data_loader import load_dataset
    from preprocessing import TextPreprocessor
    from feature_extraction import FeatureExtractor
    from sklearn.model_selection import train_test_split
    
    # Load data
    df = load_dataset()
    preprocessor = TextPreprocessor()
    df = preprocessor.preprocess_dataset(df)
    
    # Load vectorizer and transform
    extractor = FeatureExtractor()
    vectorizer = extractor.load_vectorizer()
    X = vectorizer.transform(df['processed_text'].values)
    y = df['language'].values
    labels = df['language'].unique()
    
    # Split data
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Load model
    model = joblib.load('models/best_model.pkl')
    
    # Evaluate
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate_model(model, X_test, y_test, labels)
    
    # Plot confusion matrix
    y_pred = model.predict(X_test)
    evaluator.plot_confusion_matrix(y_test, y_pred, labels)