"""
Text Preprocessing Module
Cleans and normalizes text for all four languages
"""

import re
import pandas as pd

class TextPreprocessor:
    def __init__(self):
        # Sheng slang dictionary for normalization
        self.sheng_dict = {
            'poa': 'sawa',
            'fiti': 'sawa',
            'msee': 'mtu',
            'base': 'nyumbani',
            'chill': 'pumzika',
            'mabeste': 'marafiki',
            'beste': 'rafiki',
            'story': 'ongea',
            'job': 'kazi',
            'mob': 'sana',
            'sota': 'shida',
            'kubamba': 'poa'
        }
        
    def lowercase(self, text):
        """Convert to lowercase"""
        return text.lower()
    
    def remove_punctuation(self, text):
        """Remove punctuation marks"""
        return re.sub(r'[^\w\s]', '', text)
    
    def remove_numbers(self, text):
        """Remove digits"""
        return re.sub(r'\d+', '', text)
    
    def remove_extra_spaces(self, text):
        """Remove multiple spaces and trim"""
        return ' '.join(text.split())
    
    def handle_sheng(self, text):
        """Normalize Sheng slang"""
        words = text.split()
        normalized = [self.sheng_dict.get(word, word) for word in words]
        return ' '.join(normalized)
    
    def preprocess(self, text, language=None):
        """
        Complete preprocessing pipeline
        """
        if not isinstance(text, str):
            return ""
        
        # Step 1: Lowercase
        text = self.lowercase(text)
        
        # Step 2: Remove punctuation
        text = self.remove_punctuation(text)
        
        # Step 3: Remove numbers
        text = self.remove_numbers(text)
        
        # Step 4: Handle Sheng (if applicable)
        if language == 'Sheng':
            text = self.handle_sheng(text)
        
        # Step 5: Remove extra spaces
        text = self.remove_extra_spaces(text)
        
        return text
    
    def preprocess_dataset(self, df):
        """
        Preprocess entire dataset
        """
        print("\n" + "="*50)
        print("PREPROCESSING DATASET")
        print("="*50)
        
        # Apply preprocessing to each row
        df['processed_text'] = df.apply(
            lambda row: self.preprocess(row['text'], row['language']),
            axis=1
        )
        
        # Remove empty processed texts
        df = df[df['processed_text'].str.len() > 0]
        
        print(f"✅ Preprocessed {len(df)} samples")
        
        # Show sample
        print("\n📝 Sample preprocessing:")
        for i in range(min(3, len(df))):
            print(f"\nOriginal: {df.iloc[i]['text']}")
            print(f"Processed: {df.iloc[i]['processed_text']}")
            print(f"Language: {df.iloc[i]['language']}")
        
        return df

if __name__ == "__main__":
    from data_loader import load_dataset
    
    df = load_dataset()
    preprocessor = TextPreprocessor()
    df_processed = preprocessor.preprocess_dataset(df)
    
    # Save processed data
    df_processed.to_csv('data/processed_data.csv', index=False)
    print("\n✅ Processed data saved to 'data/processed_data.csv'")