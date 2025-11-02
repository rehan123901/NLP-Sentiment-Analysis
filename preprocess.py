"""
Data preprocessing utilities for sentiment analysis.
Handles text cleaning, tokenization, and dataset preparation.
"""

import pandas as pd
import numpy as np
from transformers import AutoTokenizer
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
import re


class SentimentPreprocessor:
    """Preprocessor for sentiment analysis data."""
    
    def __init__(self, model_name='bert-base-uncased', max_length=128):
        """
        Initialize the preprocessor.
        
        Args:
            model_name: Name of the BERT model to use for tokenization
            max_length: Maximum sequence length for the model
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length
    
    def clean_text(self, text):
        """
        Clean and preprocess text data.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if pd.isna(text) or text is None:
            return ""
        
        # Convert to string
        text = str(text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www.\S+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.!?,-]', '', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def tokenize_data(self, texts, labels=None):
        """
        Tokenize text data for BERT.
        
        Args:
            texts: List of text strings
            labels: Optional list of labels
            
        Returns:
            Dictionary with tokenized inputs
        """
        # Clean texts
        cleaned_texts = [self.clean_text(text) for text in texts]
        
        # Tokenize
        encodings = self.tokenizer(
            cleaned_texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors='np'
        )
        
        result = {
            'input_ids': encodings['input_ids'].tolist(),
            'attention_mask': encodings['attention_mask'].tolist()
        }
        
        if labels is not None:
            result['labels'] = labels.tolist()
        
        return result
    
    def load_and_preprocess(self, csv_path, test_size=0.2, random_state=42):
        """
        Load CSV data and preprocess for training.
        
        Args:
            csv_path: Path to CSV file with 'text' and 'label' columns
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
            
        Returns:
            DatasetDict with train and test splits
        """
        # Load data
        df = pd.read_csv(csv_path)
        
        # Validate columns
        if 'text' not in df.columns or 'label' not in df.columns:
            raise ValueError("CSV must contain 'text' and 'label' columns")
        
        # Remove missing values
        df = df.dropna(subset=['text', 'label'])
        
        # Convert labels to integers if needed
        if df['label'].dtype == 'object':
            label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
            df['label'] = df['label'].map(label_map)
        
        # Split data
        train_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            random_state=random_state,
            stratify=df['label']
        )
        
        # Tokenize train data
        train_encodings = self.tokenize_data(
            train_df['text'].tolist(),
            train_df['label'].values
        )
        
        # Tokenize test data
        test_encodings = self.tokenize_data(
            test_df['text'].tolist(),
            test_df['label'].values
        )
        
        # Create datasets
        train_dataset = Dataset.from_dict(train_encodings)
        test_dataset = Dataset.from_dict(test_encodings)
        
        dataset_dict = DatasetDict({
            'train': train_dataset,
            'test': test_dataset
        })
        
        return dataset_dict
    
    def get_label_counts(self, dataset_dict):
        """
        Get distribution of labels in the dataset.
        
        Args:
            dataset_dict: DatasetDict object
            
        Returns:
            Dictionary with label counts
        """
        counts = {}
        for split in ['train', 'test']:
            if split in dataset_dict:
                labels = dataset_dict[split]['labels']
                unique, counts_split = np.unique(labels, return_counts=True)
                counts[split] = dict(zip(unique, counts_split))
        return counts


def main():
    """Example usage of the preprocessor."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python preprocess.py <csv_path>")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    
    # Initialize preprocessor
    preprocessor = SentimentPreprocessor()
    
    # Load and preprocess data
    print(f"Loading data from {csv_path}...")
    dataset_dict = preprocessor.load_and_preprocess(csv_path)
    
    # Print statistics
    print("\nDataset Statistics:")
    print(f"Train size: {len(dataset_dict['train'])}")
    print(f"Test size: {len(dataset_dict['test'])}")
    
    counts = preprocessor.get_label_counts(dataset_dict)
    print("\nLabel Distribution:")
    for split, split_counts in counts.items():
        print(f"\n{split.upper()}:")
        for label, count in sorted(split_counts.items()):
            label_name = ['negative', 'neutral', 'positive'][label]
            print(f"  {label_name}: {count}")


if __name__ == "__main__":
    main()


