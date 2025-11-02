"""
Prediction script for sentiment analysis using trained BERT model.
"""

import argparse
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
from preprocess import SentimentPreprocessor


class SentimentPredictor:
    """Predictor for sentiment analysis."""
    
    def __init__(self, model_path='./models/sentiment_model'):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to the trained model directory
        """
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        self.label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        
        print(f"Model loaded successfully on {self.device}")
    
    def predict_single(self, text, return_probabilities=False):
        """
        Predict sentiment for a single text.
        
        Args:
            text: Text string to analyze
            return_probabilities: Whether to return probability scores
            
        Returns:
            Dictionary with sentiment and optionally probabilities
        """
        # Tokenize input
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors='pt'
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
        
        # Get predicted label
        predicted_id = torch.argmax(logits, dim=-1).item()
        predicted_label = self.label_map[predicted_id]
        
        result = {
            'text': text,
            'sentiment': predicted_label,
            'confidence': probabilities[0][predicted_id].item()
        }
        
        if return_probabilities:
            result['probabilities'] = {
                self.label_map[i]: probabilities[0][i].item()
                for i in range(len(self.label_map))
            }
        
        return result
    
    def predict_batch(self, texts, return_probabilities=False):
        """
        Predict sentiment for a batch of texts.
        
        Args:
            texts: List of text strings
            return_probabilities: Whether to return probability scores
            
        Returns:
            List of prediction results
        """
        results = []
        for text in texts:
            result = self.predict_single(text, return_probabilities)
            results.append(result)
        return results
    
    def predict_from_csv(self, input_path, output_path=None, text_column='text'):
        """
        Predict sentiment from a CSV file.
        
        Args:
            input_path: Path to input CSV file
            output_path: Path to save results CSV (optional)
            text_column: Name of the column containing text
            
        Returns:
            DataFrame with predictions
        """
        # Load data
        df = pd.read_csv(input_path)
        
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in CSV")
        
        # Make predictions
        print(f"Processing {len(df)} texts...")
        predictions = self.predict_batch(df[text_column].tolist(), return_probabilities=True)
        
        # Create results dataframe
        results = pd.DataFrame([
            {
                'text': pred['text'],
                'sentiment': pred['sentiment'],
                'confidence': pred['confidence'],
                'probability_negative': pred['probabilities']['negative'],
                'probability_neutral': pred['probabilities']['neutral'],
                'probability_positive': pred['probabilities']['positive']
            }
            for pred in predictions
        ])
        
        # Save if output path provided
        if output_path:
            results.to_csv(output_path, index=False)
            print(f"Results saved to {output_path}")
        
        return results


def main():
    """Main entry point for prediction script."""
    parser = argparse.ArgumentParser(description='Predict sentiment using trained BERT model')
    
    parser.add_argument('--model_path', type=str, default='./models/sentiment_model',
                        help='Path to trained model directory')
    
    # Either text or input file
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--text', type=str,
                       help='Single text to predict sentiment for')
    group.add_argument('--input_file', type=str,
                       help='CSV file with texts to predict')
    
    parser.add_argument('--output_file', type=str, default=None,
                        help='Output CSV file for batch predictions')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = SentimentPredictor(model_path=args.model_path)
    
    print("\n" + "=" * 80)
    print("SENTIMENT ANALYSIS PREDICTION")
    print("=" * 80)
    
    # Make predictions
    if args.text:
        # Single prediction
        print(f"\nText: {args.text}")
        result = predictor.predict_single(args.text, return_probabilities=True)
        
        print("\nResults:")
        print("-" * 80)
        print(f"Sentiment: {result['sentiment'].upper()}")
        print(f"Confidence: {result['confidence']:.4f}")
        print("\nProbabilities:")
        for label, prob in result['probabilities'].items():
            print(f"  {label.capitalize()}: {prob:.4f}")
        print("=" * 80)
    
    elif args.input_file:
        # Batch prediction
        results = predictor.predict_from_csv(
            args.input_file,
            output_path=args.output_file
        )
        
        print("\nPrediction Summary:")
        print("-" * 80)
        print(results['sentiment'].value_counts())
        print(f"\nAverage Confidence: {results['confidence'].mean():.4f}")
        print("=" * 80)


if __name__ == "__main__":
    main()


