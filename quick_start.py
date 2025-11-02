"""
Quick start script to demonstrate the sentiment analysis system.
This script creates sample data, trains a model, and makes predictions.
"""

import os
import sys
from create_sample_data import create_sample_dataset
from train import train_model
from predict import SentimentPredictor


def main():
    """Run a complete demo of the sentiment analysis system."""
    
    print("=" * 80)
    print("SENTIMENT ANALYSIS SYSTEM - QUICK START DEMO")
    print("=" * 80)
    
    # Step 1: Create sample dataset
    print("\n[STEP 1/4] Creating sample dataset...")
    print("-" * 80)
    sample_file = 'quick_start_data.csv'
    
    try:
        create_sample_dataset(sample_file, num_samples=300)
    except Exception as e:
        print(f"Error creating sample dataset: {e}")
        print("Using existing file if available...")
    
    if not os.path.exists(sample_file):
        print(f"ERROR: Could not create {sample_file}")
        sys.exit(1)
    
    # Step 2: Train model
    print("\n[STEP 2/4] Training BERT model...")
    print("-" * 80)
    print("Note: This will download the BERT model (~500MB) on first run.")
    print("Training may take several minutes...")
    
    model_dir = './models/quick_start_model'
    os.makedirs(model_dir, exist_ok=True)
    
    try:
        train_model(
            data_path=sample_file,
            output_dir=model_dir,
            epochs=2,  # Reduced for quick demo
            batch_size=8,
            learning_rate=2e-5,
            max_length=128,
            early_stopping_patience=2
        )
    except Exception as e:
        print(f"\nERROR during training: {e}")
        print("\nPossible issues:")
        print("1. BERT model download failed (check internet connection)")
        print("2. Insufficient memory (try reducing batch_size)")
        print("3. Missing dependencies (run: pip install -r requirements.txt)")
        sys.exit(1)
    
    # Step 3: Make predictions
    print("\n[STEP 3/4] Making predictions...")
    print("-" * 80)
    
    try:
        predictor = SentimentPredictor(model_path=model_dir)
    except Exception as e:
        print(f"ERROR loading model: {e}")
        sys.exit(1)
    
    # Test sentences
    test_sentences = [
        "This product is absolutely amazing! I love it!",
        "Worst purchase ever. Complete waste of money.",
        "It's okay, nothing special really.",
        "Best thing I've ever bought! Highly recommend!",
        "Terrible quality and broke after two uses.",
        "It works fine, does what it's supposed to do.",
        "Excellent service and fast shipping!",
        "Very disappointed with this purchase.",
        "Average product, meets basic expectations.",
        "Outstanding quality and great value!"
    ]
    
    print("\nMaking predictions on test sentences...")
    for sentence in test_sentences:
        result = predictor.predict_single(sentence, return_probabilities=True)
        print(f"\nText: {sentence}")
        print(f"Sentiment: {result['sentiment'].upper()} (Confidence: {result['confidence']:.2%})")
    
    # Step 4: Summary
    print("\n[STEP 4/4] Summary")
    print("-" * 80)
    print("✓ Sample dataset created")
    print("✓ BERT model trained")
    print("✓ Predictions made successfully")
    print("\nYour sentiment analysis system is ready!")
    print("\nNext steps:")
    print("1. Train on your own data:")
    print("   python train.py --data_path your_data.csv")
    print("\n2. Make predictions:")
    print("   python predict.py --text 'Your text here'")
    print("\n3. Batch predictions:")
    print("   python predict.py --input_file test.csv --output_file results.csv")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()


