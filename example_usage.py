"""
Example usage demonstrating how to use the sentiment analysis system
programmatically in your own code.
"""

import pandas as pd
from preprocess import SentimentPreprocessor
from predict import SentimentPredictor


def example_preprocessing():
    """Example of using the preprocessor."""
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Data Preprocessing")
    print("=" * 80)
    
    # Initialize preprocessor
    preprocessor = SentimentPreprocessor(model_name='bert-base-uncased', max_length=128)
    
    # Clean text
    sample_texts = [
        "This product is AMAZING!!! http://example.com",
        "   Terrible   quality   ",
        "It's okay, nothing special."
    ]
    
    print("\nOriginal texts:")
    for text in sample_texts:
        print(f"  - {text}")
    
    cleaned = [preprocessor.clean_text(text) for text in sample_texts]
    print("\nCleaned texts:")
    for text in cleaned:
        print(f"  - {text}")
    
    # Tokenize
    print("\nTokenizing...")
    encodings = preprocessor.tokenize_data(sample_texts)
    print(f"Input IDs shape: {len(encodings['input_ids'])} sequences")
    print(f"First input IDs: {encodings['input_ids'][0][:10]}...")


def example_prediction():
    """Example of making predictions."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Making Predictions")
    print("=" * 80)
    
    # Note: This requires a trained model
    model_path = './models/sentiment_model'
    
    try:
        predictor = SentimentPredictor(model_path=model_path)
        
        # Single prediction
        print("\nSingle text prediction:")
        text = "This is the best product I've ever bought!"
        result = predictor.predict_single(text, return_probabilities=True)
        
        print(f"\nText: {text}")
        print(f"Sentiment: {result['sentiment'].upper()}")
        print(f"Confidence: {result['confidence']:.2%}")
        print("\nProbabilities:")
        for label, prob in result['probabilities'].items():
            print(f"  {label.capitalize()}: {prob:.2%}")
        
        # Batch prediction
        print("\nBatch predictions:")
        texts = [
            "Amazing quality and fast shipping!",
            "Completely useless, waste of money.",
            "It's okay I guess."
        ]
        
        results = predictor.predict_batch(texts, return_probabilities=True)
        for r in results:
            print(f"\n'{r['text']}'")
            print(f"  → {r['sentiment'].upper()} ({r['confidence']:.2%})")
        
    except Exception as e:
        print(f"\nNote: Model not found at {model_path}")
        print("Train a model first using: python train.py --data_path sample_data.csv")


def example_custom_data():
    """Example of working with custom data."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Working with Custom Data")
    print("=" * 80)
    
    # Create custom data
    custom_data = {
        'text': [
            "The movie was boring and predictable.",
            "Absolutely loved every minute of it!",
            "It was okay, could have been better.",
            "Worst film I've ever seen.",
            "Masterpiece! Everyone should watch this."
        ],
        'label': [0, 2, 1, 0, 2]  # negative, positive, neutral, negative, positive
    }
    
    df = pd.DataFrame(custom_data)
    
    # Save to CSV
    csv_path = 'custom_data.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nCreated custom dataset: {csv_path}")
    print(f"Shape: {df.shape}")
    print("\nData preview:")
    print(df.head())
    
    # Use with preprocessor
    print("\nPreprocessing custom data...")
    preprocessor = SentimentPreprocessor()
    dataset_dict = preprocessor.load_and_preprocess(csv_path, test_size=0.2)
    
    print(f"\nTrain size: {len(dataset_dict['train'])}")
    print(f"Test size: {len(dataset_dict['test'])}")
    
    # Clean up
    import os
    if os.path.exists(csv_path):
        os.remove(csv_path)
        print(f"\nCleaned up: {csv_path}")


def example_programmatic_training():
    """Example of using the training function programmatically."""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Programmatic Training")
    print("=" * 80)
    
    print("\nYou can import and use the train function like this:")
    print("""
from train import train_model

train_model(
    data_path='your_data.csv',
    output_dir='./models/my_model',
    epochs=3,
    batch_size=16,
    learning_rate=2e-5
)
""")
    
    print("Or use it from command line:")
    print("python train.py --data_path your_data.csv --epochs 3 --batch_size 16")


def main():
    """Run all examples."""
    print("=" * 80)
    print("SENTIMENT ANALYSIS SYSTEM - PROGRAMMATIC USAGE EXAMPLES")
    print("=" * 80)
    
    example_preprocessing()
    example_prediction()
    example_custom_data()
    example_programmatic_training()
    
    print("\n" + "=" * 80)
    print("Examples completed!")
    print("=" * 80)
    
    print("\nFor more information, see README.md")


if __name__ == "__main__":
    main()


