"""
Training script for fine-tuning BERT on sentiment analysis tasks.
"""

import argparse
import os
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from transformers import DataCollatorWithPadding
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import torch
from preprocess import SentimentPreprocessor
import json


def compute_metrics(eval_pred):
    """
    Compute evaluation metrics.
    
    Args:
        eval_pred: Predictions and labels
        
    Returns:
        Dictionary of metrics
    """
    predictions, labels = eval_pred
    
    # Get predicted labels
    predictions = np.argmax(predictions, axis=1)
    
    # Calculate metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    accuracy = accuracy_score(labels, predictions)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


def train_model(
    data_path,
    output_dir='./models/sentiment_model',
    model_name='bert-base-uncased',
    epochs=3,
    batch_size=16,
    learning_rate=2e-5,
    max_length=128,
    early_stopping_patience=3
):
    """
    Train a BERT model for sentiment analysis.
    
    Args:
        data_path: Path to CSV file with training data
        output_dir: Directory to save the trained model
        model_name: Name of the pre-trained model
        epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate for fine-tuning
        max_length: Maximum sequence length
        early_stopping_patience: Number of epochs to wait before early stopping
    """
    print("=" * 80)
    print("SENTIMENT ANALYSIS MODEL TRAINING")
    print("=" * 80)
    
    # Initialize preprocessor
    print("\n1. Initializing preprocessor...")
    preprocessor = SentimentPreprocessor(model_name=model_name, max_length=max_length)
    
    # Load and preprocess data
    print("\n2. Loading and preprocessing data...")
    dataset_dict = preprocessor.load_and_preprocess(data_path)
    
    # Print dataset statistics
    print(f"\nDataset Statistics:")
    print(f"  Train size: {len(dataset_dict['train'])}")
    print(f"  Test size: {len(dataset_dict['test'])}")
    
    counts = preprocessor.get_label_counts(dataset_dict)
    print("\n  Label Distribution:")
    for split in ['train', 'test']:
        print(f"\n    {split.upper()}:")
        for label, count in sorted(counts.get(split, {}).items()):
            label_name = ['negative', 'neutral', 'positive'][label]
            print(f"      {label_name}: {count}")
    
    # Load model and tokenizer
    print(f"\n3. Loading model: {model_name}...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label={0: 'negative', 1: 'neutral', 2: 'positive'},
        label2id={'negative': 0, 'neutral': 1, 'positive': 2}
    )
    
    # Data collator
    data_collator = DataCollatorWithPadding(
        tokenizer=preprocessor.tokenizer,
        padding=True,
        max_length=max_length
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=500,
        weight_decay=0.01,
        learning_rate=learning_rate,
        logging_dir=f'{output_dir}/logs',
        logging_steps=100,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        greater_is_better=True,
        save_total_limit=2,
        push_to_hub=False,
        report_to='none'
    )
    
    # Initialize trainer
    print("\n4. Initializing trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset_dict['train'],
        eval_dataset=dataset_dict['test'],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)]
    )
    
    # Train model
    print("\n5. Training model...")
    print("This may take several minutes depending on your hardware...")
    trainer.train()
    
    # Evaluate model
    print("\n6. Evaluating model...")
    eval_results = trainer.evaluate()
    
    print("\nEvaluation Results:")
    print("=" * 80)
    for key, value in eval_results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
    
    # Save model
    print(f"\n7. Saving model to {output_dir}...")
    trainer.save_model()
    preprocessor.tokenizer.save_pretrained(output_dir)
    
    # Save training info
    training_info = {
        'model_name': model_name,
        'epochs': epochs,
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'max_length': max_length,
        'train_size': len(dataset_dict['train']),
        'test_size': len(dataset_dict['test']),
        'final_metrics': {k: float(v) for k, v in eval_results.items() if isinstance(v, (int, float))}
    }
    
    with open(f'{output_dir}/training_info.json', 'w') as f:
        json.dump(training_info, f, indent=2)
    
    print("\n" + "=" * 80)
    print("Training completed successfully!")
    print("=" * 80)
    
    # Make predictions on test set for confusion matrix
    print("\nGenerating confusion matrix...")
    predictions = trainer.predict(dataset_dict['test'])
    y_pred = np.argmax(predictions.predictions, axis=1)
    y_true = predictions.label_ids
    
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print("                 Predicted")
    print("            Negative Neutral Positive")
    print(f"Negative      {cm[0][0]:6d} {cm[0][1]:6d} {cm[0][2]:8d}")
    print(f"Neutral       {cm[1][0]:6d} {cm[1][1]:6d} {cm[1][2]:8d}")
    print(f"Positive      {cm[2][0]:6d} {cm[2][1]:6d} {cm[2][2]:8d}")


def main():
    """Main entry point for training script."""
    parser = argparse.ArgumentParser(description='Train BERT model for sentiment analysis')
    
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to CSV file with training data')
    parser.add_argument('--output_dir', type=str, default='./models/sentiment_model',
                        help='Directory to save the trained model')
    parser.add_argument('--model_name', type=str, default='bert-base-uncased',
                        help='Name of the pre-trained model to use')
    parser.add_argument('--epochs', type=int, default=3,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--max_length', type=int, default=128,
                        help='Maximum sequence length')
    parser.add_argument('--early_stopping', type=int, default=3,
                        help='Early stopping patience')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Train model
    train_model(
        data_path=args.data_path,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        early_stopping_patience=args.early_stopping
    )


if __name__ == "__main__":
    main()

