# Sentiment Analysis with BERT

A complete sentiment analysis system using BERT transformers to classify text into positive, negative, or neutral sentiments.

## Features

- Fine-tuned BERT model for sentiment classification
- Comprehensive data preprocessing pipeline
- Support for domain-specific fine-tuning
- Easy-to-use prediction interface
- Model evaluation and metrics

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this repository

2. Install required packages:
```bash
pip install -r requirements.txt
```

**Note**: On first run, the BERT model (~500MB) will be downloaded automatically.

## Quick Start

Run the demo with sample data:

```bash
python quick_start.py
```

This will:
1. Create a sample dataset
2. Train a BERT model
3. Make predictions on example texts

## Usage

### 1. Prepare Your Data

Create a CSV file with two columns:
- `text`: The text to analyze
- `label`: The sentiment label (0: negative, 1: neutral, 2: positive)

Example:
```csv
text,label
"This product is amazing!",2
"I hate this service",0
"Not bad, not great",1
```

Or generate sample data:
```bash
python create_sample_data.py
```

### 2. Train the Model

```bash
python train.py --data_path your_data.csv --epochs 3 --batch_size 16
```

Options:
- `--data_path`: Path to your CSV file (required)
- `--output_dir`: Where to save the trained model (default: `./models/sentiment_model`)
- `--model_name`: BERT model to use (default: `bert-base-uncased`)
- `--epochs`: Number of training epochs (default: 3)
- `--batch_size`: Batch size (default: 16)
- `--learning_rate`: Learning rate (default: 2e-5)
- `--early_stopping`: Early stopping patience (default: 3)

### 3. Make Predictions

Single prediction:
```bash
python predict.py --text "I love this product!"
```

Batch prediction from CSV:
```bash
python predict.py --input_file test_data.csv --output_file results.csv
```

Options:
- `--model_path`: Path to trained model (default: `./models/sentiment_model`)
- `--text`: Single text to analyze
- `--input_file`: CSV file with texts to analyze
- `--output_file`: Where to save batch results

## Project Structure

```
python4/
├── requirements.txt          # Python dependencies
├── README.md                # This file
├── train.py                 # Model training script
├── predict.py               # Prediction script
├── preprocess.py            # Data preprocessing utilities
├── create_sample_data.py    # Generate sample dataset
└── models/                  # Saved models directory
```

## Model Architecture

- **Base Model**: `bert-base-uncased` (12-layer, 768-hidden, 12-heads, 110M parameters)
- **Task**: Sequence Classification (3 classes: negative, neutral, positive)
- **Fine-tuning**: Domain-specific data with early stopping
- **Optimization**: AdamW with learning rate scheduling
- **Tokenization**: BERT tokenizer with 128 token max length

## Requirements

- PyTorch 2.0+
- Transformers 4.30+
- Datasets 2.12+
- Pandas 2.0+
- scikit-learn 1.3+

## Example Output

After training, you'll see evaluation metrics:

```
Evaluation Results:
accuracy: 0.9234
f1: 0.9231
precision: 0.9238
recall: 0.9234

Confusion Matrix:
                 Predicted
            Negative Neutral Positive
Negative        152     10       8
Neutral          5    145      15
Positive         3      8     162
```

## Use Cases

- **Product Reviews**: Analyze customer feedback on products
- **Social Media**: Classify posts and comments
- **Customer Support**: Prioritize tickets by sentiment
- **Market Research**: Understand public opinion
- **Content Moderation**: Identify harmful content

## Performance Tips

1. **Batch Size**: Use larger batches (32-64) if you have GPU memory
2. **Learning Rate**: Reduce to 1e-5 for very small datasets
3. **Epochs**: More epochs may help for large datasets
4. **Data Quality**: Cleaner, more balanced data improves performance
5. **GPU**: Using CUDA significantly speeds up training

## License

MIT

