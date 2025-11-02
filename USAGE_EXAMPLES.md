# Usage Examples

This document provides detailed examples of how to use the sentiment analysis system.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Creating Training Data](#creating-training-data)
3. [Training a Model](#training-a-model)
4. [Making Predictions](#making-predictions)
5. [Working with Your Own Data](#working-with-your-own-data)
6. [Advanced Usage](#advanced-usage)

## Quick Start

The fastest way to get started:

```bash
# Install dependencies
pip install -r requirements.txt

# Run the complete demo
python quick_start.py
```

This will:
1. Create sample data
2. Train a BERT model
3. Make predictions

## Creating Training Data

### Option 1: Generate Sample Data

```bash
python create_sample_data.py
```

This creates two files:
- `sample_data.csv` (1000 samples)
- `realistic_data.csv` (500 samples)

### Option 2: Create Your Own Data

Create a CSV file with two columns:

```csv
text,label
"Great product, highly recommend!",2
"Terrible quality, very disappointed.",0
"Average product, nothing special.",1
"Best purchase I've ever made!",2
"Waste of money.",0
```

Label encoding:
- `0` = Negative
- `1` = Neutral  
- `2` = Positive

### Option 3: Load from Existing Data

If you have existing data in a different format:

```python
import pandas as pd

# Load your data
df = pd.read_csv('your_data.csv')

# Convert labels if needed
df['label'] = df['sentiment'].map({
    'negative': 0,
    'neutral': 1,
    'positive': 2
})

# Save in required format
df[['text', 'label']].to_csv('formatted_data.csv', index=False)
```

## Training a Model

### Basic Training

```bash
python train.py --data_path sample_data.csv
```

### Advanced Training Options

```bash
python train.py \
    --data_path your_data.csv \
    --output_dir ./models/my_model \
    --model_name bert-base-uncased \
    --epochs 5 \
    --batch_size 32 \
    --learning_rate 2e-5 \
    --max_length 256 \
    --early_stopping 3
```

### GPU Training

The system automatically detects and uses GPUs if available. To force CPU:

```python
# In train.py, modify device settings
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
```

### Monitoring Training

Training output includes:
- Loss and accuracy per epoch
- Validation metrics
- Confusion matrix
- Best model saved automatically

Example output:
```
[Epoch 1/3]
Train loss: 0.45 | Eval accuracy: 0.85
[Epoch 2/3]
Train loss: 0.23 | Eval accuracy: 0.92
[Epoch 3/3]
Train loss: 0.15 | Eval accuracy: 0.94

Best model saved with F1 score: 0.94
```

## Making Predictions

### Single Text Prediction

```bash
python predict.py --text "This product is amazing!"
```

Output:
```
Text: This product is amazing!

Results:
────────────────────────────────────────────────────────────────────────────────
Sentiment: POSITIVE
Confidence: 0.9734

Probabilities:
  Negative: 0.0132
  Neutral: 0.0134
  Positive: 0.9734
```

### Batch Prediction from CSV

Create input file `test_texts.csv`:
```csv
text
"Great product!"
"Terrible quality"
"It's okay"
```

Run prediction:
```bash
python predict.py --input_file test_texts.csv --output_file results.csv
```

Results will include:
- `text`: Original text
- `sentiment`: Predicted class
- `confidence`: Confidence score
- `probability_negative/neutral/positive`: All probabilities

### Programmatic Usage

```python
from predict import SentimentPredictor

# Load model
predictor = SentimentPredictor(model_path='./models/sentiment_model')

# Single prediction
result = predictor.predict_single(
    "I love this!", 
    return_probabilities=True
)
print(result['sentiment'])  # 'positive'
print(result['confidence'])  # 0.95

# Batch prediction
texts = ["Great!", "Terrible!", "Okay"]
results = predictor.predict_batch(texts)
for r in results:
    print(f"{r['text']} → {r['sentiment']}")
```

## Working with Your Own Data

### Preprocessing Custom Data

```python
from preprocess import SentimentPreprocessor

# Initialize
preprocessor = SentimentPreprocessor(
    model_name='bert-base-uncased',
    max_length=128
)

# Load and preprocess
dataset = preprocessor.load_and_preprocess(
    'your_data.csv',
    test_size=0.2
)

# Get statistics
counts = preprocessor.get_label_counts(dataset)
print(counts)
```

### Handling Different Text Formats

```python
from preprocess import SentimentPreprocessor

preprocessor = SentimentPreprocessor()

# Clean individual texts
dirty_texts = [
    "This is GREAT!!! http://spam.com",
    "   Too much whitespace   ",
    "Special chars: @#$%"
]

cleaned = [preprocessor.clean_text(t) for t in dirty_texts]
print(cleaned)
```

## Advanced Usage

### Custom Model Architecture

```python
from transformers import AutoModelForSequenceClassification

# Use different BERT models
model = AutoModelForSequenceClassification.from_pretrained(
    'distilbert-base-uncased',  # Faster, smaller
    num_labels=3
)

# Or use larger models for better accuracy
model = AutoModelForSequenceClassification.from_pretrained(
    'bert-large-uncased',  # More parameters
    num_labels=3
)
```

### Custom Training Loop

```python
from transformers import Trainer, TrainingArguments
from preprocess import SentimentPreprocessor

# Setup
preprocessor = SentimentPreprocessor()
dataset = preprocessor.load_and_preprocess('data.csv')
model = AutoModelForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=3)

# Custom training arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=10,
    per_device_train_batch_size=64,
    learning_rate=1e-5,
    # ... more arguments
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset['train'],
    eval_dataset=dataset['test'],
)

trainer.train()
```

### Fine-tuning on Domain-Specific Data

For domain-specific tasks (e.g., medical reviews, tech products):

1. **Collect domain-specific data**
2. **Train on larger dataset**
3. **Use domain-appropriate language models**

```bash
# Train on product reviews
python train.py --data_path product_reviews.csv --epochs 5

# Train on medical data
python train.py \
    --data_path medical_reviews.csv \
    --model_name emilyalsentzer/Bio_ClinicalBERT \
    --epochs 5
```

### Integration with Web Applications

```python
from flask import Flask, request, jsonify
from predict import SentimentPredictor

app = Flask(__name__)
predictor = SentimentPredictor('./models/sentiment_model')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data['text']
    
    result = predictor.predict_single(text, return_probabilities=True)
    
    return jsonify({
        'sentiment': result['sentiment'],
        'confidence': result['confidence'],
        'probabilities': result['probabilities']
    })

if __name__ == '__main__':
    app.run(port=5000)
```

## Troubleshooting

### Common Issues

1. **Out of Memory Error**
   - Reduce batch size: `--batch_size 8`
   - Reduce max length: `--max_length 64`
   - Use smaller model: `--model_name distilbert-base-uncased`

2. **Slow Training**
   - Enable GPU
   - Increase batch size
   - Use DistilBERT instead of BERT

3. **Poor Accuracy**
   - Check data quality
   - Train for more epochs
   - Collect more training data
   - Balance your dataset

4. **Model Not Found**
   - Train model first
   - Check model path
   - Verify model was saved successfully

## Performance Benchmarks

Expected performance on balanced datasets:

| Dataset Size | Accuracy | F1 Score | Training Time |
|-------------|----------|----------|---------------|
| 1,000 samples | 0.85-0.90 | 0.85-0.90 | ~5 min (CPU) |
| 10,000 samples | 0.90-0.95 | 0.90-0.95 | ~20 min (CPU) |
| 100,000 samples | 0.95+ | 0.95+ | ~2 hours (CPU) |

With GPU acceleration, training time is 5-10x faster.

## Next Steps

1. Collect more domain-specific data
2. Experiment with different models
3. Tune hyperparameters
4. Deploy as a service
5. Add confidence thresholds
6. Implement active learning

For more examples, see `example_usage.py`.


