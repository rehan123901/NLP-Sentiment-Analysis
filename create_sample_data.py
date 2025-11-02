"""
Create sample dataset for sentiment analysis training.
"""

import pandas as pd
import random


def create_sample_dataset(output_path='sample_data.csv', num_samples=1000):
    """
    Create a sample dataset with product reviews.
    
    Args:
        output_path: Path to save the CSV file
        num_samples: Number of samples to generate
    """
    
    # Sample texts with labels
    sample_texts = [
        # Negative examples
        ("This product is terrible and not worth the money.", 0),
        ("Worst purchase I've ever made. Complete waste of time.", 0),
        ("Poor quality and broke after a few uses.", 0),
        ("Very disappointed with this purchase.", 0),
        ("Does not work as advertised. Very frustrating.", 0),
        ("Customer service was unhelpful and rude.", 0),
        ("Returned this immediately. Horrible product.", 0),
        ("Save your money. This is garbage.", 0),
        ("Extremely slow shipping and damaged product.", 0),
        ("Not satisfied at all with this item.", 0),
        
        # Neutral examples
        ("It's okay, nothing special.", 1),
        ("Decent product for the price.", 1),
        ("Average quality, gets the job done.", 1),
        ("Could be better, could be worse.", 1),
        ("Not impressed but also not disappointed.", 1),
        ("Meets basic expectations, nothing more.", 1),
        ("Fairly standard, no complaints.", 1),
        ("It's fine for what it is.", 1),
        ("Average product, nothing to write home about.", 1),
        ("Does what it's supposed to, nothing special.", 1),
        
        # Positive examples
        ("Excellent product! Highly recommend!", 2),
        ("Love this! Better than expected.", 2),
        ("Amazing quality and fast shipping.", 2),
        ("Best purchase I've made this year!", 2),
        ("Outstanding product, worth every penny.", 2),
        ("Great value for money. Very satisfied!", 2),
        ("Exactly what I needed and more!", 2),
        ("Perfect! Exceeded my expectations.", 2),
        ("Fantastic product with excellent support.", 2),
        ("Couldn't be happier with this purchase!", 2),
    ]
    
    # Additional templates for variation
    negative_templates = [
        "This {} is awful and {}.",
        "The {} quality is poor and {}.",
        "Don't buy this {}, it {}.",
        "Very unhappy with this {}, {}.",
        "The {} is terrible, {}."
    ]
    
    neutral_templates = [
        "The {} is decent, {}.",
        "This {} is okay, {}.",
        "Average {} that {}.",
        "Standard {} quality, {}.",
        "The {} does its job, {}."
    ]
    
    positive_templates = [
        "Great {}! {}!",
        "Excellent {} that {}!",
        "Love this {}, it {}!",
        "Wonderful {} with {}!",
        "Best {} I've ever bought, {}!"
    ]
    
    products = ['item', 'product', 'device', 'tool', 'gadget', 'service', 'product', 'item']
    
    negative_endings = ["broke quickly", "stopped working", "is defective", "has issues", "is unreliable"]
    neutral_endings = ["works fine", "does its job", "is acceptable", "is adequate", "works okay"]
    positive_endings = ["works perfectly", "exceeded expectations", "is amazing", "is fantastic", "is outstanding"]
    
    # Combine all templates
    all_samples = sample_texts.copy()
    
    # Generate additional samples
    for _ in range(num_samples - len(sample_texts)):
        template_type = random.choice(['negative', 'neutral', 'positive'])
        
        if template_type == 'negative':
            template = random.choice(negative_templates)
            ending = random.choice(negative_endings)
            product = random.choice(products)
            text = template.format(product, ending)
            label = 0
        elif template_type == 'neutral':
            template = random.choice(neutral_templates)
            ending = random.choice(neutral_endings)
            product = random.choice(products)
            text = template.format(product, ending)
            label = 1
        else:  # positive
            template = random.choice(positive_templates)
            ending = random.choice(positive_endings)
            product = random.choice(products)
            text = template.format(product, ending)
            label = 2
        
        all_samples.append((text, label))
    
    # Shuffle samples
    random.shuffle(all_samples)
    
    # Create DataFrame
    df = pd.DataFrame(all_samples, columns=['text', 'label'])
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Sample dataset created: {output_path}")
    print(f"Total samples: {len(df)}")
    print(f"\nLabel distribution:")
    print(df['label'].value_counts().sort_index())
    
    # Show sample rows
    print("\nSample rows:")
    print(df.head(10).to_string(index=False))


def create_realistic_dataset(output_path='realistic_data.csv', num_samples=500):
    """
    Create a more realistic dataset with varied product reviews.
    
    Args:
        output_path: Path to save the CSV file
        num_samples: Number of samples to generate
    """
    
    realistic_reviews = [
        # Negative reviews
        ("Ordered this hoping it would work, but it arrived broken. Packaging was poor.", 0),
        ("Waste of money. Stopped working after two weeks. No refund policy sucks.", 0),
        ("Poor customer service. They refused to help me when I had issues.", 0),
        ("Cheaply made and feels like it will break any moment. Not recommended.", 0),
        ("Doesn't match the description at all. Very misleading product listing.", 0),
        ("Took forever to arrive and when it did, it was the wrong item.", 0),
        ("Absolutely terrible quality. You get what you pay for I guess.", 0),
        ("This thing is more trouble than it's worth. Save yourself the headache.", 0),
        
        # Neutral reviews
        ("It works, but nothing spectacular. Fine for basic use.", 1),
        ("Decent product. Does what it says on the box, nothing more.", 1),
        ("Average build quality. Price is reasonable but nothing special.", 1),
        ("It's okay. Gets the job done but don't expect miracles.", 1),
        ("Standard product for standard tasks. No complaints here.", 1),
        ("Fair quality. Could be better, could definitely be worse.", 1),
        ("Meets expectations but doesn't exceed them. Standard stuff.", 1),
        ("Does its job. Not amazing, not terrible, just adequate.", 1),
        
        # Positive reviews
        ("Amazing product! Works exactly as described and great quality.", 2),
        ("Excellent value for money. Very happy with this purchase!", 2),
        ("Quick shipping and product arrived in perfect condition. Love it!", 2),
        ("Best thing I've bought this year. Highly recommend to anyone!", 2),
        ("Exceeded my expectations! Great quality and easy to use.", 2),
        ("Fantastic product with excellent build quality. Worth every cent!", 2),
        ("Couldn't be happier! Fast delivery and the product is perfect.", 2),
        ("Outstanding quality and service. Will definitely buy again!", 2),
        ("This is exactly what I needed! Great product, great price!", 2),
        ("Top notch quality. Very impressed and would buy again!", 2),
    ]
    
    # Create more samples by paraphrasing
    samples_needed = num_samples - len(realistic_reviews)
    
    for _ in range(samples_needed):
        # Duplicate and slightly modify existing reviews
        original_text, label = random.choice(realistic_reviews)
        variations = [
            original_text,
            original_text.capitalize() if not original_text[0].isupper() else original_text.lower().capitalize(),
            original_text.replace(".", "!") if random.random() < 0.5 else original_text,
            original_text + " Highly recommend!" if label == 2 and random.random() < 0.3 else original_text,
        ]
        text = random.choice(variations)
        realistic_reviews.append((text, label))
    
    # Shuffle
    random.shuffle(realistic_reviews)
    
    # Create DataFrame
    df = pd.DataFrame(realistic_reviews[:num_samples], columns=['text', 'label'])
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Realistic dataset created: {output_path}")
    print(f"Total samples: {len(df)}")
    print(f"\nLabel distribution:")
    print(df['label'].value_counts().sort_index())


if __name__ == "__main__":
    import sys
    
    # Create sample dataset
    print("Creating sample dataset...")
    create_sample_dataset('sample_data.csv', num_samples=1000)
    
    print("\n" + "=" * 80 + "\n")
    
    # Create realistic dataset
    print("Creating realistic dataset...")
    create_realistic_dataset('realistic_data.csv', num_samples=500)


