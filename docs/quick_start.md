# Quick Start Guide

Get started with the Recommendation System in 5 minutes!

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/recommendation-system.git
cd recommendation-system

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

## Your First Recommendation

### 1. Prepare Your Data

```python
import numpy as np

# Example: 1000 users, 5000 products, 128-dimensional embeddings
n_users = 1000
n_products = 5000
embedding_dim = 128

# Generate or load your embeddings
user_embeddings = np.random.randn(n_users, embedding_dim)
product_embeddings = np.random.randn(n_products, embedding_dim)
```

### 2. Create a Content-Based Recommender

```python
from src.models.content_based import ContentBasedRecommender

# Initialize recommender
recommender = ContentBasedRecommender(
    user_embeddings=user_embeddings,
    product_embeddings=product_embeddings,
    n_jobs=-1  # Use all CPU cores
)

# Get recommendations for user 0
recommendations = recommender.recommend(user_id=0, top_k=10)
print(f"Top 10 products for user 0: {recommendations}")
```

### 3. Create a User-Based Recommender

```python
from src.models.user_based import UserBasedRecommender

# Create interaction matrix (1000 users × 5000 products)
# 1 = user interacted with product, 0 = no interaction
interactions = np.random.randint(0, 2, (n_users, n_products))

# Initialize recommender
recommender = UserBasedRecommender(
    interaction_matrix=interactions,
    k_neighbors=50,
    similarity_metric='cosine'
)

# Get recommendations
recommendations = recommender.recommend(user_id=0, top_k=10)
print(f"Top 10 products for user 0: {recommendations}")
```

## Real-World Example: E-commerce

```python
from src.utils.encoders import TFIDFEncoder
from src.models.content_based import ContentBasedRecommender

# Your product descriptions
products = [
    "Laptop gaming high performance",
    "Wireless bluetooth mouse",
    "Mechanical keyboard RGB",
    "USB-C charging cable",
    # ... more products
]

# Encode products using TF-IDF
encoder = TFIDFEncoder(max_features=512)
product_embeddings = encoder.fit_transform(products)

# Create user embeddings (example: average of purchased items)
user_purchases = {
    0: [0, 2],  # User 0 bought products 0 and 2
    1: [1, 3],  # User 1 bought products 1 and 3
    # ... more users
}

# Create user embeddings from purchase history
user_embeddings = np.zeros((len(user_purchases), product_embeddings.shape[1]))
for user_id, product_ids in user_purchases.items():
    user_embeddings[user_id] = product_embeddings[product_ids].mean(axis=0)

# Initialize recommender
recommender = ContentBasedRecommender(
    user_embeddings=user_embeddings,
    product_embeddings=product_embeddings
)

# Get recommendations for user 0
recommendations = recommender.recommend(user_id=0, top_k=5)

# Display recommended products
print("Recommended products:")
for rank, product_id in enumerate(recommendations, 1):
    print(f"{rank}. {products[product_id]}")
```

## Using Semantic Embeddings

For better understanding of product descriptions:

```python
from src.utils.encoders import SentenceTransformerEncoder

# Initialize encoder with pre-trained model
encoder = SentenceTransformerEncoder(
    model_name='all-MiniLM-L6-v2',
    batch_size=32
)

# Encode products
product_embeddings = encoder.encode(products)

# Now use these embeddings with your recommender
recommender = ContentBasedRecommender(
    user_embeddings=user_embeddings,
    product_embeddings=product_embeddings
)
```

## Evaluating Your Recommendations

```python
from src.utils.evaluation import evaluate_recommendations, print_metrics

# Your recommendations
recommendations = {
    0: np.array([10, 25, 30, 45, 67]),
    1: np.array([12, 23, 34, 56, 78]),
    # ... more users
}

# Ground truth (items users actually liked)
ground_truth = {
    0: {10, 45, 100, 120},  # User 0's relevant items
    1: {12, 56, 200, 300},  # User 1's relevant items
    # ... more users
}

# Evaluate
metrics = evaluate_recommendations(
    recommendations=recommendations,
    ground_truth=ground_truth,
    k=10
)

# Print results
print_metrics(metrics)
```

## Batch Processing

For generating recommendations for many users:

```python
# Generate recommendations for multiple users at once
user_ids = list(range(100))  # First 100 users
batch_recommendations = recommender.recommend_batch(
    user_ids=user_ids,
    top_k=10
)

# Access recommendations for specific users
user_0_recs = batch_recommendations[0]
user_1_recs = batch_recommendations[1]
```

## Saving and Loading Models

```python
# Save your trained model
recommender.save_model('models/my_recommender.npz')

# Load it later
from src.models.content_based import ContentBasedRecommender
recommender = ContentBasedRecommender.load_model('models/my_recommender.npz')

# Continue using it
recommendations = recommender.recommend(user_id=0, top_k=10)
```

## Next Steps

- **Run the examples**: Check out `examples/basic_usage.py`
- **Read the docs**: See `docs/architecture.md` for system design
- **Run tests**: `pytest tests/` to verify everything works
- **Customize**: Add your own encoders, similarity metrics, or hybrid models

## Common Issues

### Issue: "Out of memory"
**Solution**: Reduce `batch_size` or use sparse matrices

```python
recommender = ContentBasedRecommender(
    user_embeddings=user_embeddings,
    product_embeddings=product_embeddings,
    batch_size=500  # Reduce from default 1000
)
```

### Issue: "Slow recommendations"
**Solution**: Enable parallel processing

```python
recommender = ContentBasedRecommender(
    user_embeddings=user_embeddings,
    product_embeddings=product_embeddings,
    n_jobs=-1  # Use all CPU cores
)
```

### Issue: "Recommendations not diverse"
**Solution**: Add randomness or use hybrid approach

```python
# Get more candidates, then sample
top_k_candidates = 50
recommendations = recommender.recommend(user_id=0, top_k=top_k_candidates)
diverse_recs = np.random.choice(recommendations, size=10, replace=False)
```

## Getting Help

- **Documentation**: See `docs/` folder
- **Examples**: See `examples/` folder
- **Issues**: Open an issue on GitHub
- **Email**: your.email@example.com

Happy recommending! 🎯
