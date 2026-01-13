"""
Unit tests for Content-Based Recommender

Author: Your Name
Date: January 2025
"""

import pytest
import numpy as np
from src.models.content_based import ContentBasedRecommender


@pytest.fixture
def sample_data():
    """Create sample data for testing"""
    np.random.seed(42)
    n_users = 100
    n_products = 500
    embedding_dim = 64
    
    user_embeddings = np.random.randn(n_users, embedding_dim)
    product_embeddings = np.random.randn(n_products, embedding_dim)
    
    return user_embeddings, product_embeddings


def test_initialization(sample_data):
    """Test recommender initialization"""
    user_emb, prod_emb = sample_data
    
    recommender = ContentBasedRecommender(
        user_embeddings=user_emb,
        product_embeddings=prod_emb
    )
    
    assert recommender.n_users == 100
    assert recommender.n_products == 500
    assert recommender.embedding_dim == 64


def test_dimension_mismatch():
    """Test that mismatched dimensions raise error"""
    user_emb = np.random.randn(10, 64)
    prod_emb = np.random.randn(20, 128)  # Different dimension
    
    with pytest.raises(ValueError):
        ContentBasedRecommender(
            user_embeddings=user_emb,
            product_embeddings=prod_emb
        )


def test_single_recommendation(sample_data):
    """Test single user recommendation"""
    user_emb, prod_emb = sample_data
    
    recommender = ContentBasedRecommender(
        user_embeddings=user_emb,
        product_embeddings=prod_emb
    )
    
    recommendations = recommender.recommend(user_id=0, top_k=10)
    
    assert len(recommendations) == 10
    assert recommendations.dtype == np.int64
    assert len(set(recommendations)) == 10  # All unique


def test_batch_recommendation(sample_data):
    """Test batch recommendations"""
    user_emb, prod_emb = sample_data
    
    recommender = ContentBasedRecommender(
        user_embeddings=user_emb,
        product_embeddings=prod_emb
    )
    
    user_ids = [0, 1, 2, 3, 4]
    batch_recs = recommender.recommend_batch(user_ids=user_ids, top_k=5)
    
    assert len(batch_recs) == 5
    for uid in user_ids:
        assert uid in batch_recs
        assert len(batch_recs[uid]) == 5


def test_similar_items(sample_data):
    """Test similar items functionality"""
    user_emb, prod_emb = sample_data
    
    recommender = ContentBasedRecommender(
        user_embeddings=user_emb,
        product_embeddings=prod_emb
    )
    
    similar_items = recommender.get_similar_items(item_id=0, top_k=5)
    
    assert len(similar_items) == 5
    assert 0 not in similar_items  # Item itself should be excluded


def test_return_scores(sample_data):
    """Test returning similarity scores"""
    user_emb, prod_emb = sample_data
    
    recommender = ContentBasedRecommender(
        user_embeddings=user_emb,
        product_embeddings=prod_emb
    )
    
    recs, scores = recommender.recommend(
        user_id=0,
        top_k=10,
        return_scores=True
    )
    
    assert len(recs) == len(scores)
    assert np.all(scores[:-1] >= scores[1:])  # Scores should be descending


def test_user_history(sample_data):
    """Test user history tracking"""
    user_emb, prod_emb = sample_data
    
    recommender = ContentBasedRecommender(
        user_embeddings=user_emb,
        product_embeddings=prod_emb
    )
    
    # Update history
    recommender.update_user_history(user_id=0, item_ids=[1, 2, 3])
    
    # Get recommendations (should exclude seen items)
    recs = recommender.recommend(user_id=0, top_k=10, exclude_seen=True)
    
    assert 1 not in recs
    assert 2 not in recs
    assert 3 not in recs


def test_save_load_model(sample_data, tmp_path):
    """Test model saving and loading"""
    user_emb, prod_emb = sample_data
    
    recommender1 = ContentBasedRecommender(
        user_embeddings=user_emb,
        product_embeddings=prod_emb
    )
    
    # Save model
    model_path = tmp_path / "test_model.npz"
    recommender1.save_model(str(model_path))
    
    # Load model
    recommender2 = ContentBasedRecommender.load_model(str(model_path))
    
    # Compare recommendations
    recs1 = recommender1.recommend(user_id=0, top_k=10)
    recs2 = recommender2.recommend(user_id=0, top_k=10)
    
    np.testing.assert_array_equal(recs1, recs2)


def test_invalid_user_id(sample_data):
    """Test that invalid user IDs raise errors"""
    user_emb, prod_emb = sample_data
    
    recommender = ContentBasedRecommender(
        user_embeddings=user_emb,
        product_embeddings=prod_emb
    )
    
    with pytest.raises(ValueError):
        recommender.recommend(user_id=1000)  # Out of range
    
    with pytest.raises(ValueError):
        recommender.recommend(user_id=-1)  # Negative


def test_normalization():
    """Test that embeddings are properly normalized"""
    user_emb = np.random.randn(10, 32)
    prod_emb = np.random.randn(20, 32)
    
    recommender = ContentBasedRecommender(
        user_embeddings=user_emb,
        product_embeddings=prod_emb,
        normalize_embeddings=True
    )
    
    # Check that embeddings have unit norm
    user_norms = np.linalg.norm(recommender.user_embeddings, axis=1)
    prod_norms = np.linalg.norm(recommender.product_embeddings, axis=1)
    
    np.testing.assert_array_almost_equal(user_norms, np.ones(10))
    np.testing.assert_array_almost_equal(prod_norms, np.ones(20))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
