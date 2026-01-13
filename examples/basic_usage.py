"""
Basic Usage Example for Recommendation System

This example demonstrates:
1. Creating synthetic data
2. Training content-based recommender
3. Training user-based recommender
4. Generating recommendations
5. Evaluating performance

Author: Your Name
Date: January 2025
"""

import numpy as np
from src.models.content_based import ContentBasedRecommender
from src.models.user_based import UserBasedRecommender
from src.utils.evaluation import evaluate_recommendations, print_metrics


def create_synthetic_data(
    n_users=1000,
    n_items=5000,
    embedding_dim=128,
    interaction_sparsity=0.98
):
    """
    Create synthetic data for demonstration
    
    Args:
        n_users: Number of users
        n_items: Number of items
        embedding_dim: Dimension of embeddings
        interaction_sparsity: Sparsity of interaction matrix (0-1)
        
    Returns:
        Tuple of (user_embeddings, item_embeddings, interactions)
    """
    print("Creating synthetic data...")
    
    # Random embeddings
    np.random.seed(42)
    user_embeddings = np.random.randn(n_users, embedding_dim)
    item_embeddings = np.random.randn(n_items, embedding_dim)
    
    # Normalize embeddings
    user_embeddings /= np.linalg.norm(user_embeddings, axis=1, keepdims=True)
    item_embeddings /= np.linalg.norm(item_embeddings, axis=1, keepdims=True)
    
    # Create interaction matrix (user-item)
    n_interactions = int(n_users * n_items * (1 - interaction_sparsity))
    user_indices = np.random.randint(0, n_users, n_interactions)
    item_indices = np.random.randint(0, n_items, n_interactions)
    
    interactions = np.zeros((n_users, n_items))
    interactions[user_indices, item_indices] = 1
    
    print(f"✓ Created {n_users:,} users, {n_items:,} items")
    print(f"  Interaction sparsity: {interaction_sparsity:.2%}")
    print(f"  Total interactions: {n_interactions:,}")
    
    return user_embeddings, item_embeddings, interactions


def demo_content_based():
    """Demonstrate content-based filtering"""
    print("\n" + "="*60)
    print("CONTENT-BASED FILTERING DEMO")
    print("="*60)
    
    # Create data
    user_emb, item_emb, _ = create_synthetic_data(
        n_users=500,
        n_items=2000,
        embedding_dim=64
    )
    
    # Initialize recommender
    print("\n1. Initializing Content-Based Recommender...")
    recommender = ContentBasedRecommender(
        user_embeddings=user_emb,
        product_embeddings=item_emb,
        batch_size=100,
        n_jobs=-1
    )
    
    # Single user recommendations
    print("\n2. Generating recommendations for single user...")
    user_id = 0
    recommendations = recommender.recommend(user_id=user_id, top_k=10)
    print(f"   Top 10 recommendations for user {user_id}:")
    print(f"   {recommendations}")
    
    # Batch recommendations
    print("\n3. Generating batch recommendations...")
    user_ids = [0, 1, 2, 3, 4]
    batch_recs = recommender.recommend_batch(user_ids=user_ids, top_k=5)
    print(f"   Generated recommendations for {len(batch_recs)} users")
    for uid, recs in batch_recs.items():
        print(f"   User {uid}: {recs}")
    
    # Similar items
    print("\n4. Finding similar items...")
    item_id = 100
    similar_items = recommender.get_similar_items(item_id=item_id, top_k=5)
    print(f"   Items similar to item {item_id}:")
    print(f"   {similar_items}")
    
    # Save model
    print("\n5. Saving model...")
    recommender.save_model('/tmp/content_based_model.npz')
    
    print("\n✓ Content-Based Demo Complete!")


def demo_user_based():
    """Demonstrate user-based collaborative filtering"""
    print("\n" + "="*60)
    print("USER-BASED COLLABORATIVE FILTERING DEMO")
    print("="*60)
    
    # Create data
    _, _, interactions = create_synthetic_data(
        n_users=500,
        n_items=2000,
        interaction_sparsity=0.95
    )
    
    # Initialize recommender
    print("\n1. Initializing User-Based Recommender...")
    recommender = UserBasedRecommender(
        interaction_matrix=interactions,
        k_neighbors=30,
        similarity_metric='cosine',
        n_jobs=-1
    )
    
    # Single user recommendations
    print("\n2. Generating recommendations for single user...")
    user_id = 0
    recommendations = recommender.recommend(user_id=user_id, top_k=10)
    print(f"   Top 10 recommendations for user {user_id}:")
    print(f"   {recommendations}")
    
    # Find similar users
    print("\n3. Finding similar users...")
    similar_users, scores = recommender.find_similar_users(user_id=user_id, k=5)
    print(f"   Users similar to user {user_id}:")
    for i, (sim_user, score) in enumerate(zip(similar_users, scores)):
        print(f"   {i+1}. User {sim_user} (similarity: {score:.4f})")
    
    # User neighborhood info
    print("\n4. Getting user neighborhood statistics...")
    neighborhood = recommender.get_user_neighborhood(user_id=user_id)
    print(f"   Average similarity: {neighborhood['avg_similarity']:.4f}")
    print(f"   Min similarity: {neighborhood['min_similarity']:.4f}")
    print(f"   Max similarity: {neighborhood['max_similarity']:.4f}")
    
    # Batch recommendations
    print("\n5. Generating batch recommendations...")
    user_ids = [0, 1, 2, 3, 4]
    batch_recs = recommender.recommend_batch(user_ids=user_ids, top_k=5)
    print(f"   Generated recommendations for {len(batch_recs)} users")
    
    # Save model
    print("\n6. Saving model...")
    recommender.save_model('/tmp/user_based_model.npz')
    
    print("\n✓ User-Based Demo Complete!")


def demo_evaluation():
    """Demonstrate evaluation metrics"""
    print("\n" + "="*60)
    print("EVALUATION METRICS DEMO")
    print("="*60)
    
    # Create synthetic recommendations and ground truth
    np.random.seed(42)
    n_users = 100
    n_items = 500
    
    # Generate recommendations
    recommendations = {
        user_id: np.random.choice(n_items, size=10, replace=False)
        for user_id in range(n_users)
    }
    
    # Generate ground truth (relevant items)
    ground_truth = {
        user_id: set(np.random.choice(n_items, size=20, replace=False))
        for user_id in range(n_users)
    }
    
    print("\n1. Evaluating recommendations...")
    metrics = evaluate_recommendations(
        recommendations=recommendations,
        ground_truth=ground_truth,
        k=10,
        n_items=n_items
    )
    
    print_metrics(metrics, title="Recommendation System Metrics")
    
    print("✓ Evaluation Demo Complete!")


def main():
    """Run all demos"""
    print("\n" + "="*60)
    print("RECOMMENDATION SYSTEM - BASIC USAGE EXAMPLES")
    print("="*60)
    
    try:
        # Content-based filtering
        demo_content_based()
        
        # User-based collaborative filtering
        demo_user_based()
        
        # Evaluation
        demo_evaluation()
        
        print("\n" + "="*60)
        print("ALL DEMOS COMPLETED SUCCESSFULLY! ✓")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
