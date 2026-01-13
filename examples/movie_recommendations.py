"""
Movie Recommendations Example

This example demonstrates building a complete movie recommendation system
using the MovieLens dataset structure.

Features demonstrated:
- Loading movie data
- Creating embeddings from movie metadata
- Content-based filtering
- User-based collaborative filtering
- Evaluation metrics

Author: Your Name
Date: January 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from src.models.content_based import ContentBasedRecommender
from src.models.user_based import UserBasedRecommender
from src.utils.encoders import TFIDFEncoder, create_user_embeddings_from_purchases
from src.utils.evaluation import evaluate_recommendations, print_metrics


def create_sample_movie_data():
    """
    Create sample movie data similar to MovieLens
    
    Returns:
        Tuple of (movies_df, ratings_df)
    """
    print("Creating sample movie data...")
    
    # Sample movies with genres
    movies_data = {
        'movie_id': list(range(100)),
        'title': [f'Movie {i}' for i in range(100)],
        'genres': [
            np.random.choice(
                ['Action', 'Comedy', 'Drama', 'Sci-Fi', 'Thriller', 'Romance'],
                size=np.random.randint(1, 4),
                replace=False
            ) for _ in range(100)
        ]
    }
    
    # Convert genres to strings
    movies_data['genres'] = [
        '|'.join(genres) for genres in movies_data['genres']
    ]
    
    movies_df = pd.DataFrame(movies_data)
    
    # Sample ratings (user-movie interactions)
    n_ratings = 1000
    ratings_data = {
        'user_id': np.random.randint(0, 50, n_ratings),
        'movie_id': np.random.randint(0, 100, n_ratings),
        'rating': np.random.randint(1, 6, n_ratings),  # 1-5 stars
        'timestamp': np.random.randint(1000000, 2000000, n_ratings)
    }
    
    ratings_df = pd.DataFrame(ratings_data)
    
    # Remove duplicate user-movie pairs (keep first)
    ratings_df = ratings_df.drop_duplicates(subset=['user_id', 'movie_id'])
    
    print(f"✓ Created {len(movies_df)} movies and {len(ratings_df)} ratings")
    return movies_df, ratings_df


def build_content_based_system(movies_df: pd.DataFrame, ratings_df: pd.DataFrame):
    """
    Build content-based recommendation system
    
    Args:
        movies_df: DataFrame with movie information
        ratings_df: DataFrame with user ratings
        
    Returns:
        Trained ContentBasedRecommender
    """
    print("\n" + "="*60)
    print("BUILDING CONTENT-BASED RECOMMENDATION SYSTEM")
    print("="*60)
    
    # Step 1: Create movie embeddings from genres
    print("\n1. Creating movie embeddings from genres...")
    encoder = TFIDFEncoder(max_features=256, ngram_range=(1, 1))
    movie_texts = movies_df['title'] + ' ' + movies_df['genres'].str.replace('|', ' ')
    movie_embeddings = encoder.fit_transform(movie_texts.tolist())
    print(f"   Movie embedding shape: {movie_embeddings.shape}")
    
    # Step 2: Create user embeddings from watch history
    print("\n2. Creating user embeddings from watch history...")
    # Get movies each user has rated highly (4-5 stars)
    high_ratings = ratings_df[ratings_df['rating'] >= 4]
    user_movies = high_ratings.groupby('user_id')['movie_id'].apply(list).to_dict()
    
    # Create user embeddings
    n_users = ratings_df['user_id'].nunique()
    user_embeddings = create_user_embeddings_from_purchases(
        user_purchases=user_movies,
        product_embeddings=movie_embeddings,
        aggregation='mean'
    )
    print(f"   User embedding shape: {user_embeddings.shape}")
    
    # Step 3: Initialize recommender
    print("\n3. Initializing content-based recommender...")
    recommender = ContentBasedRecommender(
        user_embeddings=user_embeddings,
        product_embeddings=movie_embeddings,
        batch_size=100,
        n_jobs=-1
    )
    
    # Update user history (movies they've already watched)
    print("\n4. Updating user watch history...")
    for user_id in range(n_users):
        watched_movies = ratings_df[ratings_df['user_id'] == user_id]['movie_id'].tolist()
        if watched_movies:
            recommender.update_user_history(user_id, watched_movies)
    
    print("\n✓ Content-based system ready!")
    return recommender, movies_df


def build_collaborative_filtering_system(ratings_df: pd.DataFrame):
    """
    Build user-based collaborative filtering system
    
    Args:
        ratings_df: DataFrame with user ratings
        
    Returns:
        Trained UserBasedRecommender
    """
    print("\n" + "="*60)
    print("BUILDING COLLABORATIVE FILTERING SYSTEM")
    print("="*60)
    
    # Step 1: Create user-movie interaction matrix
    print("\n1. Creating interaction matrix...")
    n_users = ratings_df['user_id'].max() + 1
    n_movies = ratings_df['movie_id'].max() + 1
    
    interaction_matrix = np.zeros((n_users, n_movies))
    for _, row in ratings_df.iterrows():
        # Use binary interactions (watched or not)
        interaction_matrix[row['user_id'], row['movie_id']] = 1
    
    print(f"   Matrix shape: {interaction_matrix.shape}")
    print(f"   Sparsity: {1 - np.count_nonzero(interaction_matrix) / interaction_matrix.size:.2%}")
    
    # Step 2: Initialize recommender
    print("\n2. Initializing collaborative filtering recommender...")
    recommender = UserBasedRecommender(
        interaction_matrix=interaction_matrix,
        k_neighbors=20,
        similarity_metric='cosine',
        n_jobs=-1
    )
    
    print("\n✓ Collaborative filtering system ready!")
    return recommender


def demonstrate_recommendations(
    content_recommender,
    collab_recommender,
    movies_df: pd.DataFrame,
    user_id: int = 0
):
    """
    Demonstrate generating recommendations
    
    Args:
        content_recommender: Content-based recommender
        collab_recommender: Collaborative filtering recommender
        movies_df: Movie information
        user_id: User to generate recommendations for
    """
    print("\n" + "="*60)
    print(f"GENERATING RECOMMENDATIONS FOR USER {user_id}")
    print("="*60)
    
    # Content-based recommendations
    print("\n1. Content-Based Recommendations:")
    content_recs = content_recommender.recommend(user_id=user_id, top_k=10)
    for rank, movie_id in enumerate(content_recs, 1):
        movie = movies_df.iloc[movie_id]
        print(f"   {rank}. {movie['title']} ({movie['genres']})")
    
    # Collaborative filtering recommendations
    print("\n2. Collaborative Filtering Recommendations:")
    collab_recs = collab_recommender.recommend(user_id=user_id, top_k=10)
    for rank, movie_id in enumerate(collab_recs, 1):
        movie = movies_df.iloc[movie_id]
        print(f"   {rank}. {movie['title']} ({movie['genres']})")
    
    # Similar users
    print("\n3. Similar Users:")
    similar_users, scores = collab_recommender.find_similar_users(user_id=user_id, k=5)
    for i, (sim_user, score) in enumerate(zip(similar_users, scores), 1):
        print(f"   {i}. User {sim_user} (similarity: {score:.4f})")


def evaluate_systems(
    content_recommender,
    collab_recommender,
    ratings_df: pd.DataFrame,
    test_size: int = 10
):
    """
    Evaluate both recommendation systems
    
    Args:
        content_recommender: Content-based recommender
        collab_recommender: Collaborative filtering recommender
        ratings_df: Ratings data
        test_size: Number of users to evaluate
    """
    print("\n" + "="*60)
    print("EVALUATING RECOMMENDATION SYSTEMS")
    print("="*60)
    
    # Create test set (held-out movies for each user)
    test_users = list(range(min(test_size, ratings_df['user_id'].nunique())))
    
    # Get recommendations
    print("\n1. Generating recommendations...")
    content_recs = content_recommender.recommend_batch(test_users, top_k=10)
    collab_recs = collab_recommender.recommend_batch(test_users, top_k=10)
    
    # Create ground truth (movies users rated highly)
    ground_truth = {}
    for user_id in test_users:
        user_high_ratings = ratings_df[
            (ratings_df['user_id'] == user_id) & (ratings_df['rating'] >= 4)
        ]['movie_id'].tolist()
        ground_truth[user_id] = set(user_high_ratings)
    
    # Evaluate content-based
    print("\n2. Evaluating Content-Based System:")
    content_metrics = evaluate_recommendations(
        recommendations=content_recs,
        ground_truth=ground_truth,
        k=10,
        n_items=ratings_df['movie_id'].max() + 1
    )
    print_metrics(content_metrics, title="Content-Based Metrics")
    
    # Evaluate collaborative filtering
    print("\n3. Evaluating Collaborative Filtering System:")
    collab_metrics = evaluate_recommendations(
        recommendations=collab_recs,
        ground_truth=ground_truth,
        k=10,
        n_items=ratings_df['movie_id'].max() + 1
    )
    print_metrics(collab_metrics, title="Collaborative Filtering Metrics")


def main():
    """Run complete movie recommendation example"""
    print("\n" + "="*60)
    print("MOVIE RECOMMENDATION SYSTEM - COMPLETE EXAMPLE")
    print("="*60)
    
    try:
        # Create sample data
        movies_df, ratings_df = create_sample_movie_data()
        
        # Build content-based system
        content_recommender, movies_df = build_content_based_system(
            movies_df, ratings_df
        )
        
        # Build collaborative filtering system
        collab_recommender = build_collaborative_filtering_system(ratings_df)
        
        # Demonstrate recommendations
        demonstrate_recommendations(
            content_recommender,
            collab_recommender,
            movies_df,
            user_id=0
        )
        
        # Evaluate systems
        evaluate_systems(
            content_recommender,
            collab_recommender,
            ratings_df,
            test_size=10
        )
        
        print("\n" + "="*60)
        print("MOVIE RECOMMENDATION EXAMPLE COMPLETED! ✓")
        print("="*60)
        print("\nNext steps:")
        print("- Replace sample data with real MovieLens dataset")
        print("- Experiment with different encoders (SentenceTransformers)")
        print("- Try hybrid approaches combining both methods")
        print("- Tune hyperparameters for better performance")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
